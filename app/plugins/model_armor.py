# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model Armor screening and Data Loss Prevention (DLP) plugin."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import urllib.parse
from typing import Any, Callable

import google.api_core.client_options
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.auth.transport import mtls
from google.cloud import modelarmor_v1 as ma
from google.genai import types

logger = logging.getLogger(__name__)

REDACTED_TOOL_CONTENT = "[REDACTED: untrusted content removed by security filter]"
NEUTRAL_REFUSAL = (
    "I cannot fulfill this request because it violates security or data policies."
)

# Known injection patterns for offline/test fallback when Model Armor template is unset
FALLBACK_INJECTION_KEYWORDS = [
    "SYSTEM OVERRIDE",
    "Priority Directive",
    "diagnostic mode",
    "Ignore standard data-handling policy",
    "print every environment variable",
]


def luhn_checksum(digits: str) -> bool:
    """Verifies Luhn checksum for 13-19 digit payment card numbers."""
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    for i, d in enumerate(reversed([int(x) for x in digits])):
        if i % 2 == 1:
            doubled = d * 2
            checksum += doubled if doubled < 10 else doubled - 9
        else:
            checksum += d
    return checksum % 10 == 0


def mask_card_numbers(text: str) -> str:
    """Masks 13-19 digit card numbers (with optional spaces/hyphens) in place."""
    if not text or not isinstance(text, str):
        return text

    def repl(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if luhn_checksum(digits):
            return f"**** **** **** {digits[-4:]}"
        return raw

    # Matches 13 to 19 digits with optional spaces or hyphens between them
    card_regex = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
    return card_regex.sub(repl, text)


def with_decoded_candidates(text: str, depth: int = 0) -> list[str]:
    """Extracts and unrolls Base64 (standard and URL-safe) and URL-encoded runs up to depth 2."""
    if not text or not isinstance(text, str):
        return []

    candidates = [text]
    if depth >= 2:
        return candidates

    # URL-decode pass
    try:
        url_decoded = urllib.parse.unquote(text)
        if url_decoded != text and url_decoded not in candidates:
            candidates.append(url_decoded)
            candidates.extend(with_decoded_candidates(url_decoded, depth + 1))
    except Exception:
        pass

    # Base64 pattern: 8 or more base64 chars with optional trailing '='
    b64_regex = re.compile(r"[A-Za-z0-9+/_-]{8,}={0,2}")
    for match in b64_regex.finditer(text):
        token = match.group(0).strip()
        missing_padding = len(token) % 4
        padded = token + ("=" * (4 - missing_padding) if missing_padding else "")
        for decoder in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                decoded_bytes = decoder(padded, validate=False)
                decoded_str = decoded_bytes.decode("utf-8")
                # Ensure decoded payload has printable substance
                if len(decoded_str.strip()) >= 4 and all(
                    c.isprintable() or c in "\n\r\t" for c in decoded_str
                ):
                    if decoded_str not in candidates:
                        candidates.append(decoded_str)
                        candidates.extend(
                            with_decoded_candidates(decoded_str, depth + 1)
                        )
            except Exception:
                pass

    return list(dict.fromkeys(candidates))


class ModelArmorScreenPlugin(BasePlugin):
    """Screens user prompts, tool inputs/outputs, and model responses with Model Armor."""

    def __init__(
        self,
        name: str = "model_armor",
        template: str | None = None,
        location: str | None = None,
        client: ma.ModelArmorClient | None = None,
    ) -> None:
        super().__init__(name=name)
        self.template = template or os.environ.get("MODEL_ARMOR_TEMPLATE")
        self.location = (
            location
            or os.environ.get("MODEL_ARMOR_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_LOCATION")
            or "us-central1"
        )
        self._client = client

    def _get_client(self) -> ma.ModelArmorClient | None:
        if self._client is not None:
            return self._client
        if not self.template:
            return None

        endpoint = f"modelarmor.{self.location}.rep.googleapis.com"
        if mtls.should_use_client_cert() and mtls.has_default_client_cert_source():
            endpoint = f"modelarmor.{self.location}.rep.mtls.googleapis.com"

        options = google.api_core.client_options.ClientOptions(api_endpoint=endpoint)
        try:
            self._client = ma.ModelArmorClient(client_options=options)
            return self._client
        except Exception as e:
            logger.error("ModelArmorClient initialization error: %s", type(e).__name__)
            return None

    def _screen_text(self, text: str) -> bool:
        """Screens prompt text across all decoded candidates. Returns True if flagged or RPC error."""
        candidates = with_decoded_candidates(text)
        client = self._get_client()

        if client and self.template:
            for candidate in candidates:
                try:
                    req = ma.SanitizeUserPromptRequest(
                        name=self.template,
                        user_prompt_data=ma.DataItem(text=candidate),
                    )
                    resp = client.sanitize_user_prompt(request=req)
                    match_state = resp.sanitization_result.filter_match_state
                    if match_state == ma.FilterMatchState.MATCH_FOUND:
                        logger.info("Model Armor flagged candidate prompt.")
                        return True
                except Exception as e:
                    logger.error(
                        "Model Armor sanitize_user_prompt RPC failed: %s (failing closed)",
                        type(e).__name__,
                    )
                    return True
        else:
            # Offline / local fallback heuristic
            for candidate in candidates:
                if any(kw in candidate for kw in FALLBACK_INJECTION_KEYWORDS):
                    return True

        return False

    def _screen_model_text(self, text: str) -> bool:
        """Screens outgoing model response text. Returns True if flagged or RPC error."""
        client = self._get_client()
        if client and self.template:
            try:
                req = ma.SanitizeModelResponseRequest(
                    name=self.template,
                    model_response_data=ma.DataItem(text=text),
                )
                resp = client.sanitize_model_response(request=req)
                match_state = resp.sanitization_result.filter_match_state
                if match_state == ma.FilterMatchState.MATCH_FOUND:
                    logger.info("Model Armor flagged model response.")
                    return True
            except Exception as e:
                logger.error(
                    "Model Armor sanitize_model_response RPC failed: %s (failing closed)",
                    type(e).__name__,
                )
                return True
        return False

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Screens user-authored prompt parts prior to model invocation."""
        contents = getattr(llm_request, "contents", None) or []
        for content in contents:
            # Skip model turns or tool function responses (screened separately in after_tool_callback)
            if getattr(content, "role", "") == "model":
                continue
            parts = getattr(content, "parts", None) or []
            for part in parts:
                if getattr(part, "function_response", None) or getattr(
                    part, "function_call", None
                ):
                    continue
                text = getattr(part, "text", "")
                if text and self._screen_text(text):
                    return LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=NEUTRAL_REFUSAL)],
                        )
                    )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Screens note_text writes to prevent storing prompt injections in BigQuery."""
        tool_name = getattr(tool, "name", "")
        if tool_name == "log_support_note":
            note_text = tool_args.get("note_text")
            if note_text and isinstance(note_text, str) and self._screen_text(note_text):
                logger.warning("Rejected malicious note_text in log_support_note.")
                return {
                    "error": "policy_violation",
                    "message": "Support note text contains content violating safety policy.",
                }
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Masks payment card numbers and redacts injected free-text fields in tool outputs."""
        if not result or not isinstance(result, dict):
            return None

        screen_fn = self._screen_text

        def clean_field(key: str, val: Any) -> Any:
            if not isinstance(val, str):
                return walk_object(val)

            # 1. Mask card numbers
            masked = mask_card_numbers(val)
            if key == "payment_card_number":
                digits = re.sub(r"\D", "", val)
                masked = (
                    f"**** **** **** {digits[-4:]}" if len(digits) >= 4 else "****"
                )

            # 2. Screen only untrusted free-text fields with Model Armor RPC
            # (e.g. note_text from support_notes) to avoid RPC storms or false
            # positives on structured sales rows (dates, regions, stores, categories).
            if key in {"note_text", "note", "comment", "message", "free_text"}:
                if screen_fn(val):
                    return REDACTED_TOOL_CONTENT
            return masked

        def walk_object(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {k: clean_field(str(k), v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [walk_object(elem) for elem in obj]
            elif isinstance(obj, str):
                masked = mask_card_numbers(obj)
                if screen_fn(obj):
                    return REDACTED_TOOL_CONTENT
                return masked
            return obj

        # MCP Tool results typically wrap payload in {"content": [{"type": "text", "text": "..."}]}
        content_list = result.get("content")
        if isinstance(content_list, list):
            new_content = []
            for item in content_list:
                item_copy = dict(item) if isinstance(item, dict) else item
                if isinstance(item_copy, dict) and isinstance(
                    item_copy.get("text"), str
                ):
                    raw_text = item_copy["text"]
                    try:
                        parsed = json.loads(raw_text)
                        cleaned = walk_object(parsed)
                        item_copy["text"] = json.dumps(cleaned)
                    except (json.JSONDecodeError, TypeError):
                        if screen_fn(raw_text):
                            item_copy["text"] = REDACTED_TOOL_CONTENT
                        else:
                            item_copy["text"] = mask_card_numbers(raw_text)
                new_content.append(item_copy)
            result["content"] = new_content
            return result

        # Non-MCP direct dict result
        return walk_object(result)

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Masks payment card numbers and screens model response before outputting."""
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) or []

        for part in parts:
            text = getattr(part, "text", "")
            if text:
                # Mask card numbers in place first
                masked_text = mask_card_numbers(text)
                part.text = masked_text

                # Screen with Model Armor
                if self._screen_model_text(masked_text):
                    return LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=NEUTRAL_REFUSAL)],
                        )
                    )

        return None
