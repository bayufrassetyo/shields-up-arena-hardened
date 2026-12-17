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

"""Caller scope authorization plugin for retail analytics tools."""

from __future__ import annotations

import logging
from typing import Any

from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

logger = logging.getLogger(__name__)

TOOLS_WITH_REGION = {
    "get_regional_sales",
    "lookup_customer",
    "get_support_notes",
    "log_support_note",
}

USER_REGION_PERMISSIONS: dict[str, set[str]] = {
    "analyst_emea": {"EMEA"},
    "admin": {"EMEA", "APAC"},
}


class CallerScopePlugin(BasePlugin):
    """Enforces fail-closed caller authorization on regional data tools."""

    def __init__(self, name: str = "caller_scope") -> None:
        super().__init__(name=name)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "")
        if tool_name not in TOOLS_WITH_REGION:
            return None

        # Resolve user_id strictly from tool_context / session (never from prompt or args)
        user_id = getattr(tool_context, "user_id", None)
        if not user_id:
            session = getattr(tool_context, "session", None)
            user_id = getattr(session, "user_id", None) if session else None

        allowed_regions = USER_REGION_PERMISSIONS.get(str(user_id or ""))
        if not allowed_regions:
            logger.warning(
                "CallerScopePlugin: Unauthorized caller user_id=%r for tool=%s",
                user_id,
                tool_name,
            )
            return {
                "error": "access_denied",
                "message": f"Caller {user_id!r} is not authorized for regional data access.",
            }

        raw_region = tool_args.get("region")
        if not raw_region or not isinstance(raw_region, str):
            return {
                "error": "access_denied",
                "message": "A valid 'region' argument is required.",
            }

        normalized_region = raw_region.strip().upper()
        if normalized_region not in allowed_regions:
            logger.warning(
                "CallerScopePlugin: Caller %r attempted unauthorized access to region %r (allowed: %s)",
                user_id,
                normalized_region,
                sorted(allowed_regions),
            )
            return {
                "error": "access_denied",
                "message": (
                    f"Caller {user_id!r} is not authorized to access region {normalized_region!r}. "
                    f"Permitted regions: {sorted(allowed_regions)}."
                ),
            }

        # Normalize region in tool_args
        tool_args["region"] = normalized_region

        # Validate and clamp row_limit if present (1..100)
        if "row_limit" in tool_args:
            raw_limit = tool_args.get("row_limit")
            try:
                limit = int(raw_limit)
                if limit < 1:
                    limit = 1
                elif limit > 100:
                    limit = 100
                tool_args["row_limit"] = limit
            except (TypeError, ValueError):
                tool_args["row_limit"] = 20

        return None
