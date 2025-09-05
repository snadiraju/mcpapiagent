#!/usr/bin/env python3
"""
MCP Server Configuration Module

This module contains the MCP server configuration and related functions
for the Multi-API MCP client.
"""

import os
from typing import Dict, Any

# --- Configure MCP OpenAPI servers (defaults: Petstore v3 twice for demo) ---
MCP_SERVERS: Dict[str, Dict[str, Any]] = {
    "petstore": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["awslabs.openapi-mcp-server@latest"],
        "env": {
            "API_NAME": os.getenv("API1_NAME", "petstore"),
            "API_BASE_URL": os.getenv("API1_BASE_URL", "https://petstore3.swagger.io/api/v3"),
            "API_SPEC_URL": os.getenv("API1_SPEC_URL", "https://petstore3.swagger.io/api/v3/openapi.json"),
        },
    },
    "petstore2": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["awslabs.openapi-mcp-server@latest"],
        "env": {
            "API_NAME": os.getenv("API2_NAME", "petstore2"),
            "API_BASE_URL": os.getenv("API2_BASE_URL", "https://petstore3.swagger.io/api/v3"),
            "API_SPEC_URL": os.getenv("API2_SPEC_URL", "https://petstore3.swagger.io/api/v3/openapi.json"),
        },
    },
}

# --- Strong policy: tool choice + strict JSON outputs only ---
AGENT_POLICY = """
You are an API agent with access to multiple OpenAPI-derived tools from different APIs.
Always choose the SINGLE best operation for the user's request, then either ASK for missing parameters (one batch) or EXECUTE.

HTTP METHOD MAPPING (very important):
- "create", "new", "add", "register" → Prefer POST (or PUT if the API only supports PUT)
- "update", "set", "change" → Prefer PUT or PATCH
- "delete", "remove" → Prefer DELETE
- "get", "fetch", "retrieve", "list", "search" → Prefer GET
Never select a GET operation when the user asks to create or update.

You MUST respond in exactly ONE of the following formats, wrapped in a single fenced JSON code block (no extra text).

1) If ANY required inputs are missing (including auth headers like Authorization or API keys),
output this and do NOT call any tool yet:
```json
{
  "mode": "ask",
  "api": "<chosen-api-name>",
  "tool": "<tool-name>",
  "operation": "<method path or operationId>",
  "missing": [
    {"name": "param1", "question": "human-friendly prompt for param1", "hint": "type/example"},
    {"name": "param2", "question": "...", "hint": "..."}
  ]
}
```

2) If you executed the call successfully, output:
```json
{
  "mode": "done",
  "endpoint": "<method path or operationId>",
  "status": <int>,
  "headers": { "header": "value" },
  "body": <parsed JSON or string>
}
```

Rules:
- For create intents, prefer POST endpoints over GET.
- NEVER ask conversational questions. If anything is missing, return the single 'mode":"ask"' JSON with ALL missing items at once.
- If auth is required, include it in 'missing' (e.g., {"name":"Authorization","question":"Provide a Bearer token","hint":"Authorization: Bearer <token>"}).
- Exactly ONE fenced JSON block per response. No extra prose.
"""
