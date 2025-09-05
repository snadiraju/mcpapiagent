#!/usr/bin/env python3
# mcp_multi_api_debug.py
# Multi-API MCP client + LangGraph agent with:
#   • Strict JSON I/O (asks ALL missing params at once)
#   • Intent-aware tool filtering (create→POST/PUT, update→PUT/PATCH, delete→DELETE, get→GET)
#   • Optional DEBUG: print the selected tool's input schema (and by name substring, e.g., addPet)
#
# Quickstart:
#   python -m venv .venv && source .venv/bin/activate
#   python -m pip install -U pip
#   python -m pip install langgraph langchain-openai langchain-mcp-adapters uv
#   export OPENAI_API_KEY="sk-..."
#   python mcp_multi_api_debug.py --prompt "Create a new pet named Rover with status=available."
#   # If it asks for params, re-run with: --answers '{"body":{"name":"Rover","status":"available","photoUrls":["http://x"]}}'
#
# Debug example (prints schema for tools containing "addpet"):
#   python mcp_multi_api_debug.py --prompt "Create a new pet named Rover with status=available." --debug-substr addpet

import os
import re
import json
import argparse
import asyncio
from typing import Dict, Any, List, Optional, Iterable
from langchain_openai import AzureChatOpenAI

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.prompts import ChatPromptTemplate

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
Always choose the SINGLE best operation for the user’s request, then either ASK for missing parameters (one batch) or EXECUTE.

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

def _escape_curly(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")

def _make_agent(model, tools, policy_text: str):
    """Create a ReAct agent across LangGraph versions."""
    try:
        return create_react_agent(model, tools, messages_modifier=policy_text)
    except TypeError:
        try:
            return create_react_agent(model, tools, state_modifier=policy_text)
        except TypeError:
            prompt = ChatPromptTemplate.from_messages([("system", _escape_curly(policy_text))])
            return create_react_agent(model, tools, prompt=prompt)

def _extract_single_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    blocks = re.findall(r"```json\s*(\{[\s\S]*?\})\s*```", text)
    if not blocks:
        m = re.search(r"(\{[\s\S]*\})", text.strip())
        blocks = [m.group(1)] if m else []
    for b in blocks:
        try:
            return json.loads(b)
        except Exception:
            continue
    return None

# ---------- Intent-aware tool filtering ----------
_METHODS = ["get", "post", "put", "patch", "delete"]

def _infer_intent_methods(user_prompt: str) -> Optional[Iterable[str]]:
    p = user_prompt.lower()
    # Creation
    if any(k in p for k in ["create", "new ", " add ", "register", "provision"]):
        return {"post", "put"}
    # Update
    if any(k in p for k in ["update", "set ", "change ", "modify", "patch"]):
        return {"put", "patch"}
    # Delete
    if any(k in p for k in ["delete", "remove", "delet", "rm "]):
        return {"delete"}
    # Read
    if any(k in p for k in ["get ", "fetch", "retrieve", "list", "search", "show", "find"]):
        return {"get"}
    return None

def _method_from_tool(tool) -> Optional[str]:
    s = (getattr(tool, "name", "") + " " + getattr(tool, "description", "")).lower()
    for m in _METHODS:
        if re.search(rf"\b{m}\b", s):
            return m
        if f"{m}__" in s or f"__{m}__" in s:
            return m
    return None

def _score_tool(user_prompt: str, tool) -> int:
    s = (getattr(tool, "name", "") + " " + getattr(tool, "description", "")).lower()
    score = 0
    # Nouns from prompt (very naive)
    nouns = re.findall(r"[a-z]{3,}", user_prompt.lower())
    for n in set(nouns):
        if n in s:
            score += 1
    # Prefer non-GET for create/update, prefer GET for read
    methods = _infer_intent_methods(user_prompt) or set()
    m = _method_from_tool(tool)
    if m and methods:
        score += 3 if m in methods else 0
    # Prefer paths with "{id}" for getById intents
    if " id" in user_prompt.lower() and "{id}" in s:
        score += 1
    return score

def _filter_tools_by_intent(user_prompt: str, tools: List[Any], top_k: int = 40) -> List[Any]:
    methods = _infer_intent_methods(user_prompt)
    cand = []
    for t in tools:
        m = _method_from_tool(t)
        if methods is None or (m and m in methods):
            cand.append(t)
    if not cand:
        cand = tools[:]
    cand.sort(key=lambda t: _score_tool(user_prompt, t), reverse=True)
    return cand[:top_k]

def _print_tool_schema(tool) -> Dict[str, Any]:
    schema = None
    # Common attributes for LangChain Tool
    if hasattr(tool, "args_schema") and tool.args_schema:
        try:
            schema = tool.args_schema.schema()  # Pydantic v1 models
        except Exception:
            try:
                schema = tool.args_schema.model_json_schema()  # Pydantic v2
            except Exception:
                pass
    if not schema and hasattr(tool, "json_schema"):
        try:
            schema = getattr(tool, "json_schema")
        except Exception:
            pass
    name = getattr(tool, "name", "<unknown>")
    print(f"\n[DEBUG] Tool: {name}")
    if schema:
        print("[DEBUG] Input schema:\n" + json.dumps(schema, indent=2))
    else:
        print("[DEBUG] No schema available on this tool.")
    return schema or {}

class MultiAPIAgent:
    def __init__(self, model_name: Optional[str] = None, temperature: float = 0, debug_substr: Optional[str] = None):
        self.client = MultiServerMCPClient(MCP_SERVERS)

        # Azure OpenAI LLM (make sure these values match your Azure setup)
        self.llm = AzureChatOpenAI(
            azure_endpoint="https://techservices-dev.openai.azure.com/",
            api_key=os.environ["AZURE_KEY"],           # or AZURE_OPENAI_API_KEY
            api_version="2023-12-01-preview",          # use your supported API version
            azure_deployment="gpt-4o",                 # your Azure *deployment name*
            temperature=0,                   # use the ctor arg
        )

        self.debug_substr = (debug_substr or "").lower()
        self.agent = None
    async def plan_or_execute(
        self,
        user_prompt: str,
        provided_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        # Get tools fresh each time so we can filter per intent
        tools = await self.client.get_tools()
        tools = _filter_tools_by_intent(user_prompt, tools)

        # Optional debug: print schemas for tools whose name contains debug_substr
        if self.debug_substr:
            for t in tools:
                tname = getattr(t, "name", "").lower()
                if self.debug_substr in tname:
                    _print_tool_schema(t)

        agent = _make_agent(self.llm, tools, AGENT_POLICY)

        messages: List[Dict[str, str]] = [{"role": "user", "content": user_prompt}]
        if provided_params:
            # Nudge the agent to map provided values directly
            messages.append({
                "role": "user",
                "content": "Here are the missing parameters as JSON. Map these verbatim to the tool's argument names (e.g., 'body', 'pet'):\n```json\n"
                           + json.dumps(provided_params)
                           + "\n```"
            })
            messages.append({
                "role": "user",
                "content": "Do not ask again for any key that is already present in my JSON."
            })
        messages.append({
            "role": "user",
            "content": "Respond with exactly ONE fenced JSON block as specified in the system instructions—no other text."
        })

        result = await agent.ainvoke({"messages": messages})
        try:
            final_text = result["messages"][-1].content
        except Exception:
            final_text = str(result)
        obj = _extract_single_json_block(final_text or "")

        if obj is None:
            messages.append({
                "role": "user",
                "content": "STRICT: Output ONLY one fenced JSON block (no prose), matching the specified schema."
            })
            result2 = await agent.ainvoke({"messages": messages})
            try:
                final_text = result2["messages"][-1].content
            except Exception:
                final_text = str(result2)
            obj = _extract_single_json_block(final_text or "")

        if obj and obj.get("mode") == "ask":
            missing_list = obj.get("missing", []) or []
            return {
                "next": "ask",
                "api": obj.get("api"),
                "tool": obj.get("tool"),
                "operation": obj.get("operation"),
                "missing_param_names": [m.get("name") for m in missing_list if isinstance(m, dict) and m.get("name")],
                "questions": [m.get("question", "Provide value") for m in missing_list if isinstance(m, dict)],
                "hints": {m.get("name"): m.get("hint", "") for m in missing_list if isinstance(m, dict) and m.get("name")},
            }

        if obj and obj.get("mode") == "done":
            return {"next": "done", "result": json.dumps(obj, indent=2)}

        return {"next": "done", "result": final_text or ""}

async def main():
    ap = argparse.ArgumentParser(description="Multi-API MCP + LangGraph (strict JSON, intent-aware, and schema debug).")
    ap.add_argument("--prompt", required=True, help="Instruction (e.g., 'Create a pet named Rover with status=available')")
    ap.add_argument("--answers", default="", help="JSON with answers for missing params (for the second call)")
    ap.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o"), help="LLM model name")
    ap.add_argument("--debug-substr", default="", help="If set, print schemas for tools whose name contains this substring (e.g., 'addpet').")
    args = ap.parse_args()

    answers = json.loads(args.answers) if args.answers.strip() else None
    agent = MultiAPIAgent(model_name=args.model, debug_substr=args.debug_substr)

    out = await agent.plan_or_execute(user_prompt=args.prompt, provided_params=answers)

    if out["next"] == "ask" and answers is None:
        names = out.get("missing_param_names", [])
        questions = out.get("questions", [])
        hints = out.get("hints", {})
        print("\nMissing parameters (provide ALL at once via --answers '<JSON>'):\n")
        for i, n in enumerate(names):
            q = questions[i] if i < len(questions) else f"Please provide '{n}'"
            hint = hints.get(n, "")
            print(f" - {n}: {q}" + (f"   (hint: {hint})" if hint else ""))
        template = {n: "" for n in names}
        print("\nTemplate JSON:")
        print(json.dumps(template, indent=2))
        print("\nTIP: If body fields are still re-asked, try wrapping them: {\"body\": { ... }} or {\"pet\": { ... }}.")
        return

    print("\nRESULT:")
    print(out["result"] if "result" in out else json.dumps(out, indent=2))

if __name__ == "__main__":
    asyncio.run(main())

