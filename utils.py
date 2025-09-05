#!/usr/bin/env python3
"""
Utility Functions Module

This module contains helper functions and utilities for the Multi-API MCP client.
"""

import re
import json
from typing import Dict, Any, List, Optional, Iterable

def _escape_curly(text: str) -> str:
    """Escape curly braces in text for f-string compatibility."""
    return text.replace("{", "{{").replace("}", "}}")

def _extract_single_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Extract a single JSON block from text, handling both fenced and unfenced formats."""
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
    """Infer HTTP methods based on user intent from the prompt."""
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
    """Extract HTTP method from tool name and description."""
    s = (getattr(tool, "name", "") + " " + getattr(tool, "description", "")).lower()
    for m in _METHODS:
        if re.search(rf"\b{m}\b", s):
            return m
        if f"{m}__" in s or f"__{m}__" in s:
            return m
    return None

def _score_tool(user_prompt: str, tool) -> int:
    """Score a tool based on how well it matches the user's intent."""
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
    """Filter tools based on user intent and return top-k matches."""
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
    """Print and return the schema for a tool (for debugging purposes)."""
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
