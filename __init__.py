"""
Multi-API MCP Client Package

A Multi-API MCP client + LangGraph agent with:
- Strict JSON I/O (asks ALL missing params at once)
- Intent-aware tool filtering (create→POST/PUT, update→PUT/PATCH, delete→DELETE, get→GET)
- Optional DEBUG: print the selected tool's input schema
"""

from .client import MultiAPIAgent
from .server import MCP_SERVERS, AGENT_POLICY
from .utils import (
    _escape_curly,
    _extract_single_json_block,
    _filter_tools_by_intent,
    _print_tool_schema
)

__version__ = "1.0.0"
__all__ = [
    "MultiAPIAgent",
    "MCP_SERVERS", 
    "AGENT_POLICY",
    "_escape_curly",
    "_extract_single_json_block",
    "_filter_tools_by_intent",
    "_print_tool_schema"
]
