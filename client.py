#!/usr/bin/env python3
"""
Multi-API Client Module

This module contains the MultiAPIAgent class and client-side functionality
for the Multi-API MCP client.
"""

import os
import json
from typing import Dict, Any, List, Optional

from langchain_openai import AzureChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.prompts import ChatPromptTemplate

from .server import MCP_SERVERS, AGENT_POLICY
from .utils import (
    _escape_curly,
    _extract_single_json_block,
    _filter_tools_by_intent,
    _print_tool_schema
)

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

class MultiAPIAgent:
    """Multi-API Agent for handling multiple MCP servers with intent-aware tool filtering."""
    
    def __init__(self, model_name: Optional[str] = None, temperature: float = 0, debug_substr: Optional[str] = None):
        """Initialize the MultiAPIAgent.
        
        Args:
            model_name: Optional model name (currently not used, Azure model is hardcoded)
            temperature: Temperature for the LLM (currently not used, hardcoded to 0)
            debug_substr: Optional substring to filter tools for debugging
        """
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
        """Plan or execute an API operation based on user prompt.
        
        Args:
            user_prompt: The user's request/instruction
            provided_params: Optional parameters provided by the user
            
        Returns:
            Dictionary containing the result or request for missing parameters
        """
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
