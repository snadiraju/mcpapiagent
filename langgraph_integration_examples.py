#!/usr/bin/env python3
"""
LangGraph Integration Examples

This file demonstrates different ways to integrate the MCP client with LangGraph workflows.
"""

import asyncio
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage

from .client import MultiAPIAgent
from .server import MCP_SERVERS

# Example 1: Simple Integration - Using MCP Client as a Tool in LangGraph
class SimpleState(TypedDict):
    messages: Annotated[List, "List of messages"]
    user_request: str
    mcp_result: Optional[Dict[str, Any]]

def create_mcp_tool_wrapper(agent: MultiAPIAgent):
    """Create a tool wrapper for the MCP agent that can be used in LangGraph."""
    async def mcp_tool_wrapper(state: SimpleState) -> Dict[str, Any]:
        """Wrapper function that calls the MCP agent."""
        user_request = state.get("user_request", "")
        if not user_request:
            return {"mcp_result": {"error": "No user request provided"}}
        
        try:
            result = await agent.plan_or_execute(user_request)
            return {"mcp_result": result}
        except Exception as e:
            return {"mcp_result": {"error": str(e)}}
    
    return mcp_tool_wrapper

def create_simple_workflow():
    """Create a simple LangGraph workflow that uses the MCP client."""
    # Initialize the MCP agent
    mcp_agent = MultiAPIAgent(debug_substr="")
    
    # Create the MCP tool wrapper
    mcp_tool = create_mcp_tool_wrapper(mcp_agent)
    
    # Create the workflow
    workflow = StateGraph(SimpleState)
    
    # Add nodes
    workflow.add_node("mcp_call", mcp_tool)
    
    # Add edges
    workflow.add_edge("mcp_call", END)
    
    # Set entry point
    workflow.set_entry_point("mcp_call")
    
    return workflow.compile()

# Example 2: Advanced Integration - Multi-step Workflow with MCP Client
class AdvancedState(TypedDict):
    messages: Annotated[List, "List of messages"]
    user_request: str
    step: str
    mcp_result: Optional[Dict[str, Any]]
    missing_params: Optional[Dict[str, Any]]
    final_result: Optional[str]

def create_advanced_workflow():
    """Create an advanced LangGraph workflow with conditional logic."""
    mcp_agent = MultiAPIAgent(debug_substr="")
    
    async def analyze_request(state: AdvancedState) -> Dict[str, Any]:
        """Analyze the user request and determine next steps."""
        user_request = state.get("user_request", "")
        return {
            "step": "mcp_call",
            "messages": state.get("messages", []) + [HumanMessage(content=user_request)]
        }
    
    async def call_mcp(state: AdvancedState) -> Dict[str, Any]:
        """Call the MCP agent."""
        user_request = state.get("user_request", "")
        missing_params = state.get("missing_params")
        
        try:
            result = await mcp_agent.plan_or_execute(user_request, missing_params)
            return {"mcp_result": result, "step": "process_result"}
        except Exception as e:
            return {"mcp_result": {"error": str(e)}, "step": "error"}
    
    async def process_result(state: AdvancedState) -> Dict[str, Any]:
        """Process the MCP result and determine next steps."""
        mcp_result = state.get("mcp_result", {})
        
        if mcp_result.get("next") == "ask":
            # Need more parameters
            missing_params = {
                "missing_param_names": mcp_result.get("missing_param_names", []),
                "questions": mcp_result.get("questions", []),
                "hints": mcp_result.get("hints", {})
            }
            return {
                "missing_params": missing_params,
                "step": "ask_user",
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"I need more information: {missing_params}")
                ]
            }
        elif mcp_result.get("next") == "done":
            # Success
            return {
                "step": "complete",
                "final_result": mcp_result.get("result", ""),
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"API call completed: {mcp_result.get('result', '')}")
                ]
            }
        else:
            return {"step": "error", "final_result": "Unknown error occurred"}
    
    async def ask_user(state: AdvancedState) -> Dict[str, Any]:
        """Ask user for missing parameters (in a real app, this would be interactive)."""
        # In a real application, you would collect user input here
        # For this example, we'll simulate providing some default parameters
        missing_params = state.get("missing_params", {})
        param_names = missing_params.get("missing_param_names", [])
        
        # Simulate providing default parameters
        provided_params = {}
        for param in param_names:
            if param == "body":
                provided_params[param] = {"name": "DefaultPet", "status": "available"}
            elif param == "pet":
                provided_params[param] = {"name": "DefaultPet", "status": "available"}
            else:
                provided_params[param] = "default_value"
        
        return {
            "missing_params": provided_params,
            "step": "mcp_call",
            "messages": state.get("messages", []) + [
                HumanMessage(content=f"Providing parameters: {provided_params}")
            ]
        }
    
    async def handle_error(state: AdvancedState) -> Dict[str, Any]:
        """Handle errors."""
        return {
            "step": "complete",
            "final_result": "Error occurred during processing",
            "messages": state.get("messages", []) + [
                AIMessage(content="An error occurred during processing.")
            ]
        }
    
    # Create the workflow
    workflow = StateGraph(AdvancedState)
    
    # Add nodes
    workflow.add_node("analyze", analyze_request)
    workflow.add_node("mcp_call", call_mcp)
    workflow.add_node("process_result", process_result)
    workflow.add_node("ask_user", ask_user)
    workflow.add_node("error", handle_error)
    
    # Add edges
    workflow.add_edge("analyze", "mcp_call")
    workflow.add_edge("mcp_call", "process_result")
    workflow.add_edge("process_result", "ask_user")
    workflow.add_edge("process_result", "complete")
    workflow.add_edge("process_result", "error")
    workflow.add_edge("ask_user", "mcp_call")
    workflow.add_edge("error", END)
    workflow.add_edge("complete", END)
    
    # Set entry point
    workflow.set_entry_point("analyze")
    
    return workflow.compile()

# Example 3: Using MCP Client as a LangChain Tool
def create_mcp_langchain_tool(agent: MultiAPIAgent):
    """Create a LangChain tool that wraps the MCP agent."""
    from langchain_core.tools import tool
    
    @tool
    async def mcp_api_call(user_request: str, provided_params: Optional[Dict[str, Any]] = None) -> str:
        """Call the MCP API agent with a user request and optional parameters.
        
        Args:
            user_request: The user's request/instruction
            provided_params: Optional parameters to provide to the API call
            
        Returns:
            String result of the API call
        """
        try:
            result = await agent.plan_or_execute(user_request, provided_params)
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"
    
    return mcp_api_call

# Example 4: Integration with existing LangGraph workflows
def integrate_with_existing_workflow(existing_workflow, mcp_agent: MultiAPIAgent):
    """Example of how to integrate MCP client with an existing LangGraph workflow."""
    
    async def mcp_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Node that calls the MCP agent."""
        user_request = state.get("user_request", "")
        result = await mcp_agent.plan_or_execute(user_request)
        
        # Add MCP result to state
        state["mcp_result"] = result
        return state
    
    # Add the MCP node to existing workflow
    existing_workflow.add_node("mcp_call", mcp_node)
    
    return existing_workflow

# Example usage functions
async def run_simple_example():
    """Run the simple integration example."""
    print("=== Simple Integration Example ===")
    
    workflow = create_simple_workflow()
    
    # Run the workflow
    result = await workflow.ainvoke({
        "user_request": "Create a new pet named Rover with status=available",
        "messages": []
    })
    
    print("Result:", result)
    return result

async def run_advanced_example():
    """Run the advanced integration example."""
    print("=== Advanced Integration Example ===")
    
    workflow = create_advanced_workflow()
    
    # Run the workflow
    result = await workflow.ainvoke({
        "user_request": "Create a new pet named Rover with status=available",
        "messages": []
    })
    
    print("Result:", result)
    return result

async def run_tool_example():
    """Run the LangChain tool integration example."""
    print("=== LangChain Tool Integration Example ===")
    
    mcp_agent = MultiAPIAgent(debug_substr="")
    mcp_tool = create_mcp_langchain_tool(mcp_agent)
    
    # Use the tool directly
    result = await mcp_tool.ainvoke({
        "user_request": "Create a new pet named Rover with status=available",
        "provided_params": None
    })
    
    print("Tool result:", result)
    return result

if __name__ == "__main__":
    # Run examples
    async def main():
        await run_simple_example()
        print("\n" + "="*50 + "\n")
        await run_advanced_example()
        print("\n" + "="*50 + "\n")
        await run_tool_example()
    
    asyncio.run(main())
