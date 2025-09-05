#!/usr/bin/env python3
"""
LangGraph Helper Module

This module provides easy-to-use helpers for integrating the MCP client with LangGraph workflows.
"""

import asyncio
from typing import Dict, Any, Optional, Callable
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from .client import MultiAPIAgent

class MCPLangGraphHelper:
    """Helper class for integrating MCP client with LangGraph workflows."""
    
    def __init__(self, debug_substr: str = ""):
        """Initialize the helper with an MCP agent.
        
        Args:
            debug_substr: Optional substring to filter tools for debugging
        """
        self.mcp_agent = MultiAPIAgent(debug_substr=debug_substr)
    
    def create_mcp_node(self, node_name: str = "mcp_call") -> Callable:
        """Create a LangGraph node that calls the MCP agent.
        
        Args:
            node_name: Name for the node (for identification)
            
        Returns:
            A function that can be used as a LangGraph node
        """
        async def mcp_node(state: Dict[str, Any]) -> Dict[str, Any]:
            """Node function that calls the MCP agent."""
            user_request = state.get("user_request", "")
            provided_params = state.get("provided_params")
            
            if not user_request:
                return {
                    "mcp_result": {"error": "No user request provided"},
                    "messages": state.get("messages", []) + [AIMessage(content="Error: No user request provided")]
                }
            
            try:
                result = await self.mcp_agent.plan_or_execute(user_request, provided_params)
                
                # Add result to state
                new_state = {
                    "mcp_result": result,
                    "messages": state.get("messages", []) + [AIMessage(content=f"MCP Result: {result}")]
                }
                
                # If we need more parameters, add them to state
                if result.get("next") == "ask":
                    new_state["missing_params"] = {
                        "missing_param_names": result.get("missing_param_names", []),
                        "questions": result.get("questions", []),
                        "hints": result.get("hints", {})
                    }
                
                return new_state
                
            except Exception as e:
                return {
                    "mcp_result": {"error": str(e)},
                    "messages": state.get("messages", []) + [AIMessage(content=f"Error: {str(e)}")]
                }
        
        return mcp_node
    
    def create_parameter_collector_node(self, node_name: str = "collect_params") -> Callable:
        """Create a node that collects missing parameters from user.
        
        Args:
            node_name: Name for the node
            
        Returns:
            A function that can be used as a LangGraph node
        """
        async def collect_params_node(state: Dict[str, Any]) -> Dict[str, Any]:
            """Node function that collects missing parameters."""
            missing_params = state.get("missing_params", {})
            param_names = missing_params.get("missing_param_names", [])
            questions = missing_params.get("questions", [])
            hints = missing_params.get("hints", {})
            
            # In a real application, you would collect user input here
            # For this example, we'll provide some default values
            provided_params = {}
            for i, param in enumerate(param_names):
                question = questions[i] if i < len(questions) else f"Please provide '{param}'"
                hint = hints.get(param, "")
                
                # Simulate collecting user input
                print(f"\nParameter: {param}")
                print(f"Question: {question}")
                if hint:
                    print(f"Hint: {hint}")
                
                # Provide default values based on parameter name
                if param == "body":
                    provided_params[param] = {"name": "DefaultPet", "status": "available"}
                elif param == "pet":
                    provided_params[param] = {"name": "DefaultPet", "status": "available"}
                elif "id" in param.lower():
                    provided_params[param] = "123"
                else:
                    provided_params[param] = f"default_{param}"
                
                print(f"Using default value: {provided_params[param]}")
            
            return {
                "provided_params": provided_params,
                "messages": state.get("messages", []) + [
                    HumanMessage(content=f"Providing parameters: {provided_params}")
                ]
            }
        
        return collect_params_node
    
    def create_conditional_router(self) -> Callable:
        """Create a conditional router that determines the next step based on MCP result.
        
        Returns:
            A function that can be used as a conditional edge
        """
        def route_after_mcp(state: Dict[str, Any]) -> str:
            """Route based on MCP result."""
            mcp_result = state.get("mcp_result", {})
            
            if mcp_result.get("next") == "ask":
                return "collect_params"
            elif mcp_result.get("next") == "done":
                return "complete"
            else:
                return "error"
        
        return route_after_mcp
    
    def create_complete_node(self, node_name: str = "complete") -> Callable:
        """Create a completion node.
        
        Args:
            node_name: Name for the node
            
        Returns:
            A function that can be used as a LangGraph node
        """
        async def complete_node(state: Dict[str, Any]) -> Dict[str, Any]:
            """Node function that handles completion."""
            mcp_result = state.get("mcp_result", {})
            result = mcp_result.get("result", "No result available")
            
            return {
                "final_result": result,
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Task completed successfully: {result}")
                ]
            }
        
        return complete_node
    
    def create_error_node(self, node_name: str = "error") -> Callable:
        """Create an error handling node.
        
        Args:
            node_name: Name for the node
            
        Returns:
            A function that can be used as a LangGraph node
        """
        async def error_node(state: Dict[str, Any]) -> Dict[str, Any]:
            """Node function that handles errors."""
            mcp_result = state.get("mcp_result", {})
            error_msg = mcp_result.get("error", "Unknown error occurred")
            
            return {
                "final_result": f"Error: {error_msg}",
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Error occurred: {error_msg}")
                ]
            }
        
        return error_node

def create_simple_mcp_workflow(debug_substr: str = "") -> StateGraph:
    """Create a simple LangGraph workflow that uses the MCP client.
    
    Args:
        debug_substr: Optional substring to filter tools for debugging
        
    Returns:
        A compiled LangGraph workflow
    """
    helper = MCPLangGraphHelper(debug_substr=debug_substr)
    
    # Create the workflow
    workflow = StateGraph(dict)
    
    # Add nodes
    workflow.add_node("mcp_call", helper.create_mcp_node())
    workflow.add_node("collect_params", helper.create_parameter_collector_node())
    workflow.add_node("complete", helper.create_complete_node())
    workflow.add_node("error", helper.create_error_node())
    
    # Add edges
    workflow.add_conditional_edges(
        "mcp_call",
        helper.create_conditional_router(),
        {
            "collect_params": "collect_params",
            "complete": "complete",
            "error": "error"
        }
    )
    workflow.add_edge("collect_params", "mcp_call")
    workflow.add_edge("complete", END)
    workflow.add_edge("error", END)
    
    # Set entry point
    workflow.set_entry_point("mcp_call")
    
    return workflow.compile()

# Example usage
async def example_usage():
    """Example of how to use the MCP LangGraph helper."""
    print("=== MCP LangGraph Integration Example ===")
    
    # Create a simple workflow
    workflow = create_simple_mcp_workflow(debug_substr="")
    
    # Run the workflow
    result = await workflow.ainvoke({
        "user_request": "Create a new pet named Rover with status=available",
        "messages": []
    })
    
    print("Workflow result:")
    print(f"Final result: {result.get('final_result', 'No result')}")
    print(f"Messages: {len(result.get('messages', []))} messages")
    
    return result

if __name__ == "__main__":
    asyncio.run(example_usage())
