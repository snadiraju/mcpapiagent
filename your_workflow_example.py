#!/usr/bin/env python3
"""
Your Workflow Example

This shows exactly how to integrate the MCP client into your own LangGraph workflow.
"""

import asyncio
from typing import Dict, Any, TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from .langgraph_helper import MCPLangGraphHelper, create_simple_mcp_workflow

# Example 1: Using the pre-built workflow
async def use_prebuilt_workflow():
    """Use the pre-built MCP workflow."""
    print("=== Using Pre-built MCP Workflow ===")
    
    # Create the workflow
    workflow = create_simple_mcp_workflow(debug_substr="")
    
    # Run it
    result = await workflow.ainvoke({
        "user_request": "Create a new pet named Rover with status=available",
        "messages": []
    })
    
    print("Result:", result.get("final_result"))
    return result

# Example 2: Integrating MCP into your existing workflow
class YourWorkflowState(TypedDict):
    messages: Annotated[List, "List of messages"]
    user_input: str
    mcp_result: Optional[Dict[str, Any]]
    final_response: str

async def create_your_custom_workflow():
    """Create your own custom workflow that includes MCP calls."""
    print("=== Custom Workflow with MCP Integration ===")
    
    # Initialize the MCP helper
    mcp_helper = MCPLangGraphHelper(debug_substr="")
    
    # Your custom nodes
    async def process_user_input(state: YourWorkflowState) -> Dict[str, Any]:
        """Process the user input and determine if we need to call MCP."""
        user_input = state.get("user_input", "")
        
        # Simple logic: if user mentions "pet", "create", "API", etc., use MCP
        if any(keyword in user_input.lower() for keyword in ["pet", "create", "api", "add", "delete", "update"]):
            return {
                "messages": state.get("messages", []) + [HumanMessage(content=user_input)],
                "user_request": user_input  # This will be used by MCP node
            }
        else:
            # Handle non-API requests normally
            return {
                "messages": state.get("messages", []) + [HumanMessage(content=user_input)],
                "final_response": f"I received your message: '{user_input}'. This doesn't seem to be an API request."
            }
    
    async def decide_next_step(state: YourWorkflowState) -> str:
        """Decide whether to call MCP or provide a regular response."""
        if "user_request" in state:
            return "mcp_call"
        else:
            return "regular_response"
    
    async def regular_response_node(state: YourWorkflowState) -> Dict[str, Any]:
        """Handle regular (non-API) responses."""
        return {
            "final_response": state.get("final_response", "No response generated")
        }
    
    # Create the workflow
    workflow = StateGraph(YourWorkflowState)
    
    # Add your custom nodes
    workflow.add_node("process_input", process_user_input)
    workflow.add_node("regular_response", regular_response_node)
    
    # Add MCP nodes
    workflow.add_node("mcp_call", mcp_helper.create_mcp_node())
    workflow.add_node("collect_params", mcp_helper.create_parameter_collector_node())
    workflow.add_node("mcp_complete", mcp_helper.create_complete_node())
    workflow.add_node("mcp_error", mcp_helper.create_error_node())
    
    # Add edges
    workflow.add_edge("process_input", "decide")
    workflow.add_conditional_edges(
        "decide",
        decide_next_step,
        {
            "mcp_call": "mcp_call",
            "regular_response": "regular_response"
        }
    )
    workflow.add_edge("regular_response", END)
    
    # MCP flow
    workflow.add_conditional_edges(
        "mcp_call",
        mcp_helper.create_conditional_router(),
        {
            "collect_params": "collect_params",
            "complete": "mcp_complete",
            "error": "mcp_error"
        }
    )
    workflow.add_edge("collect_params", "mcp_call")
    workflow.add_edge("mcp_complete", END)
    workflow.add_edge("mcp_error", END)
    
    # Set entry point
    workflow.set_entry_point("process_input")
    
    return workflow.compile()

# Example 3: Using MCP as a tool in a more complex workflow
async def create_complex_workflow():
    """Create a more complex workflow that uses MCP for specific tasks."""
    print("=== Complex Workflow with MCP Tools ===")
    
    mcp_helper = MCPLangGraphHelper(debug_substr="")
    
    class ComplexState(TypedDict):
        messages: Annotated[List, "List of messages"]
        task_type: str
        user_request: str
        mcp_result: Optional[Dict[str, Any]]
        analysis_result: str
        final_response: str
    
    async def analyze_task(state: ComplexState) -> Dict[str, Any]:
        """Analyze the task and determine the type."""
        user_request = state.get("user_request", "")
        
        # Simple task classification
        if any(word in user_request.lower() for word in ["pet", "animal", "create", "add", "delete", "update"]):
            task_type = "api_task"
        elif any(word in user_request.lower() for word in ["analyze", "summarize", "explain"]):
            task_type = "analysis_task"
        else:
            task_type = "general_task"
        
        return {
            "task_type": task_type,
            "messages": state.get("messages", []) + [HumanMessage(content=user_request)]
        }
    
    async def route_by_task_type(state: ComplexState) -> str:
        """Route based on task type."""
        task_type = state.get("task_type", "")
        
        if task_type == "api_task":
            return "mcp_call"
        elif task_type == "analysis_task":
            return "analysis"
        else:
            return "general_response"
    
    async def analysis_node(state: ComplexState) -> Dict[str, Any]:
        """Perform analysis (placeholder for your analysis logic)."""
        user_request = state.get("user_request", "")
        
        # Placeholder analysis
        analysis = f"Analysis of '{user_request}': This appears to be a request for analysis. In a real implementation, you would perform actual analysis here."
        
        return {
            "analysis_result": analysis,
            "final_response": analysis
        }
    
    async def general_response_node(state: ComplexState) -> Dict[str, Any]:
        """Handle general requests."""
        user_request = state.get("user_request", "")
        return {
            "final_response": f"General response to: '{user_request}'. I'm here to help with API tasks, analysis, or general questions."
        }
    
    # Create the workflow
    workflow = StateGraph(ComplexState)
    
    # Add nodes
    workflow.add_node("analyze_task", analyze_task)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("general_response", general_response_node)
    
    # Add MCP nodes
    workflow.add_node("mcp_call", mcp_helper.create_mcp_node())
    workflow.add_node("collect_params", mcp_helper.create_parameter_collector_node())
    workflow.add_node("mcp_complete", mcp_helper.create_complete_node())
    workflow.add_node("mcp_error", mcp_helper.create_error_node())
    
    # Add edges
    workflow.add_edge("analyze_task", "route")
    workflow.add_conditional_edges(
        "route",
        route_by_task_type,
        {
            "mcp_call": "mcp_call",
            "analysis": "analysis",
            "general_response": "general_response"
        }
    )
    workflow.add_edge("analysis", END)
    workflow.add_edge("general_response", END)
    
    # MCP flow
    workflow.add_conditional_edges(
        "mcp_call",
        mcp_helper.create_conditional_router(),
        {
            "collect_params": "collect_params",
            "complete": "mcp_complete",
            "error": "mcp_error"
        }
    )
    workflow.add_edge("collect_params", "mcp_call")
    workflow.add_edge("mcp_complete", END)
    workflow.add_edge("mcp_error", END)
    
    # Set entry point
    workflow.set_entry_point("analyze_task")
    
    return workflow.compile()

# Example usage
async def run_examples():
    """Run all examples."""
    print("Running MCP LangGraph integration examples...\n")
    
    # Example 1: Pre-built workflow
    await use_prebuilt_workflow()
    print("\n" + "="*60 + "\n")
    
    # Example 2: Custom workflow
    custom_workflow = await create_your_custom_workflow()
    result = await custom_workflow.ainvoke({
        "user_input": "Create a new pet named Fluffy",
        "messages": []
    })
    print("Custom workflow result:", result.get("final_response"))
    print("\n" + "="*60 + "\n")
    
    # Example 3: Complex workflow
    complex_workflow = await create_complex_workflow()
    result = await complex_workflow.ainvoke({
        "user_request": "Create a new pet named Buddy",
        "messages": []
    })
    print("Complex workflow result:", result.get("final_response"))

if __name__ == "__main__":
    asyncio.run(run_examples())
