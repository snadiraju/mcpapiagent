# Multi-API MCP Client

A Multi-API MCP client + LangGraph agent with:
- Strict JSON I/O (asks ALL missing params at once)
- Intent-aware tool filtering (create→POST/PUT, update→PUT/PATCH, delete→DELETE, get→GET)
- Optional DEBUG: print the selected tool's input schema

## Project Structure

The project has been split into multiple modules for better organization:

- **`server.py`** - MCP server configuration and agent policy
- **`client.py`** - MultiAPIAgent class and client-side functionality
- **`main.py`** - Main function and CLI argument parsing
- **`utils.py`** - Helper functions and utilities
- **`__init__.py`** - Package initialization and exports
- **`run.py`** - Simple script to run the main function

## Quickstart

```bash
# Setup environment
python -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
python -m pip install langgraph langchain-openai langchain-mcp-adapters uv

# Set environment variables
export OPENAI_API_KEY="sk-..."
export AZURE_KEY="your-azure-key"

# Run the client
python main.py --prompt "Create a new pet named Rover with status=available."

# If it asks for params, re-run with:
python main.py --prompt "Create a new pet named Rover with status=available." --answers '{"body":{"name":"Rover","status":"available","photoUrls":["http://x"]}}'
```

## Debug Mode

To print schemas for tools whose name contains a specific substring:

```bash
python main.py --prompt "Create a new pet named Rover with status=available." --debug-substr addpet
```

## Usage as a Package

You can also import and use the components directly:

```python
from mcpapiagent import MultiAPIAgent
from mcpapiagent.server import MCP_SERVERS

# Create an agent
agent = MultiAPIAgent(debug_substr="addpet")

# Use the agent
result = await agent.plan_or_execute("Create a new pet named Rover")
```

## LangGraph Integration

The MCP client can be easily integrated into your LangGraph workflows. Here are several ways to do it:

### Method 1: Using the Pre-built Workflow

```python
from mcpapiagent.langgraph_helper import create_simple_mcp_workflow

# Create a simple workflow
workflow = create_simple_mcp_workflow(debug_substr="")

# Run it
result = await workflow.ainvoke({
    "user_request": "Create a new pet named Rover with status=available",
    "messages": []
})
```

### Method 2: Using the Helper Class

```python
from mcpapiagent.langgraph_helper import MCPLangGraphHelper
from langgraph.graph import StateGraph, END

# Initialize the helper
mcp_helper = MCPLangGraphHelper(debug_substr="")

# Create your workflow
workflow = StateGraph(dict)

# Add MCP nodes
workflow.add_node("mcp_call", mcp_helper.create_mcp_node())
workflow.add_node("collect_params", mcp_helper.create_parameter_collector_node())
workflow.add_node("complete", mcp_helper.create_complete_node())

# Add edges
workflow.add_conditional_edges(
    "mcp_call",
    mcp_helper.create_conditional_router(),
    {
        "collect_params": "collect_params",
        "complete": "complete"
    }
)
workflow.add_edge("collect_params", "mcp_call")
workflow.add_edge("complete", END)

workflow.set_entry_point("mcp_call")
compiled_workflow = workflow.compile()
```

### Method 3: Direct Integration

```python
from mcpapiagent import MultiAPIAgent

# In your LangGraph node
async def my_mcp_node(state):
    agent = MultiAPIAgent()
    result = await agent.plan_or_execute(
        user_prompt=state["user_request"],
        provided_params=state.get("provided_params")
    )
    return {"mcp_result": result}
```

### Method 4: As a LangChain Tool

```python
from mcpapiagent.langgraph_integration_examples import create_mcp_langchain_tool

# Create a tool
mcp_tool = create_mcp_langchain_tool(MultiAPIAgent())

# Use in your workflow
workflow.add_node("mcp_tool", mcp_tool)
```

See `langgraph_integration_examples.py` and `your_workflow_example.py` for complete examples.

## Files

- **Original**: `mcp_multi_api.py` (kept for reference)
- **New Structure**:
  - `server.py` - Server configuration and policies
  - `client.py` - Agent implementation
  - `main.py` - CLI interface
  - `utils.py` - Helper functions
  - `run.py` - Simple runner script
