#!/usr/bin/env python3
"""
Main Module

This module contains the main function and CLI argument parsing
for the Multi-API MCP client.

Quickstart:
  python -m venv .venv && source .venv/bin/activate
  python -m pip install -U pip
  python -m pip install langgraph langchain-openai langchain-mcp-adapters uv
  export OPENAI_API_KEY="sk-..."
  python main.py --prompt "Create a new pet named Rover with status=available."
  # If it asks for params, re-run with: --answers '{"body":{"name":"Rover","status":"available","photoUrls":["http://x"]}}'

Debug example (prints schema for tools containing "addpet"):
  python main.py --prompt "Create a new pet named Rover with status=available." --debug-substr addpet
"""

import os
import json
import argparse
import asyncio
from typing import Dict, Any

from .client import MultiAPIAgent

async def main():
    """Main function for the Multi-API MCP client."""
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
