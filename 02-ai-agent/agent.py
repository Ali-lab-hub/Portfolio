"""A small tool-using agent built directly on Claude's tool-use API (no framework), so the loop is fully visible."""
import ast
import datetime as dt
import operator as op
import os
import sys

import anthropic
from duckduckgo_search import DDGS

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 8
client = anthropic.Anthropic()

# ---------- tools ----------
_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg}


def calculator(expression: str) -> str:
    """Safely evaluate arithmetic (no eval(), so no code execution)."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return str(ev(ast.parse(expression, mode="eval").body))


def web_search(query: str) -> str:
    results = DDGS().text(query, max_results=5)
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results) or "No results."


def current_date() -> str:
    return dt.date.today().isoformat()


TOOLS = {"calculator": calculator, "web_search": web_search, "current_date": current_date}

TOOL_SCHEMAS = [
    {"name": "calculator", "description": "Evaluate an arithmetic expression, e.g. '(12.5*4)/3'.",
     "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "web_search", "description": "Search the web for current information.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "current_date", "description": "Get today's date (ISO format).",
     "input_schema": {"type": "object", "properties": {}}},
]


# ---------- agent loop ----------
def run(task: str) -> str:
    messages = [{"role": "user", "content": task}]
    for step in range(1, MAX_STEPS + 1):
        resp = client.messages.create(
            model=MODEL, max_tokens=1000, tools=TOOL_SCHEMAS, messages=messages,
            system="You are a research assistant. Use tools when you need facts or math; do not guess.",
        )
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":  # model is done
            return "".join(b.text for b in resp.content if b.type == "text")

        results = []
        for block in resp.content:
            if block.type == "tool_use":
                print(f"[step {step}] {block.name}({block.input})")
                try:
                    out = TOOLS[block.name](**block.input)
                except Exception as e:  # return errors to the model so it can recover
                    out = f"Error: {e}"
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(out)[:4000]})
        messages.append({"role": "user", "content": results})
    return "Stopped: step limit reached."


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "What is today's date, and how many days are left until 2027-01-01?"
    print("\nFINAL ANSWER:\n" + run(task))
