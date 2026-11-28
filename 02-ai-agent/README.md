# Tool-Using AI Agent (from scratch)

An agent that decides when to search the web, do math, or check the date, then combines the results into an answer.
Built **without LangChain** on purpose, to show how the agent loop actually works.

## The loop
1. Send the task + tool schemas to the model.
2. If `stop_reason == "tool_use"`, run the requested tools and append the results as `tool_result` messages.
3. Repeat until the model answers in plain text, or `MAX_STEPS` is hit (guards against infinite loops).

## Run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
python agent.py "How many days until 2027-01-01, and what is that divided by 7?"
python agent.py "Search for the latest stable Python version and how many years since Python 3.0 (2008)."
```

## Design decisions
- Calculator uses `ast` parsing instead of `eval()`, so model-generated input cannot execute code.
- Tool errors are returned to the model as text so it can retry or change approach.
- Tool output is truncated to keep context small.

## Next steps
- Add conversation memory, parallel tool calls, and a test suite with mocked tools.
- Log token usage and cost per run.
