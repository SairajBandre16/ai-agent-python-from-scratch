# AI Agent in Python from Scratch: Tool Calling with Ollama

Build an AI agent in Python from scratch with Ollama tool calling: a 217-line agent, safe file tools, approvals and results from 200+ runs on two local models.

Full walkthrough, explanations and test results: [AI Agent in Python from Scratch: Tool Calling with Ollama](https://ctrlautomate.dev/blog/ai-agent-python-from-scratch)

## Files

- `agent.py`
- `mini_agent.py`

## Install

```bash
pip install -r requirements.txt
```

## Tested with

Python 3.14.6, Python 3.11.18, Ollama 0.40.22, ollama-python 0.6.5, Qwen3 4B Instruct 2507, Qwen3 1.7B, Linux (tested 2026-12-25).

## Notes

- Read the post before running anything: it explains the settings, limits and safe defaults.
- Secrets come from environment variables. Never commit a `.env` file.

More code from the blog: [ctrlautomate-code](https://github.com/SairajBandre16/ctrlautomate-code). Blog: [Ctrl+Automate](https://ctrlautomate.dev).

## License

MIT
