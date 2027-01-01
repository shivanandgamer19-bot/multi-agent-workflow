# Relay · Multi-agent workflow

A Streamlit assistant built by Shivanand with Python, LangGraph, Groq and SQLite.

## Run locally

Use Python 3.12 in a virtual environment. Run `python -m pip install -r requirements.txt`.
Set GROQ_API_KEY in an untracked .env file or Streamlit Secrets. MODEL is optional and defaults to openai/gpt-oss-20b.
Run `python -m streamlit run app.py` or use `python team.py` for the terminal.
Run `python -m unittest -v` for offline tests. The tests use scripted model responses.

## Try it

- Ask for 15% off ₹2,400. Check the activity log for ₹360 and a final price of ₹2,040.
- Ask for a leave email without dates. Answer the follow-up in the same chat.
- Ask what day comes after 28 February 2028. Expect Tuesday, 29 February.

## How it works

The planner selects one action at a time and receives each result. It can ask once,
use decimal arithmetic or India-based calendar tools, or proceed to writing.
After five decisions the graph moves to writing. A reviewer can request one rewrite.
These roles share a model. Review can miss errors and a revised answer is not rechecked.
There is no web search, email delivery or arbitrary code execution.

The last four exchanges are summarized by truncation for context. Each chat uses a random thread ID.
New chat starts another thread. It does not erase SQLite checkpoints. Refreshing the page
can lose the thread ID, and hosting restarts may remove local data. Keep private data out.
A turn may use up to eight model calls before fallback attempts. Public deployment needs
appropriate quota controls and a data retention policy.

## Deployment

Use app.py as the Streamlit entry point. Keep the existing Groq secret on the host.
Test on a branch before merging. Never commit .env, secrets.toml, memory.db or a virtual environment.
