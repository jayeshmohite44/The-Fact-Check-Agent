# The-Fact-Check-Agent

Fact-checking Streamlit app that extracts claims from PDF files and verifies them with web evidence.

## Features

- Upload a PDF in the Streamlit UI
- Extract factual claims with an LLM
- Search evidence with **Serper** or **Tavily**
- Classify each claim as **Verified**, **Inaccurate**, or **False** with evidence and source URL

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## API keys

Provide keys in the sidebar, or through environment variables:

- `LLM_API_KEY` (or `OPENAI_API_KEY`)
- `SERPER_API_KEY` (when using Serper)
- `TAVILY_API_KEY` (when using Tavily)

The app uses OpenAI-compatible chat-completions APIs and defaults to `https://api.openai.com`.
