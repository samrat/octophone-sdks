# Octophone + OpenAI Live Example (Zero Frameworks)

Minimal direct **OpenAI Live** (`gpt-live-1.1`, `wss://api.openai.com/v1/live/sessions`) + **Octophone Direct WebRTC** voice agent using `bridge_openai_live` from `octophone.openai`.

## Setup & Run

```sh
cd examples/openai
uv sync
export OCTOPHONE_TOKEN="op_bot_..."
export OPENAI_API_KEY="..."

uv run bot.py
```

Tap **Call** in Octophone and start talking.

## Environment variables

Reads `.env` from the repository root automatically:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | OpenAI API key for OpenAI Live |
| `OCTOPHONE_TOKEN` (or `BOT_TOKEN`) | *(required)* | Bot contact token |
| `OCTOPHONE_URL` | `wss://api.octophone.dev/bot/v1` | Octophone WebSocket gateway URL |
| `OCTOPHONE_OPENAI_VOICE` | `marin` | OpenAI Live voice |
| `OCTOPHONE_OPENAI_LIVE_MODEL` | `gpt-live-1.1` | OpenAI Live model |
