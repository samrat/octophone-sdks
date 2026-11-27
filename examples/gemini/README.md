# Octophone + Gemini Live Example (Zero Frameworks)

Minimal direct **Gemini Live** (`google-genai`) + **Octophone Direct WebRTC** voice agent using `bridge_gemini_live` from `octophone.gemini`.

## Setup & Run

```sh
cd examples/gemini
uv sync
export OCTOPHONE_TOKEN="op_bot_..."
export GOOGLE_API_KEY="..."

uv run bot.py
```

Tap **Call** in Octophone and start talking.

## Environment variables

Reads `.env` from the repository root automatically:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | *(required)* | Google AI API key for Gemini Live |
| `OCTOPHONE_TOKEN` (or `BOT_TOKEN`) | *(required)* | Bot contact token |
| `OCTOPHONE_URL` | `wss://api.octophone.dev/bot/v1` | Octophone WebSocket gateway URL |
| `OCTOPHONE_GEMINI_VOICE` | `Charon` | Gemini Live voice |
| `OCTOPHONE_GEMINI_LIVE_MODEL` | `gemini-3.8-live` | Gemini Live model |
