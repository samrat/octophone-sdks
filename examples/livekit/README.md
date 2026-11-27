# Octophone + LiveKit Agents (Gemini Live) Example

Minimal `OctophoneIO` + [LiveKit Agents](https://docs.livekit.io/agents/) + **Gemini Live** voice agent over Direct WebRTC (no LiveKit server required).

## Setup & Run

```sh
cd examples/livekit
uv sync
export OCTOPHONE_TOKEN="op_bot_..."
export GOOGLE_API_KEY="..."

uv run bot.py              # tap Call in Octophone to talk
uv run ring_once.py        # or ring your phone once
```

## Environment variables

Reads `.env` from the repository root automatically:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | *(required)* | Google AI API key for Gemini Live |
| `OCTOPHONE_TOKEN` (or `BOT_TOKEN`) | *(required)* | Bot contact token |
| `OCTOPHONE_URL` | `wss://api.octophone.dev/bot/v1` | Octophone WebSocket gateway URL |
| `OCTOPHONE_GEMINI_VOICE` | `Charon` | Gemini Live voice |
| `OCTOPHONE_GEMINI_LIVE_MODEL` | `gemini-3.8-live` | Gemini Live model |
