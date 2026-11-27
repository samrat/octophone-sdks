# Octophone SDKs

Official SDKs and examples for [**Octophone**](https://octophone.dev) — the native phone for your voice agents.

Connect your Pipecat, LiveKit, OpenAI Live, Gemini Live, or custom voice/chat agents straight to your iPhone (native CallKit ringing, 48 kHz HD Opus WebRTC, mid-call sideband approval cards).

## Packages

| Package | Registry | Directory | Install |
| --- | --- | --- | --- |
| **Python SDK** | PyPI (`octophone`) | [`python/`](./python) | `pip install octophone` |
| **JavaScript / TypeScript SDK** | npm (`octophone`) | [`js/`](./js) | `npm install octophone` |

## Python Quickstart

```sh
pip install "octophone[pipecat]"   # or [livekit], [gemini], [openai], [webrtc]
```

```python
import os
from pipecat.pipeline.pipeline import Pipeline
from octophone.pipecat import OctophoneTransport

transport = OctophoneTransport(
    token=os.environ["OCTOPHONE_TOKEN"],
    sample_rate=16000,
)

pipeline = Pipeline([
    transport.input(),   # iPhone mic -> raw InputAudioRawFrame
    stt, llm, tts,       # your own voice stack
    transport.output(),  # raw audio -> HD Opus on iPhone
])

await transport.ring(reason="Staging canary passed. Promote?")
```

See [`python/README.md`](./python/README.md) for LiveKit, Gemini Live, OpenAI Live, and low-level WebRTC/WebSocket usage.

## JavaScript / TypeScript Quickstart

```sh
npm install octophone
```

```js
import { Octophone } from "octophone"

const bot = new Octophone() // reads OCTOPHONE_TOKEN from env

bot.onTurn(async (turn) => {
  turn.delta(`Heard you say: ${turn.text}`)
  turn.done()
})

await bot.connect()
```

See [`js/README.md`](./js/README.md) for Direct WebRTC and TypeScript usage.

## Examples

- [`examples/pipecat/`](./examples/pipecat) — Pipecat + Gemini Live over Direct WebRTC
- [`examples/livekit/`](./examples/livekit) — LiveKit Agents + Gemini Live over Direct WebRTC
- [`examples/gemini/`](./examples/gemini) — Direct Gemini Live (`google-genai`) with zero frameworks
- [`examples/openai/`](./examples/openai) — Direct OpenAI Live (`gpt-live-1.1`) with zero frameworks
- [`examples/echo_bot.mjs`](./examples/echo_bot.mjs), [`examples/llm_bot.mjs`](./examples/llm_bot.mjs), [`examples/claude_code_bot.mjs`](./examples/claude_code_bot.mjs), [`examples/realtime_bot.mjs`](./examples/realtime_bot.mjs) — Node.js bots
- [`examples/python_bot.py`](./examples/python_bot.py) — Minimal Python echo bot

## Configuration

Both SDKs default to the hosted Octophone gateway (`wss://api.octophone.dev/bot/v1`) and read the same environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OCTOPHONE_TOKEN` | *(required; falls back to `BOT_TOKEN`)* | Bot contact token |
| `OCTOPHONE_URL` | `wss://api.octophone.dev/bot/v1` | Gateway WebSocket URL (override for local/self-hosted dev) |

## License

MIT © [Samrat Man Singh](./LICENSE)
