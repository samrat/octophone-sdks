# Octophone SDKs

Official SDKs and examples for [**Octophone**](https://octophone.dev) — an app for your voice agent.

Connect your Pipecat, LiveKit, OpenAI Realtime, Gemini Live, or custom voice agents straight to your phone — native lock-screen ringing and 48 kHz WebRTC audio, without shipping a mobile app or buying phone numbers. Pure audio-in / audio-out relay.

## Packages

| Package                         | Registry           | Directory             | Install                 |
| ------------------------------- | ------------------ | --------------------- | ----------------------- |
| **Python SDK**                  | PyPI (`octophone`) | [`python/`](./python) | `pip install octophone` |
| **JavaScript / TypeScript SDK** | npm (`octophone`)  | [`js/`](./js)         | `npm install octophone` |

## Zero-Install CLI (`uvx`)

Test your phone connection or ring yourself directly from the terminal with zero project setup:

```sh
# 1. Zero-key smoke test: ring your phone and loop back 48 kHz Opus audio
OCTOPHONE_TOKEN=op_... uvx octophone echo --ring

# 2. Pipe raw 16 kHz PCM straight into a native phone call
say "Build passed" -o - --data-format=LEI16@16000 \
  | OCTOPHONE_TOKEN=op_... uvx octophone call --ring --stdin

# 3. Live voice call — connects to OpenAI/Gemini directly from your machine
OCTOPHONE_TOKEN=op_... uvx octophone bridge --openai --ring
OCTOPHONE_TOKEN=op_... uvx --from "octophone[gemini]" octophone bridge --gemini --ring

# 4. MCP server for Claude Code / Antigravity / Cursor (live WebRTC calls + mid-call context injection)
OCTOPHONE_TOKEN=op_... OPENAI_API_KEY=... uvx octophone mcp --openai
OCTOPHONE_TOKEN=op_... GEMINI_API_KEY=... uvx --from "octophone[gemini]" octophone mcp --gemini
```

> **Runs locally — your AI keys never touch Octophone.** `octophone bridge` opens two independent connections from your machine: `OCTOPHONE_TOKEN` connects to Octophone for WebRTC signaling, while `GEMINI_API_KEY` / `OPENAI_API_KEY` connects directly to Google or OpenAI ([`gemini.py`](./python/octophone/gemini.py) · [`openai.py`](./python/octophone/openai.py)). Published to PyPI from this repo via GitHub Actions Trusted Publishing (PEP 740 attestations).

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
    transport.input(),   # phone mic -> raw InputAudioRawFrame
    stt, llm, tts,       # your own voice stack
    transport.output(),  # raw audio -> HD Opus on your phone
])

await transport.ring()
```

See [`python/README.md`](./python/README.md) for LiveKit, Gemini Live, OpenAI Live, and low-level WebRTC/WebSocket usage.

## JavaScript / TypeScript Quickstart

```sh
npm install octophone
```

```js
import { Octophone } from "octophone";
import { RTCPeerConnection } from "werift"; // or native globalThis.RTCPeerConnection in browsers/Deno

const bot = new Octophone(); // reads OCTOPHONE_TOKEN from env

bot.onCallStarted(async (ev) => {
  const session = await bot.joinWebRTC(ev.call_id, { RTCPeerConnection });
  session.on("track", ({ track }) => {
    console.log(`Remote ${track.kind} track live`);
  });
});

await bot.connect();
```

See [`js/README.md`](./js/README.md) for Direct WebRTC and TypeScript usage.

## Examples

- [`examples/pipecat/`](./examples/pipecat) — Pipecat + Gemini Live over Direct WebRTC
- [`examples/livekit/`](./examples/livekit) — LiveKit Agents + Gemini Live over Direct WebRTC
- [`examples/gemini/`](./examples/gemini) — Direct Gemini Live (`google-genai`) with zero frameworks
- [`examples/openai/`](./examples/openai) — Direct OpenAI Live (`gpt-live-1.1`) with zero frameworks
- [`examples/realtime_bot.mjs`](./examples/realtime_bot.mjs) — Node.js Direct WebRTC bot

## Configuration

Both SDKs default to the hosted Octophone gateway (`wss://api.octophone.dev/bot/v1`) and read the same environment variables:

| Variable          | Default                          | Purpose                                        |
| ----------------- | -------------------------------- | ---------------------------------------------- |
| `OCTOPHONE_TOKEN` | _(required)_                     | Bot contact token                              |
| `OCTOPHONE_URL`   | `wss://api.octophone.dev/bot/v1` | Gateway WebSocket URL (override for local dev) |

## License

MIT © [Samrat Man Singh](./LICENSE)
