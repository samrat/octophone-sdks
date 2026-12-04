# octophone

Python SDK for [**Octophone**](https://octophone.dev) — an app for your voice agent.

Connect your Pipecat, LiveKit, OpenAI Realtime, Gemini Live, or custom voice agents straight to your phone — native lock-screen ringing and 48 kHz WebRTC audio, without shipping a mobile app or buying phone numbers. Pure audio-in / audio-out relay.

## Installation

```sh
# Core SDK + Direct WebRTC + CLI (`octophone` command)
pip install octophone

# With optional framework / model extras
pip install "octophone[pipecat]"
pip install "octophone[livekit]"
pip install "octophone[gemini]"
```

## CLI (`uvx`)

```sh
# Zero-key HD WebRTC audio loopback
OCTOPHONE_TOKEN=op_... uvx octophone echo --ring

# Pipe raw PCM (s16le) over stdin/stdout straight into a call
say "Build passed" -o - --data-format=LEI16@16000 \
  | OCTOPHONE_TOKEN=op_... uvx octophone call --ring --stdin

# Live voice call — connects to OpenAI/Gemini directly from your machine
# phone <-> Octophone (audio) <-> your machine <-> OpenAI/Gemini (your key)
OCTOPHONE_TOKEN=op_... uvx octophone bridge --openai --ring
OCTOPHONE_TOKEN=op_... uvx --from "octophone[gemini]" octophone bridge --gemini --ring
```

> **Runs locally — your AI keys never touch Octophone.** `octophone bridge` opens two independent connections from your machine: `OCTOPHONE_TOKEN` connects to Octophone for WebRTC signaling, while `GEMINI_API_KEY` / `OPENAI_API_KEY` connects directly to Google or OpenAI ([`gemini.py`](https://github.com/samrat/octophone-sdks/blob/main/python/octophone/gemini.py) · [`openai.py`](https://github.com/samrat/octophone-sdks/blob/main/python/octophone/openai.py)). Published to PyPI from GitHub Actions via Trusted Publishing (PEP 740 attestations).

## MCP Server (Claude Code / Antigravity / Cursor)

Let your coding agent ring your phone, **inject fresh codebase context mid-call**, and **extract live transcripts, notes, decisions, and card taps** over 48 kHz Direct WebRTC:

```sh
# OpenAI Live (zero extra deps)
claude mcp add octophone \
  -e OCTOPHONE_TOKEN="op_bot_..." \
  -e OPENAI_API_KEY="sk-..." \
  -- uvx octophone mcp --openai

# Gemini Live
claude mcp add octophone \
  -e OCTOPHONE_TOKEN="op_bot_..." \
  -e GEMINI_API_KEY="..." \
  -- uvx --from "octophone[gemini]" octophone mcp --gemini
```

For **Antigravity** (`~/.gemini/config/mcp_config.json`):

```json
{
  "mcpServers": {
    "octophone": {
      "command": "uvx",
      "args": ["--from", "octophone[gemini]", "octophone", "mcp", "--gemini"],
      "env": {
        "OCTOPHONE_TOKEN": "op_bot_...",
        "GEMINI_API_KEY": "..."
      }
    }
  }
}
```

Exposed MCP tools (outbound-only — connects to `/bot/v1` while calls are active and disconnects automatically when idle): `start_call`, `inject_context`, `get_call`, `wait_for_call_event`, `send_card`, `end_call`, `list_calls`, `send_message`.

> **Multi-window / multi-host safe out of the box:** `octophone mcp` uses standard stdio with your MCP host (no port configuration needed), and transparently auto-spawns one shared local daemon on an ephemeral `127.0.0.1` port (`~/.octophone/mcp-daemon.json`). Multiple Antigravity, Claude Code, and Cursor windows sharing the same `OCTOPHONE_TOKEN` share one `/bot/v1` WebSocket with zero `4001` conflicts and can inject/extract context from the same live call; different tokens stay isolated. Pass `--standalone` to run strictly in-process, or `--http --port 41415` to expose a fixed Streamable HTTP endpoint (`GET /health`).

## Quickstart

### Pipecat

```python
import os
from pipecat.pipeline.pipeline import Pipeline
from octophone.pipecat import OctophoneTransport

transport = OctophoneTransport(
    token=os.environ["OCTOPHONE_TOKEN"],
    sample_rate=16000,
)

pipeline = Pipeline([
    transport.input(),   # phone mic -> InputAudioRawFrame
    stt, llm, tts,       # your own voice stack
    transport.output(),  # audio -> 48 kHz Opus on your phone
])

await transport.ring()
```

### LiveKit Agents

```python
import os
from livekit.agents import Agent, AgentSession
from octophone.livekit import OctophoneIO

io = OctophoneIO(token=os.environ["OCTOPHONE_TOKEN"])
session = AgentSession(
    stt="deepgram/nova-3",
    llm="openai/gpt-4.1-mini",
    tts="cartesia/sonic-2",
)
io.attach(session)

await io.ring()
await io.wait_for_call()
await session.start(agent=Agent(instructions="Be concise."))
```

### Gemini Live (Zero Frameworks)

```python
import asyncio
from octophone import Octophone
from octophone.gemini import bridge_gemini_live

bot = Octophone(mode="realtime")  # reads OCTOPHONE_TOKEN

@bot.on_call_started
async def on_call(ev):
    peer = await bot.join_webrtc(ev["call_id"])
    await bridge_gemini_live(peer)

asyncio.run(bot.run())
```

### OpenAI Live (Zero Frameworks)

```python
import asyncio
from octophone import Octophone
from octophone.openai import bridge_openai_live

bot = Octophone(mode="realtime")  # reads OCTOPHONE_TOKEN

@bot.on_call_started
async def on_call(ev):
    peer = await bot.join_webrtc(ev["call_id"])
    await bridge_openai_live(peer)

asyncio.run(bot.run())
```

## Configuration

| Environment Variable | Default                          | Purpose                                        |
| -------------------- | -------------------------------- | ---------------------------------------------- |
| `OCTOPHONE_TOKEN`    | _(required)_                     | Bot contact token                              |
| `OCTOPHONE_URL`      | `wss://api.octophone.dev/bot/v1` | WebSocket gateway URL (override for local dev) |

## Links

- Homepage: <https://octophone.dev>
- Source & Examples: <https://github.com/samrat/octophone-sdks>
- Issues: <https://github.com/samrat/octophone-sdks/issues>

## License

MIT
