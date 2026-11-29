# octophone

Python SDK for [**Octophone**](https://octophone.dev) — an app for your voice agent.

Connect your Pipecat, LiveKit, OpenAI Realtime, Gemini Live, or custom voice agents straight to your iPhone — native lock-screen ringing, HD WebRTC audio, and mid-call approval cards, without shipping a mobile app or buying phone numbers. Pure audio-in / audio-out relay with zero STT/TTS markup.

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

# Live voice call using your own API key
OCTOPHONE_TOKEN=op_... uvx octophone bridge --openai --ring "Deploy ready?"
OCTOPHONE_TOKEN=op_... uvx --from "octophone[gemini]" octophone bridge --gemini --ring "Deploy ready?"

# Pipe raw PCM (s16le) over stdin/stdout, or push a mid-call approval card
say "Build passed" -o - --data-format=LEI16@16000 \
  | OCTOPHONE_TOKEN=op_... uvx octophone call --ring "CI Alert" --stdin

OCTOPHONE_TOKEN=op_... uvx octophone call --ring "Promote?" \
  --card "Promote v2.4.1?" --actions "Approve,Rollback"
```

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
    transport.input(),   # iPhone mic -> InputAudioRawFrame
    stt, llm, tts,       # your own voice stack
    transport.output(),  # audio -> 48 kHz Opus on iPhone
])

await transport.ring(reason="Staging canary passed. Promote?")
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

await io.ring(reason="Deploy v2.4.1 ready for sign-off")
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

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `OCTOPHONE_TOKEN` | *(required)* | Bot contact token |
| `OCTOPHONE_URL` | `wss://api.octophone.dev/bot/v1` | WebSocket gateway URL (override for local dev) |

## Links

- Homepage: <https://octophone.dev>
- Source & Examples: <https://github.com/samrat/octophone-sdks>
- Issues: <https://github.com/samrat/octophone-sdks/issues>

## License

MIT
