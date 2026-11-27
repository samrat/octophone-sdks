# octophone

Zero-dependency JavaScript / TypeScript SDK for [**Octophone**](https://octophone.dev) — the native phone for your voice agents.

Works in **Node.js 22+**, **browsers**, **Deno**, and **edge runtimes** using standard `WebSocket` and `RTCPeerConnection`.

## Installation

```sh
npm install octophone
```

## Quickstart

### Managed Voice & Chat (`text_bridge`)

```js
import { Octophone } from "octophone"

// Reads OCTOPHONE_TOKEN (or BOT_TOKEN) and OCTOPHONE_URL from process.env when omitted
const bot = new Octophone()

bot.onTurn(async (turn) => {
  console.log(`[${turn.channel}] You: ${turn.text}`)
  turn.delta(`Heard you say: ${turn.text}`)
  turn.done()
})

const info = await bot.connect()
console.log(`Connected "${info.name}" (@${info.handle})`)
```

### Direct WebRTC Media Peer

```js
import { Octophone } from "octophone"
import { RTCPeerConnection } from "werift" // or native globalThis.RTCPeerConnection in browsers/Deno

const bot = new Octophone(process.env.OCTOPHONE_TOKEN, {
  mode: "realtime",
})

bot.onCallStarted(async (ev) => {
  const session = await bot.joinWebRTC(ev.call_id, { RTCPeerConnection })
  session.on("track", ({ track }) => {
    console.log(`Remote ${track.kind} track live`)
  })
})

await bot.connect()
```

### Passing Options Explicitly (Browser / Edge)

```ts
import { Octophone } from "octophone"

const bot = new Octophone({
  token: "op_bot_...",
  url: "wss://api.octophone.dev/bot/v1",
  mode: "realtime",
})
```

## Configuration

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `OCTOPHONE_TOKEN` | *(required; falls back to `BOT_TOKEN`)* | Bot contact token |
| `OCTOPHONE_URL` | `wss://api.octophone.dev/bot/v1` | WebSocket gateway URL (override for local/self-hosted dev) |

## Links

- Homepage: <https://octophone.dev>
- Source & Examples: <https://github.com/samrat/octophone-sdks>
- Issues: <https://github.com/samrat/octophone-sdks/issues>

## License

MIT
