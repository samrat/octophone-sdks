# octophone

Zero-dependency JavaScript / TypeScript SDK for [**Octophone**](https://octophone.dev) — an app for your voice agent.

Connect your voice agents straight to your iPhone (native lock-screen ringing, HD WebRTC audio, mid-call approval cards) without shipping a mobile app or buying phone numbers. Pure audio-in / audio-out relay.

Works in **Node.js 22+**, **browsers**, **Deno**, and **edge runtimes** using standard `WebSocket` and `RTCPeerConnection`.

## Installation

```sh
npm install octophone
```

## Quickstart

### Direct WebRTC Media Peer

```js
import { Octophone } from "octophone";
import { RTCPeerConnection } from "werift"; // or native globalThis.RTCPeerConnection in browsers/Deno

// Reads OCTOPHONE_TOKEN and OCTOPHONE_URL from process.env when omitted
const bot = new Octophone();

bot.onCallStarted(async (ev) => {
  const session = await bot.joinWebRTC(ev.call_id, { RTCPeerConnection });
  session.on("track", ({ track }) => {
    console.log(`Remote ${track.kind} track live`);
  });
});

await bot.connect();
```

### Passing Options Explicitly (Browser / Edge)

```ts
import { Octophone } from "octophone";

const bot = new Octophone({
  token: "op_bot_...",
  url: "wss://api.octophone.dev/bot/v1",
  mode: "realtime",
});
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
