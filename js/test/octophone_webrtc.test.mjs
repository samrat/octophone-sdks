import assert from "node:assert/strict"
import test from "node:test"
import {DEFAULT_URL, Octophone} from "../octophone.mjs"

class FakePeerConnection {
  constructor(config) {
    this.config = config
    this.connectionState = "new"
    this.iceGatheringState = "complete"
    this.localDescription = null
    this.remoteDescription = null
    this.transceivers = []
    this.listeners = {}
  }

  addEventListener(type, fn) {
    ;(this.listeners[type] ||= []).push(fn)
  }

  removeEventListener(type, fn) {
    this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn)
  }

  _emit(type, ev = {}) {
    for (const fn of this.listeners[type] || []) fn(ev)
    if (typeof this[`on${type}`] === "function") this[`on${type}`](ev)
  }

  addTransceiver(trackOrKind, opts) {
    const mid = String(this.transceivers.length)
    const tr = {
      mid,
      kind: typeof trackOrKind === "string" ? trackOrKind : trackOrKind.kind,
      direction: opts?.direction || "sendonly",
      sender: {track: typeof trackOrKind === "string" ? null : trackOrKind},
      stopped: false,
      stop() {
        this.stopped = true
      },
    }
    this.transceivers.push(tr)
    return tr
  }

  getTransceivers() {
    return this.transceivers
  }

  async createOffer() {
    return {type: "offer", sdp: "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=mid:0\r\n"}
  }

  async createAnswer() {
    return {type: "answer", sdp: "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=mid:1\r\n"}
  }

  async setLocalDescription(desc) {
    this.localDescription = desc
  }

  async setRemoteDescription(desc) {
    this.remoteDescription = desc
    if (desc.type === "answer" && this.connectionState !== "connected") {
      this.connectionState = "connected"
      queueMicrotask(() => this._emit("connectionstatechange"))
    }
  }

  close() {
    this.connectionState = "closed"
  }
}

test("WebRTCCallSession runs full direct WebRTC signaling handshake over /bot/v1", async () => {
  const sent = []
  const bot = new Octophone("op_bot_test", {
    url: "ws://localhost:4000/bot/v1",
    capabilities: {mode: "realtime"},
  })

  // Stub live WebSocket send to drive server replies deterministically
  bot._ws = {
    readyState: 1,
    send(raw) {
      const msg = JSON.parse(raw)
      sent.push(msg)

      queueMicrotask(() => {
        if (msg.type === "webrtc.join") {
          bot._dispatch({
            type: "webrtc.joined",
            ref: msg.ref,
            call_id: msg.call_id,
            participant_id: "p_bot",
            ice_servers: [],
            participants: [],
          })
        } else if (msg.type === "webrtc.publish") {
          bot._dispatch({
            type: "webrtc.published",
            ref: msg.ref,
            call_id: msg.call_id,
            sdp: "v=0\r\nanswer-from-sfu\r\n",
          })
        } else if (msg.type === "webrtc.connected") {
          bot._dispatch({
            type: "webrtc.renegotiate",
            call_id: msg.call_id,
            op_id: "op_1",
            sdp: "v=0\r\noffer-from-sfu\r\n",
          })
        } else if (msg.type === "webrtc.answer") {
          bot._dispatch({type: "webrtc.ok", ref: msg.ref, call_id: msg.call_id, op: "answer"})
          bot._dispatch({
            type: "webrtc.tracks",
            call_id: msg.call_id,
            added: [{mid: "1", kind: "audio", source: "mic", participant_id: "p_human"}],
            removed: [],
            reset: false,
          })
        } else if (msg.type === "webrtc.leave") {
          bot._dispatch({type: "webrtc.left", ref: msg.ref, call_id: msg.call_id})
        }
      })
    },
  }

  const receivedTracks = []
  const session = await bot.joinWebRTC("call_123", {RTCPeerConnection: FakePeerConnection})
  session.on("tracks", (ev) => receivedTracks.push(...ev.all))

  // Wait for renegotiation + tracks microtasks
  await new Promise((r) => setTimeout(r, 20))

  assert.equal(session.participantId, "p_bot")
  assert.deepEqual(
    sent.map((m) => m.type),
    ["webrtc.join", "webrtc.publish", "webrtc.connected", "webrtc.answer"],
  )
  assert.equal(session.remoteTracks.size, 1)
  assert.equal(session.remoteTracks.get("1").source, "mic")

  await session.leave()
  assert.equal(sent.at(-1).type, "webrtc.leave")
})

test("Octophone defaults to production URL, realtime mode, and reads OCTOPHONE_TOKEN without BOT_TOKEN fallback", () => {
  const prevOctoToken = process.env.OCTOPHONE_TOKEN
  const prevBotToken = process.env.BOT_TOKEN
  const prevUrl = process.env.OCTOPHONE_URL

  try {
    delete process.env.OCTOPHONE_TOKEN
    delete process.env.BOT_TOKEN
    delete process.env.OCTOPHONE_URL

    assert.throws(() => new Octophone(), /OCTOPHONE_TOKEN/)

    process.env.BOT_TOKEN = "op_legacy"
    assert.throws(() => new Octophone(), /OCTOPHONE_TOKEN/)

    process.env.OCTOPHONE_TOKEN = "op_primary"
    const defaults = new Octophone()
    assert.equal(defaults.token, "op_primary")
    assert.equal(defaults.url, DEFAULT_URL)
    assert.equal(defaults.url, "wss://api.octophone.dev/bot/v1")
    assert.deepEqual(defaults.capabilities, {mode: "realtime", audio: true, cards: true})

    process.env.OCTOPHONE_URL = "ws://localhost:4050/bot/v1"
    const customUrl = new Octophone({mode: "realtime"})
    assert.equal(customUrl.token, "op_primary")
    assert.equal(customUrl.url, "ws://localhost:4050/bot/v1")
    assert.deepEqual(customUrl.capabilities, {mode: "realtime", audio: true, cards: true})
  } finally {
    if (prevOctoToken === undefined) delete process.env.OCTOPHONE_TOKEN
    else process.env.OCTOPHONE_TOKEN = prevOctoToken
    if (prevBotToken === undefined) delete process.env.BOT_TOKEN
    else process.env.BOT_TOKEN = prevBotToken
    if (prevUrl === undefined) delete process.env.OCTOPHONE_URL
    else process.env.OCTOPHONE_URL = prevUrl
  }
})

test("Octophone works cleanly when globalThis.process is undefined (browser/edge portability)", () => {
  const originalProcess = globalThis.process
  try {
    Object.defineProperty(globalThis, "process", {
      value: undefined,
      configurable: true,
      writable: true,
    })
    const bot = new Octophone({token: "op_browser_token"})
    assert.equal(bot.token, "op_browser_token")
    assert.equal(bot.url, DEFAULT_URL)
  } finally {
    Object.defineProperty(globalThis, "process", {
      value: originalProcess,
      configurable: true,
      writable: true,
    })
  }
})
