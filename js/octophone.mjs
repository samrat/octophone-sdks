// Zero-dependency Octophone JavaScript SDK (Node 22+, browsers, Deno, edge runtimes).
// Supports both managed voice bridge and direct WebRTC media peer bots.

export const DEFAULT_URL = "wss://api.octophone.dev/bot/v1"

function getEnv(name) {
  return globalThis.process?.env?.[name]
}

export class WebRTCCallSession {
  /**
   * Manages a single direct WebRTC peer connection to Octophone's Octoroom
   * SFU over the bot's existing `/bot/v1` WebSocket connection.
   *
   * Works with browser `RTCPeerConnection`, Deno, or Node WebRTC libraries
   * (`werift`, `node-datachannel`, etc.) passed via `RTCPeerConnection`.
   */
  constructor(bot, callId, opts = {}) {
    this.bot = bot
    this.callId = callId
    this.RTCPeerConnection = opts.RTCPeerConnection || globalThis.RTCPeerConnection
    this.publishSources = opts.publish || null
    this.iceCandidateWaitMs = opts.iceCandidateWaitMs ?? 150
    this.connectTimeoutMs = opts.connectTimeoutMs ?? 15_000

    this.pc = null
    this.participantId = null
    this.iceServers = []
    this.participants = []
    this.remoteTracks = new Map()
    this.localTracks = new Map()
    this._queue = Promise.resolve()
    this._listeners = {}
    this._closed = false
  }

  on(event, fn) {
    ;(this._listeners[event] ||= []).push(fn)
    return () => {
      this._listeners[event] = (this._listeners[event] || []).filter((f) => f !== fn)
    }
  }

  _emit(event, payload) {
    for (const fn of this._listeners[event] || []) {
      try {
        fn(payload)
      } catch (err) {
        console.error("[octophone webrtc listener]", err)
      }
    }
  }

  /**
   * Join the call room, publish the provided `{mic: track, camera?: track}`
   * tracks, complete the initial SDP handshake, and notify the SFU once
   * ICE/DTLS connects.
   */
  async join(tracks = {}) {
    if (!this.RTCPeerConnection) {
      throw new Error(
        "No RTCPeerConnection implementation available. Pass {RTCPeerConnection} (e.g. from werift) or run in a WebRTC-capable runtime.",
      )
    }

    this.bot._registerWebRTCSession(this.callId, this)

    const joinPayload = {type: "webrtc.join", call_id: this.callId}
    if (this.publishSources) joinPayload.publish = this.publishSources

    const joined = await this.bot._request(joinPayload, "webrtc.joined")
    this.participantId = joined.participant_id
    this.iceServers = joined.ice_servers || []
    this.participants = joined.participants || []
    this._emit("participants", this.participants)

    const pc = new this.RTCPeerConnection({
      iceServers: this.iceServers,
      bundlePolicy: "max-bundle",
    })
    this.pc = pc

    pc.onconnectionstatechange = () => {
      if (this.pc !== pc) return
      this._emit("connection", pc.connectionState)
    }

    pc.ontrack = (ev) => {
      this._emit("track", {
        track: ev.track,
        streams: ev.streams,
        transceiver: ev.transceiver,
        mid: ev.transceiver?.mid ?? null,
      })
    }

    const entries = Object.entries(tracks)
    if (entries.length === 0) {
      // Create a sendonly audio transceiver so the bot can immediately publish
      // or negotiate cleanly with the SFU.
      const tr = pc.addTransceiver("audio", {direction: "sendonly"})
      this.localTracks.set("mic", {track: tr.sender?.track || null, transceiver: tr, muted: false})
    } else {
      for (const [source, track] of entries) {
        const tr = pc.addTransceiver(track, {direction: "sendonly"})
        this.localTracks.set(source, {track, transceiver: tr, muted: false})
      }
    }

    const offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    await waitForFirstCandidate(pc, this.iceCandidateWaitMs)

    const mids = {}
    for (const [source, entry] of this.localTracks.entries()) {
      mids[source] = entry.transceiver.mid
    }

    const published = await this.bot._request(
      {
        type: "webrtc.publish",
        call_id: this.callId,
        sdp: pc.localDescription.sdp,
        mids,
      },
      "webrtc.published",
    )

    await pc.setRemoteDescription({type: "answer", sdp: published.sdp})
    await waitForPeerConnected(pc, this.connectTimeoutMs)
    this.bot._send({type: "webrtc.connected", call_id: this.callId})
    this._emit("connected", {participantId: this.participantId})
    return this
  }

  mute(source, muted) {
    const entry = this.localTracks.get(source)
    if (entry?.track) entry.track.enabled = !muted
    if (entry) entry.muted = muted
    this.bot._send({type: "webrtc.mute", call_id: this.callId, source, muted: Boolean(muted)})
  }

  sendTranscript(text, opts = {}) {
    return this.bot.sendTranscript(this.callId, text, opts)
  }

  async leave() {
    if (this._closed) return
    this._closed = true
    this.bot._unregisterWebRTCSession(this.callId, this)
    try {
      await this.bot._request({type: "webrtc.leave", call_id: this.callId}, "webrtc.left", 5000)
    } catch {}
    try {
      this.pc?.close()
    } catch {}
    this.pc = null
    this._emit("closed", {callId: this.callId})
  }

  _serially(fn) {
    this._queue = this._queue.then(fn).catch((err) => this._emit("error", err))
    return this._queue
  }

  _handleSignal(msg) {
    if (this._closed) return

    if (msg.type === "webrtc.renegotiate") {
      this._serially(async () => {
        if (!this.pc || this._closed) return
        await this.pc.setRemoteDescription({type: "offer", sdp: msg.sdp})
        const answer = await this.pc.createAnswer()
        await this.pc.setLocalDescription(answer)
        await this.bot._request(
          {
            type: "webrtc.answer",
            call_id: this.callId,
            op_id: msg.op_id,
            sdp: this.pc.localDescription.sdp,
          },
          "webrtc.ok",
        )
      })
      return
    }

    if (msg.type === "webrtc.close") {
      this._serially(async () => {
        if (!this.pc || this._closed) return
        const mids = msg.mids || []
        for (const tr of this.pc.getTransceivers()) {
          if (mids.includes(tr.mid)) tr.stop()
        }
        const offer = await this.pc.createOffer()
        await this.pc.setLocalDescription(offer)
        const resp = await this.bot._request(
          {
            type: "webrtc.close_offer",
            call_id: this.callId,
            op_id: msg.op_id,
            sdp: this.pc.localDescription.sdp,
          },
          "webrtc.close_answer",
        )
        await this.pc.setRemoteDescription({type: "answer", sdp: resp.sdp})
      })
      return
    }

    if (msg.type === "webrtc.tracks") {
      if (msg.reset) this.remoteTracks.clear()
      for (const mid of msg.removed || []) this.remoteTracks.delete(mid)
      for (const info of msg.added || []) this.remoteTracks.set(info.mid, info)
      this._emit("tracks", {
        added: msg.added || [],
        removed: msg.removed || [],
        reset: Boolean(msg.reset),
        all: [...this.remoteTracks.values()],
      })
      return
    }

    if (msg.type === "webrtc.room_event") {
      const p = msg.participant
      if (msg.event === "joined" && p) {
        this.participants = [...this.participants.filter((x) => x.id !== p.id), p]
      } else if (msg.event === "left" && p) {
        this.participants = this.participants.filter((x) => x.id !== p.id)
      } else if (p) {
        this.participants = this.participants.map((x) => (x.id === p.id ? p : x))
      }
      this._emit("room_event", {event: msg.event, participant: p})
      this._emit("participants", this.participants)
      return
    }

    if (msg.type === "webrtc.closed" || msg.type === "webrtc.kicked") {
      this._closed = true
      this.bot._unregisterWebRTCSession(this.callId, this)
      try {
        this.pc?.close()
      } catch {}
      this.pc = null
      this._emit("closed", {callId: this.callId, reason: msg.reason || "closed"})
    }
  }
}

function waitForFirstCandidate(pc, timeoutMs) {
  if (pc.iceGatheringState === "complete") return Promise.resolve(true)
  return new Promise((resolve) => {
    let done = false
    const finish = (found) => {
      if (done) return
      done = true
      clearTimeout(timer)
      pc.removeEventListener?.("icecandidate", onCand)
      pc.removeEventListener?.("icegatheringstatechange", onState)
      resolve(found)
    }
    const onCand = (ev) => {
      if (ev.candidate) finish(true)
    }
    const onState = () => {
      if (pc.iceGatheringState === "complete") finish(true)
    }
    const timer = setTimeout(() => finish(false), timeoutMs)
    if (pc.addEventListener) {
      pc.addEventListener("icecandidate", onCand)
      pc.addEventListener("icegatheringstatechange", onState)
    } else {
      const prevCand = pc.onicecandidate
      pc.onicecandidate = (ev) => {
        prevCand?.(ev)
        onCand(ev)
      }
    }
  })
}

function waitForPeerConnected(pc, timeoutMs) {
  if (pc.connectionState === "connected") return Promise.resolve()
  return new Promise((resolve, reject) => {
    let done = false
    const finish = (err) => {
      if (done) return
      done = true
      clearTimeout(timer)
      if (err) reject(err)
      else resolve()
    }
    const check = () => {
      if (pc.connectionState === "connected") finish(null)
      else if (pc.connectionState === "failed" || pc.connectionState === "closed") {
        finish(new Error(`PeerConnection ${pc.connectionState}`))
      }
    }
    const timer = setTimeout(() => finish(new Error("WebRTC connect timeout")), timeoutMs)
    if (pc.addEventListener) {
      pc.addEventListener("connectionstatechange", check)
    } else {
      const prev = pc.onconnectionstatechange
      pc.onconnectionstatechange = (ev) => {
        prev?.(ev)
        check()
      }
    }
  })
}

export class Octophone {
  constructor(token, opts = {}) {
    if (token && typeof token === "object") {
      opts = token
      token = opts.token
    }

    const resolvedToken = token || opts.token || getEnv("OCTOPHONE_TOKEN") || getEnv("BOT_TOKEN") || ""
    if (!resolvedToken) {
      throw new Error("Octophone requires a token (pass token or set OCTOPHONE_TOKEN / BOT_TOKEN)")
    }

    this.token = resolvedToken
    this.url = opts.url || getEnv("OCTOPHONE_URL") || DEFAULT_URL
    if (opts.capabilities) {
      this.capabilities = {...opts.capabilities}
    } else if (opts.mode === "realtime" || opts.mode === "webrtc") {
      this.capabilities = {mode: "realtime", audio: true, cards: true}
    } else {
      this.capabilities = {mode: opts.mode || "text_bridge", cards: true, vision: true}
    }
    this.reconnectMs = opts.reconnectMs ?? 2000

    this._turnHandler = null
    this._cardActionHandler = null
    this._callHandlers = {started: null, ended: null, text: null}
    this._activeTurns = new Map()
    this._pendingRequests = new Map()
    this._webrtcSessions = new Map()
    this._refSeq = 0
    this._ws = null
    this._closed = false
    this._pingTimer = null
  }

  onTurn(fn) {
    this._turnHandler = fn
    return this
  }

  onCardAction(fn) {
    this._cardActionHandler = fn
    return this
  }

  onCallStarted(fn) {
    this._callHandlers.started = fn
    return this
  }

  onCallEnded(fn) {
    this._callHandlers.ended = fn
    return this
  }

  onCallText(fn) {
    this._callHandlers.text = fn
    return this
  }

  /**
   * Join an active call as a direct WebRTC media peer.
   *
   * Example:
   *   const session = await bot.joinWebRTC(ev.call_id, {
   *     tracks: {mic: myAudioTrack},
   *     RTCPeerConnection,
   *   })
   */
  async joinWebRTC(callId, opts = {}) {
    const session = new WebRTCCallSession(this, callId, opts)
    await session.join(opts.tracks || {})
    return session
  }

  sendTranscript(callId, text, opts = {}) {
    return this._request(
      {
        type: "call.transcript",
        call_id: callId,
        role: opts.role || "bot",
        text,
        delta: opts.delta,
        message_id: opts.messageId || null,
        final: opts.final !== false,
      },
      "call.transcript.ack",
    )
  }

  endCall(callId, reason = "normal") {
    return this._request({type: "call.end", call_id: callId, reason}, "call.ended.ack")
  }

  async connect() {
    this._closed = false
    const sep = this.url.includes("?") ? "&" : "?"
    const wsUrl = `${this.url}${sep}token=${encodeURIComponent(this.token)}`

    return new Promise((resolve, reject) => {
      let settled = false
      const ws = new WebSocket(wsUrl)
      this._ws = ws

      ws.addEventListener("open", () => {
        this._send({type: "bot.ready", capabilities: this.capabilities})
      })

      ws.addEventListener("message", (event) => {
        let msg
        try {
          msg = JSON.parse(String(event.data))
        } catch {
          return
        }

        if (msg.type === "hello") {
          this.bot = msg.bot
          this._startHeartbeat(msg.heartbeat_ms || 30_000)
          if (!settled) {
            settled = true
            resolve(msg.bot)
          }
          return
        }

        this._dispatch(msg)
      })

      ws.addEventListener("error", (err) => {
        if (!settled) {
          settled = true
          reject(err)
        }
      })

      ws.addEventListener("close", () => {
        clearInterval(this._pingTimer)
        for (const entry of this._activeTurns.values()) entry.controller.abort()
        this._activeTurns.clear()
        for (const pending of this._pendingRequests.values()) {
          clearTimeout(pending.timer)
          pending.reject(new Error("WebSocket disconnected"))
        }
        this._pendingRequests.clear()
        for (const session of this._webrtcSessions.values()) {
          session._handleSignal({type: "webrtc.closed", reason: "disconnected"})
        }
        this._webrtcSessions.clear()

        if (!this._closed && this.reconnectMs > 0) {
          setTimeout(() => this.connect().catch(() => {}), this.reconnectMs)
        }
      })
    })
  }

  close() {
    this._closed = true
    clearInterval(this._pingTimer)
    this._ws?.close()
  }

  sendMessage(text, opts = {}) {
    this._send({
      type: "message.create",
      text,
      card: opts.card || null,
      call_id: opts.callId || null,
    })
  }

  ring(opts = {}) {
    this._send({
      type: "call.create",
      kind: opts.kind || "conversation",
      reason: opts.reason || opts.greeting || null,
      greeting: opts.greeting || null,
    })
  }

  sayOnCall(callId, text) {
    this._send({type: "call.say", call_id: callId, text})
  }

  _send(payload) {
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify(payload))
    }
  }

  _request(payload, expectedType, timeoutMs = 15_000) {
    const ref = `req_${++this._refSeq}`
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this._pendingRequests.delete(ref)
        reject(new Error(`Timeout waiting for ${expectedType}`))
      }, timeoutMs)
      this._pendingRequests.set(ref, {expectedType, resolve, reject, timer})
      this._send({...payload, ref})
    })
  }

  _registerWebRTCSession(callId, session) {
    this._webrtcSessions.set(callId, session)
  }

  _unregisterWebRTCSession(callId, session) {
    if (this._webrtcSessions.get(callId) === session) {
      this._webrtcSessions.delete(callId)
    }
  }

  _startHeartbeat(ms) {
    clearInterval(this._pingTimer)
    this._pingTimer = setInterval(() => {
      this._send({type: "ping", ts: Date.now()})
    }, ms)
  }

  async _dispatch(msg) {
    if (msg.ref && this._pendingRequests.has(msg.ref)) {
      const pending = this._pendingRequests.get(msg.ref)
      this._pendingRequests.delete(msg.ref)
      clearTimeout(pending.timer)
      if (msg.type === "error" || msg.type === "webrtc.error") {
        pending.reject(new Error(msg.code || msg.type))
      } else {
        pending.resolve(msg)
      }
      return
    }

    if (typeof msg.type === "string" && msg.type.startsWith("webrtc.")) {
      const session = this._webrtcSessions.get(msg.call_id)
      if (session) session._handleSignal(msg)
      return
    }

    if (msg.type === "turn.create" && this._turnHandler) {
      const controller = new AbortController()
      const turn = {
        turnId: msg.turn_id,
        threadId: msg.thread_id,
        callId: msg.call_id,
        channel: msg.channel,
        user: msg.user,
        text: msg.input?.text || "",
        frames: msg.input?.frames || [],
        signal: controller.signal,
        spokenText: "",
        droppedMs: null,
        setState: (state, label) =>
          this._send({
            type: "bot.state",
            turn_id: msg.turn_id,
            call_id: msg.call_id,
            state,
            label,
          }),
        delta: (text) =>
          this._send({type: "reply.delta", turn_id: msg.turn_id, text}),
        card: (card) =>
          this._send({type: "reply.card", turn_id: msg.turn_id, ...card}),
        done: () => {
          this._activeTurns.delete(msg.turn_id)
          this._send({type: "reply.done", turn_id: msg.turn_id})
        },
      }

      this._activeTurns.set(msg.turn_id, {controller, turn})

      try {
        await this._turnHandler(turn)
      } catch (err) {
        if (!controller.signal.aborted) {
          turn.delta(`Error: ${err?.message || err}`)
        }
      } finally {
        if (this._activeTurns.has(msg.turn_id)) {
          turn.done()
        }
      }
      return
    }

    if (msg.type === "turn.interrupted") {
      const entry = this._activeTurns.get(msg.turn_id)
      if (entry) {
        entry.turn.spokenText = msg.spoken_text || ""
        entry.turn.droppedMs = msg.dropped_ms ?? null
        entry.controller.abort()
        this._activeTurns.delete(msg.turn_id)
      }
      return
    }

    if (msg.type === "card.action" && this._cardActionHandler) {
      await this._cardActionHandler({
        threadId: msg.thread_id,
        callId: msg.call_id,
        messageId: msg.message_id,
        actionId: msg.action_id,
        say: (text) => {
          if (msg.call_id) this.sayOnCall(msg.call_id, text)
          else this.sendMessage(text)
        },
      })
      return
    }

    if (msg.type === "call.started" && this._callHandlers.started) {
      this._callHandlers.started(msg)
    }

    if (msg.type === "call.text" && this._callHandlers.text) {
      this._callHandlers.text(msg)
    }

    if (msg.type === "call.ended") {
      const session = this._webrtcSessions.get(msg.call_id)
      if (session) session._handleSignal({type: "webrtc.closed", reason: msg.reason || "ended"})
      if (this._callHandlers.ended) this._callHandlers.ended(msg)
    }
  }
}
