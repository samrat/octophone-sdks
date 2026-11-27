#!/usr/bin/env node
// Minimal Direct WebRTC media peer bot (JS SDK; requires global RTCPeerConnection or `npm i werift`).
// Usage: OCTOPHONE_TOKEN="op_bot_..." node examples/realtime_bot.mjs

import {Octophone} from "../js/octophone.mjs"

const RTCPeerConnection =
  globalThis.RTCPeerConnection ?? (await import("werift")).RTCPeerConnection

const sessions = new Map()
const bot = new Octophone({mode: "realtime"})

bot.onCallStarted(async (ev) => {
  const session = await bot.joinWebRTC(ev.call_id, {RTCPeerConnection})
  sessions.set(ev.call_id, session)
  session.on("track", ({track}) => {
    console.log(`[webrtc ${ev.call_id}] remote ${track.kind} track live`)
    // Pipe `track` into your voice stack (OpenAI Realtime, Gemini Live, etc.)
  })
  session.on("closed", () => sessions.delete(ev.call_id))
})

bot.onCallEnded((ev) => {
  sessions.get(ev.call_id)?.leave().catch(() => {})
  sessions.delete(ev.call_id)
})

const info = await bot.connect()
console.log(`Connected direct WebRTC bot "${info.name}" (@${info.handle}) — tap Call to connect.`)
