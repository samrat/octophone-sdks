#!/usr/bin/env node
// Minimal streaming LLM voice & chat bot over Octophone WS (Node 22+, zero npm deps).
// Supports OpenAI, OpenRouter, or Gemini (auto-detected from env or `.env`).
//
// Usage: OCTOPHONE_TOKEN="op_bot_..." node examples/llm_bot.mjs

import fs from "node:fs"
import path from "node:path"
import {fileURLToPath} from "node:url"
import {Octophone} from "../js/octophone.mjs"

const envPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../.env")
if (fs.existsSync(envPath)) {
  for (const line of fs.readFileSync(envPath, "utf8").split("\n")) {
    const m = line.trim().match(/^([^#=]+)=(.*)$/)
    if (m && !process.env[m[1].trim()]) {
      process.env[m[1].trim()] = m[2].trim().replace(/^["']|["']$/g, "")
    }
  }
}

const provider = process.env.OPENAI_API_KEY
  ? {
      name: "openai",
      endpoint: "https://api.openai.com/v1/chat/completions",
      apiKey: process.env.OPENAI_API_KEY,
      model: process.env.OCTOPHONE_LLM_MODEL || "gpt-4.1-mini",
    }
  : process.env.OPENROUTER_API_KEY
    ? {
        name: "openrouter",
        endpoint: "https://openrouter.ai/api/v1/chat/completions",
        apiKey: process.env.OPENROUTER_API_KEY,
        model: process.env.OCTOPHONE_LLM_MODEL || "google/gemini-2.5-flash",
      }
    : process.env.GOOGLE_API_KEY
      ? {
          name: "gemini",
          endpoint: "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
          apiKey: process.env.GOOGLE_API_KEY,
          model: process.env.OCTOPHONE_LLM_MODEL || "gemini-2.5-flash",
        }
      : null

if (!provider) {
  console.error("Set OPENAI_API_KEY, OPENROUTER_API_KEY, or GOOGLE_API_KEY.")
  process.exit(1)
}

const historyByThread = new Map()
const getHistory = (id) => {
  if (!historyByThread.has(id)) {
    historyByThread.set(id, [
      {role: "system", content: "You are a concise voice & chat assistant. Reply in 1-2 short sentences without markdown."},
    ])
  }
  return historyByThread.get(id)
}

async function streamCompletion(messages, signal, onToken) {
  const res = await fetch(provider.endpoint, {
    method: "POST",
    signal,
    headers: {Authorization: `Bearer ${provider.apiKey}`, "Content-Type": "application/json"},
    body: JSON.stringify({model: provider.model, stream: true, messages}),
  })
  if (!res.ok) throw new Error(`${provider.name} ${res.status}: ${(await res.text()).slice(0, 200)}`)

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ""
  let full = ""

  while (true) {
    const {done, value} = await reader.read()
    if (done) break
    buf += decoder.decode(value, {stream: true})
    const lines = buf.split("\n")
    buf = lines.pop() || ""

    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed.startsWith("data:")) continue
      const data = trimmed.slice(5).trim()
      if (data === "[DONE]") return full
      try {
        const tok = JSON.parse(data).choices?.[0]?.delta?.content
        if (tok) {
          full += tok
          onToken(tok)
        }
      } catch {}
    }
  }
  return full
}

const bot = new Octophone()

bot.onTurn(async (turn) => {
  console.log(`[${turn.channel}] You: ${turn.text}`)
  const history = getHistory(turn.threadId)
  history.push({role: "user", content: turn.text})
  turn.setState("thinking", `${provider.model}…`)

  try {
    const reply = await streamCompletion(history, turn.signal, (tok) => turn.delta(tok))
    if (turn.signal.aborted) {
      if (turn.spokenText) history.push({role: "assistant", content: turn.spokenText + " [interrupted]"})
      return
    }
    if (reply.trim()) history.push({role: "assistant", content: reply.trim()})
    turn.done()
  } catch (err) {
    if (turn.signal.aborted || err?.name === "AbortError") return
    console.error("[llm error]", err)
    turn.delta(`Error talking to ${provider.name}.`)
    turn.done()
  }
})

const info = await bot.connect()
console.log(`Connected "${info.name}" (@${info.handle}) -> ${provider.name}:${provider.model}`)
