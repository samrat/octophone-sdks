#!/usr/bin/env node
// Minimal Claude Code voice & chat bot over Octophone WS.
// Usage: REPO_DIR="." OCTOPHONE_TOKEN="op_bot_..." node examples/claude_code_bot.mjs

import {spawn} from "node:child_process"
import path from "node:path"
import {Octophone} from "../js/octophone.mjs"

const repoDir = path.resolve(process.env.REPO_DIR || process.cwd())
const sessionByThread = new Map()

const bot = new Octophone()

bot.onTurn(async (turn) => {
  console.log(`[${turn.channel}] You: ${turn.text}`)
  turn.setState("thinking", `Claude Code (${path.basename(repoDir)})…`)

  const prompt =
    turn.channel === "voice"
      ? `Answer in 2-4 brief spoken sentences (no markdown).\n\n${turn.text}`
      : turn.text

  const args = ["-p", prompt, "--output-format", "stream-json", "--verbose", "--include-partial-messages"]
  if (sessionByThread.has(turn.threadId)) args.push("--resume", sessionByThread.get(turn.threadId))

  const child = spawn("claude", args, {cwd: repoDir, stdio: ["ignore", "pipe", "pipe"]})
  turn.signal.addEventListener("abort", () => child.kill("SIGTERM"))

  let buf = ""
  let emitted = false

  await new Promise((resolve) => {
    child.stdout.on("data", (chunk) => {
      buf += chunk.toString("utf8")
      const lines = buf.split("\n")
      buf = lines.pop() || ""
      for (const line of lines) {
        if (!line.trim()) continue
        let ev
        try {
          ev = JSON.parse(line)
        } catch {
          continue
        }
        if (ev.session_id) sessionByThread.set(turn.threadId, ev.session_id)
        const delta = ev.type === "stream_event" && ev.event?.type === "content_block_delta" && ev.event.delta?.text
        if (delta) {
          emitted = true
          turn.delta(delta)
        } else if (ev.type === "result" && !emitted && ev.result) {
          emitted = true
          turn.delta(ev.result)
        }
      }
    })
    child.on("close", resolve)
    child.on("error", (err) => {
      if (!emitted) turn.delta(`Failed to run claude CLI: ${err.message}`)
      resolve()
    })
  })

  if (!turn.signal.aborted) turn.done()
})

const info = await bot.connect()
console.log(`Connected "${info.name}" (@${info.handle}) -> Claude Code in ${repoDir}`)
