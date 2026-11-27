#!/usr/bin/env node
// Minimal Octophone echo bot (Node 22+, zero npm deps).
// Usage: OCTOPHONE_TOKEN="op_bot_..." node examples/echo_bot.mjs

import {Octophone} from "../js/octophone.mjs"

const bot = new Octophone()

bot.onTurn(async (turn) => {
  console.log(`[${turn.channel}] You: ${turn.text}`)
  turn.delta(`Heard you say: ${turn.text}`)
  turn.done()
})

const info = await bot.connect()
console.log(`Connected "${info.name}" (@${info.handle}) — chat or tap Call to talk.`)
