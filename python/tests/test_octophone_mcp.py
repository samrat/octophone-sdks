"""
Unit and end-to-end protocol tests for `octophone.mcp` (`octophone mcp`).
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from octophone import CardAction  # noqa: E402
from octophone import cli as octophone_cli  # noqa: E402
from octophone.mcp import (  # noqa: E402
    MCPTokenRouter,
    OctophoneMCPHTTPServer,
    OctophoneMCPServer,
    PROTOCOL_VERSION,
    StdioHTTPProxy,
    TOOLS,
    ensure_http_daemon,
    normalize_card_actions,
    parse_bot_specs,
    probe_http_daemon,
    resolve_provider,
)
from octophone.openai import inject_openai_context  # noqa: E402


class FakePeer:
    def __init__(self, call_id: str) -> None:
        self.call_id = call_id
        self._closed = False
        self.left = False

    async def leave(self) -> None:
        self._closed = True
        self.left = True


class FakeBot:
    """In-memory mock of `octophone.Octophone` for fast deterministic MCP tests."""

    def __init__(self) -> None:
        self.connected = False
        self.closed = False
        self.bot_info: dict[str, Any] = {"id": "bot_1", "name": "Test Bot", "handle": "test"}
        self._on_call_started: Any = None
        self._on_call_ended: Any = None
        self._on_card_action: Any = None
        self.ring_calls: list[dict[str, Any]] = []
        self.joined_calls: list[str] = []
        self.ended_calls: list[tuple[str, str]] = []
        self.sent_cards: list[dict[str, Any]] = []
        self.sent_messages: list[dict[str, Any]] = []
        self._call_seq = 0

    def on_call_started(self, fn: Any) -> Any:
        self._on_call_started = fn
        return fn

    def on_call_ended(self, fn: Any) -> Any:
        self._on_call_ended = fn
        return fn

    def on_card_action(self, fn: Any) -> Any:
        self._on_card_action = fn
        return fn

    async def connect(self, timeout: float = 15.0) -> dict[str, Any]:
        self.connected = True
        return self.bot_info

    async def close(self) -> None:
        self.connected = False
        self.closed = True

    async def ring(self, greeting: str | None = None, kind: str = "conversation") -> dict[str, Any]:
        self._call_seq += 1
        call_id = f"call_mcp_{self._call_seq}"
        self.ring_calls.append({"call_id": call_id, "greeting": greeting, "kind": kind})
        return {"type": "call.ringing", "call_id": call_id, "mode": "realtime"}

    async def join_webrtc(self, call_id: str, **_kwargs: Any) -> FakePeer:
        self.joined_calls.append(call_id)
        return FakePeer(call_id)

    async def end_call(self, call_id: str, reason: str = "normal") -> dict[str, Any]:
        self.ended_calls.append((call_id, reason))
        return {"type": "call.ended.ack", "call_id": call_id, "status": "ended"}

    async def send_card(
        self,
        title: str,
        body: str = "",
        actions: list[dict[str, str]] | None = None,
        *,
        call_id: str | None = None,
        text: str = "",
    ) -> None:
        self.sent_cards.append(
            {"title": title, "body": body, "actions": actions or [], "call_id": call_id, "text": text}
        )

    async def send_message(
        self,
        text: str,
        card: dict[str, Any] | None = None,
        *,
        call_id: str | None = None,
    ) -> None:
        self.sent_messages.append({"text": text, "card": card, "call_id": call_id})

    async def emit_call_started(self, call_id: str) -> None:
        if self._on_call_started is not None:
            await self._on_call_started({"type": "call.started", "call_id": call_id})

    async def emit_call_ended(self, call_id: str, reason: str = "hangup") -> None:
        if self._on_call_ended is not None:
            await self._on_call_ended({"type": "call.ended", "call_id": call_id, "reason": reason})

    async def emit_card_action(self, call_id: str | None, action_id: str) -> None:
        if self._on_card_action is not None:
            action = CardAction(
                thread_id="thr_1",
                call_id=call_id,
                message_id="msg_card_1",
                action_id=action_id,
                _bot=self,  # type: ignore[arg-type]
            )
            await self._on_card_action(action)


class FakeLiveHandle:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


def _parse_tool_json(result: dict[str, Any]) -> dict[str, Any]:
    assert result["isError"] is False, f"Unexpected tool error: {result}"
    return json.loads(result["content"][0]["text"])


class TestOctophoneMCPUnit(unittest.TestCase):
    def test_cli_parser_mcp_flags(self) -> None:
        parser = octophone_cli.build_parser()
        args = parser.parse_args(
            ["mcp", "--gemini", "--video", "--bot-name", "Neon", "--voice", "Charon"]
        )
        self.assertEqual(args.command, "mcp")
        self.assertTrue(args.gemini)
        self.assertFalse(args.openai)
        self.assertTrue(args.video)
        self.assertEqual(args.bot_name, "Neon")
        self.assertEqual(args.voice, "Charon")

        http_args = parser.parse_args(
            [
                "mcp",
                "--http",
                "--host",
                "127.0.0.1",
                "--port",
                "41415",
                "--bot",
                "agy=op_bot_agy",
                "--bot",
                "claude=op_bot_claude",
            ]
        )
        self.assertTrue(http_args.http)
        self.assertEqual(http_args.host, "127.0.0.1")
        self.assertEqual(http_args.port, 41415)
        self.assertEqual(parse_bot_specs(http_args.bot), {"agy": "op_bot_agy", "claude": "op_bot_claude"})
        with self.assertRaises(ValueError):
            parse_bot_specs(["missing_equals"])

    def test_resolve_provider_precedence(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                resolve_provider()
            self.assertEqual(resolve_provider("gemini"), "gemini")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            self.assertEqual(resolve_provider(), "openai")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem-test"}, clear=True):
            self.assertEqual(resolve_provider(), "gemini")

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-test", "OCTOPHONE_MCP_PROVIDER": "gemini"},
            clear=True,
        ):
            self.assertEqual(resolve_provider(), "gemini")

    def test_normalize_card_actions(self) -> None:
        actions = normalize_card_actions(
            ["Approve", {"id": "rollback", "label": "Rollback", "style": "danger"}, "Approve"]
        )
        self.assertEqual(
            actions,
            [
                {"id": "approve", "label": "Approve"},
                {"id": "rollback", "label": "Rollback", "style": "danger"},
                {"id": "approve_2", "label": "Approve"},
            ],
        )


class TestOctophoneMCPAsync(unittest.IsolatedAsyncioTestCase):
    async def test_inject_openai_context_helper(self) -> None:
        ws = FakeLiveHandle()
        await inject_openai_context(ws, "Tests passed on branch main", speak_now=True)
        await inject_openai_context(ws, "User prefers Postgres", speak_now=False)

        self.assertEqual(len(ws.sent), 2)
        self.assertEqual(ws.sent[0]["type"], "session.commentary.append")
        self.assertEqual(ws.sent[0]["content"], "Tests passed on branch main")
        self.assertIn("[Background context", ws.sent[1]["content"])

    async def test_json_rpc_initialize_list_and_stdio_loop(self) -> None:
        bot = FakeBot()
        server = OctophoneMCPServer(
            provider="openai",
            quiet=True,
            bot_factory=lambda: bot,  # type: ignore[arg-type]
        )

        # Lazy connect: bot should NOT connect on server creation when listen=False
        self.assertFalse(bot.connected)

        stdin_payload = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "unknown/method"}),
            ]
        ) + "\n"
        out_buf = io.StringIO()

        code = await server.serve_stdio(stdin=io.StringIO(stdin_payload), stdout=out_buf)
        self.assertEqual(code, 0)
        self.assertFalse(bot.connected)

        responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        by_id = {r["id"]: r for r in responses}
        self.assertEqual(by_id[1]["result"]["protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(by_id[2]["result"], {})
        tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
        self.assertEqual(tool_names, [t["name"] for t in TOOLS])
        self.assertEqual(by_id[4]["error"]["code"], -32601)

    async def test_rejects_pairing_key_token(self) -> None:
        server = OctophoneMCPServer(token="op_pair_abc123", provider="openai", quiet=True)
        res = await server.call_tool("start_call", {"topic": "Test"})
        self.assertTrue(res["isError"])
        self.assertIn("pairing key", res["content"][0]["text"])

    async def test_full_call_lifecycle_inject_extract_needs_info_and_cards(self) -> None:
        bot = FakeBot()
        injected_log: list[tuple[str, str, bool]] = []
        bridge_release = asyncio.Event()
        bridge_hooks: dict[str, Any] = {}

        async def fake_bridge(
            _srv: OctophoneMCPServer,
            record: Any,
            _peer: Any,
            on_tool_call: Any,
            on_session_ready: Any,
            on_transcript: Any,
        ) -> None:
            handle = FakeLiveHandle()
            bridge_hooks["handle"] = handle
            bridge_hooks["on_tool_call"] = on_tool_call
            bridge_hooks["on_transcript"] = on_transcript
            await on_session_ready(handle)
            await bridge_release.wait()

        async def fake_injector(record: Any, text: str, speak_now: bool) -> None:
            injected_log.append((record.call_id, text, speak_now))

        server = OctophoneMCPServer(
            provider="openai",
            quiet=True,
            bot_factory=lambda: bot,  # type: ignore[arg-type]
            bridge_runner=fake_bridge,
            context_injector=fake_injector,
        )

        try:
            # 1. Start outbound call (returns immediately while ringing)
            started = _parse_tool_json(
                await server.call_tool(
                    "start_call",
                    {
                        "topic": "Deploy v2.4.1",
                        "brief": "Canary metrics are green.",
                        "mode": "checkin",
                    },
                )
            )
            call_id = started["call_id"]
            self.assertEqual(started["status"], "ringing")
            self.assertTrue(bot.connected)

            # 2. Inject context while still ringing -> queued
            queued = _parse_tool_json(
                await server.call_tool(
                    "inject_context",
                    {"call_id": call_id, "text": "Also mention p99 latency dropped 15%."},
                )
            )
            self.assertEqual(queued["delivered"], "queued")

            # 3. User answers -> queued context flushes automatically
            await bot.emit_call_started(call_id)
            ev_answered = _parse_tool_json(
                await server.call_tool(
                    "wait_for_call_event",
                    {"call_id": call_id, "events": ["answered"], "timeout_seconds": 5},
                )
            )
            self.assertEqual(ev_answered["event"]["type"], "answered")

            # Wait briefly for fake_bridge to fire on_session_ready and flush queue
            await asyncio.sleep(0.05)
            self.assertEqual(
                injected_log,
                [(call_id, "Also mention p99 latency dropped 15%.", True)],
            )

            # 4. Transcript streaming + incremental extraction with since_index
            await bridge_hooks["on_transcript"]("bot", "Canary looks green. Ready to promote?")
            await bridge_hooks["on_transcript"]("user", "Which commit is in this release?")

            snap1 = _parse_tool_json(await server.call_tool("get_call", {"call_id": call_id}))
            self.assertEqual(len(snap1["call"]["transcript"]), 2)
            cursor = snap1["call"]["next_transcript_index"]
            self.assertEqual(cursor, 2)

            # 5. Voice model calls ask_coding_agent -> coding agent receives needs_info -> injects answer
            tool_resp = await bridge_hooks["on_tool_call"](
                SimpleNamespace(
                    id="fc_1",
                    name="ask_coding_agent",
                    args={"question": "Which git commit SHA is staged for v2.4.1?"},
                ),
                bridge_hooks["handle"],
            )
            self.assertEqual(tool_resp["status"], "requested")

            needs_ev = _parse_tool_json(
                await server.call_tool(
                    "wait_for_call_event",
                    {"call_id": call_id, "events": ["needs_info"], "timeout_seconds": 5},
                )
            )
            self.assertEqual(needs_ev["event"]["type"], "needs_info")
            qid = needs_ev["event"]["question_id"]
            self.assertEqual(len(needs_ev["call"]["pending_questions"]), 1)

            live_inj = _parse_tool_json(
                await server.call_tool(
                    "inject_context",
                    {
                        "call_id": call_id,
                        "question_id": qid,
                        "text": "Commit 8dbaddb: fixes CallKit pre-warming.",
                        "speak_now": True,
                    },
                )
            )
            self.assertEqual(live_inj["delivered"], "live")
            self.assertEqual(
                injected_log[-1],
                (call_id, "Commit 8dbaddb: fixes CallKit pre-warming.", True),
            )

            # 6. Send approval card + simulate tap -> card_action event + voice injection
            card_res = _parse_tool_json(
                await server.call_tool(
                    "send_card",
                    {
                        "call_id": call_id,
                        "title": "Promote v2.4.1?",
                        "body": "Commit 8dbaddb",
                        "actions": ["Approve", {"id": "hold", "label": "Hold", "style": "secondary"}],
                    },
                )
            )
            self.assertTrue(card_res["ok"])
            self.assertEqual(len(bot.sent_cards), 1)

            await bot.emit_card_action(call_id, "approve")
            card_ev = _parse_tool_json(
                await server.call_tool(
                    "wait_for_call_event",
                    {"call_id": call_id, "events": ["card_action"], "timeout_seconds": 5},
                )
            )
            self.assertEqual(card_ev["event"]["action_id"], "approve")
            self.assertIn("approve", injected_log[-1][1])

            # 7. Voice model saves notes & new transcript turn
            await bridge_hooks["on_tool_call"](
                SimpleNamespace(
                    id="fc_2",
                    name="save_notes",
                    args={
                        "summary": "User approved promoting v2.4.1.",
                        "user_instructions": ["Run scripts/deploy_gcloud.sh"],
                    },
                ),
                bridge_hooks["handle"],
            )
            await bridge_hooks["on_transcript"]("user", "Go ahead and ship it.")

            # Incremental get_call returns only the new turn from cursor=2
            snap2 = _parse_tool_json(
                await server.call_tool("get_call", {"call_id": call_id, "since_index": cursor})
            )
            self.assertEqual(len(snap2["call"]["transcript"]), 1)
            self.assertEqual(snap2["call"]["transcript"][0]["text"], "Go ahead and ship it.")
            self.assertEqual(snap2["call"]["pending_questions"], [])
            self.assertEqual(
                snap2["call"]["notes"][0]["user_instructions"],
                ["Run scripts/deploy_gcloud.sh"],
            )

            # 8. End call cleanly
            bridge_release.set()
            end_res = _parse_tool_json(
                await server.call_tool("end_call", {"call_id": call_id, "reason": "approved"})
            )
            self.assertEqual(end_res["status"], "ended")
            self.assertIn((call_id, "approved"), bot.ended_calls)
        finally:
            bridge_release.set()
            await server.close()

    async def test_unsolicited_inbound_declined_and_idle_socket_disconnects(self) -> None:
        bot = FakeBot()
        bridge_called = False

        async def fake_bridge(*_args: Any) -> None:
            nonlocal bridge_called
            bridge_called = True

        server = OctophoneMCPServer(
            provider="openai",
            quiet=True,
            idle_disconnect_seconds=0.05,
            bot_factory=lambda: bot,  # type: ignore[arg-type]
            bridge_runner=fake_bridge,
        )

        try:
            # 1. Unsolicited inbound call is declined and never launches a voice bridge
            await server.ensure_connected()
            await bot.emit_call_started("call_inbound_99")
            self.assertFalse(bridge_called)
            self.assertIn(("call_inbound_99", "outbound_only"), bot.ended_calls)

            listed = _parse_tool_json(await server.call_tool("list_calls", {}))
            self.assertEqual(listed["calls"], [])

            # 2. Standalone send_message connects, sends, and auto-disconnects when idle
            msg_res = _parse_tool_json(
                await server.call_tool("send_message", {"text": "PR #42 merged."})
            )
            self.assertTrue(msg_res["ok"])
            self.assertEqual(bot.sent_messages[0]["text"], "PR #42 merged.")

            await asyncio.sleep(0.12)
            self.assertFalse(bot.connected)
            self.assertTrue(bot.closed)
        finally:
            await server.close()

    async def test_streamable_http_multiplexes_and_isolates_multiple_bot_tokens(self) -> None:
        bots_by_token: dict[str, FakeBot] = {}
        injected_by_token: dict[str, list[str]] = {}
        bridge_release = asyncio.Event()

        def make_server(token: str, bot_name: str | None) -> OctophoneMCPServer:
            bot = FakeBot()
            bots_by_token[token] = bot
            injected_by_token[token] = []

            async def fake_bridge(
                _srv: Any, _rec: Any, _peer: Any, _tc: Any, on_ready: Any, _tx: Any
            ) -> None:
                await on_ready(FakeLiveHandle())
                await bridge_release.wait()

            async def fake_injector(_rec: Any, text: str, _speak: bool) -> None:
                injected_by_token[token].append(text)

            return OctophoneMCPServer(
                token=token,
                provider="openai",
                bot_name=bot_name or "Bot",
                quiet=True,
                bot_factory=lambda b=bot: b,  # type: ignore[arg-type]
                bridge_runner=fake_bridge,
                context_injector=fake_injector,
            )

        router = MCPTokenRouter(
            default_token="op_bot_default",
            named_bots={"claude": "op_bot_claude"},
            provider="openai",
            quiet=True,
            server_factory=make_server,
        )
        http_srv = OctophoneMCPHTTPServer(router, host="127.0.0.1", port=0)

        async def http_req(
            method: str,
            path: str,
            *,
            body: Any = None,
            headers: dict[str, str] | None = None,
        ) -> tuple[int, dict[str, str], bytes]:
            reader, writer = await asyncio.open_connection("127.0.0.1", http_srv.bound_port)
            try:
                raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
                req_headers = {"Host": "127.0.0.1", "Content-Length": str(len(raw_body))}
                if body is not None:
                    req_headers["Content-Type"] = "application/json"
                req_headers.update(headers or {})
                lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in req_headers.items()]
                writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + raw_body)
                await writer.drain()

                status_line = (await reader.readline()).decode("iso-8859-1").strip()
                status_code = int(status_line.split(" ")[1])
                resp_headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if not line or line in (b"\r\n", b"\n"):
                        break
                    k, v = line.decode("iso-8859-1").strip().split(":", 1)
                    resp_headers[k.strip().lower()] = v.strip()
                resp_body = await reader.read()
                return status_code, resp_headers, resp_body
            finally:
                writer.close()
                await writer.wait_closed()

        await http_srv.start()
        try:
            # 1. Initialize + notification + GET 405 + DELETE 204
            st, hdrs, raw = await http_req(
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26"},
                },
                headers={"Authorization": "Bearer op_bot_alpha"},
            )
            self.assertEqual(st, 200)
            sid_alpha = hdrs.get("mcp-session-id")
            self.assertTrue(sid_alpha)
            init_data = json.loads(raw)
            self.assertEqual(init_data["result"]["protocolVersion"], "2025-03-26")

            st_notif, _, _ = await http_req(
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers={"Mcp-Session-Id": sid_alpha or ""},
            )
            self.assertEqual(st_notif, 202)

            st_get, hdrs_get, _ = await http_req("GET", "/mcp")
            self.assertEqual(st_get, 405)
            self.assertIn("POST", hdrs_get.get("allow", ""))

            # 2. Client 1 on op_bot_alpha starts a call; Client 2 on SAME token injects context
            st_start, _, raw_start = await http_req(
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "start_call", "arguments": {"topic": "Shared Alpha Call"}},
                },
                headers={"Authorization": "Bearer op_bot_alpha"},
            )
            self.assertEqual(st_start, 200)
            started = _parse_tool_json(json.loads(raw_start)["result"])
            call_id = started["call_id"]

            await bots_by_token["op_bot_alpha"].emit_call_started(call_id)
            await asyncio.sleep(0.05)

            st_inj, _, raw_inj = await http_req(
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "inject_context",
                        "arguments": {"call_id": call_id, "text": "From second window"},
                    },
                },
                headers={"Authorization": "Bearer op_bot_alpha"},
            )
            self.assertEqual(st_inj, 200)
            self.assertEqual(_parse_tool_json(json.loads(raw_inj)["result"])["delivered"], "live")
            self.assertEqual(injected_by_token["op_bot_alpha"], ["From second window"])

            # 3. Client 3 routed to named bot `/mcp/claude` (op_bot_claude) is completely isolated
            st_claude, _, raw_claude = await http_req(
                "POST",
                "/mcp/claude",
                body={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "list_calls", "arguments": {}},
                },
            )
            self.assertEqual(st_claude, 200)
            claude_calls = _parse_tool_json(json.loads(raw_claude)["result"])
            self.assertEqual(claude_calls["calls"], [])
            self.assertIn("op_bot_claude", bots_by_token)
            self.assertIsNot(bots_by_token["op_bot_alpha"], bots_by_token["op_bot_claude"])

            # 4. Health endpoint masks tokens and reports both bot servers
            st_health, _, raw_health = await http_req("GET", "/health")
            self.assertEqual(st_health, 200)
            health = json.loads(raw_health)
            self.assertTrue(health["ok"])
            self.assertEqual(health["named_bots"], ["claude"])
            self.assertEqual(len(health["bots"]), 2)

            # 5. DELETE closes MCP session cleanly
            st_del, _, _ = await http_req(
                "DELETE", "/mcp", headers={"Mcp-Session-Id": sid_alpha or ""}
            )
            self.assertEqual(st_del, 204)
        finally:
            bridge_release.set()
            await http_srv.stop()

    async def test_stdio_proxy_shares_state_across_two_windows(self) -> None:
        bots_by_token: dict[str, FakeBot] = {}
        bridge_release = asyncio.Event()

        def make_server(token: str, bot_name: str | None) -> OctophoneMCPServer:
            bot = FakeBot()
            bots_by_token[token] = bot

            async def fake_bridge(
                _srv: Any, _rec: Any, _peer: Any, _tc: Any, on_ready: Any, _tx: Any
            ) -> None:
                await on_ready(FakeLiveHandle())
                await bridge_release.wait()

            return OctophoneMCPServer(
                token=token,
                provider="openai",
                bot_name=bot_name or "Bot",
                quiet=True,
                bot_factory=lambda b=bot: b,  # type: ignore[arg-type]
                bridge_runner=fake_bridge,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            state_dir = Path(tmpdir)
            state_file = state_dir / "mcp-daemon.json"
            router = MCPTokenRouter(
                default_token="op_bot_shared",
                provider="openai",
                quiet=True,
                server_factory=make_server,
            )
            http_srv = OctophoneMCPHTTPServer(
                router, host="127.0.0.1", port=0, state_file=state_file
            )
            await http_srv.start()
            try:
                self.assertTrue(state_file.is_file())

                # Window 1 (stdio proxy as "Claude") initializes and starts a call
                proxy1 = StdioHTTPProxy(
                    token="op_bot_shared",
                    provider="openai",
                    bot_name="Claude",
                    quiet=True,
                    state_dir=state_dir,
                )
                in1 = "\n".join(
                    [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/call",
                                "params": {
                                    "name": "start_call",
                                    "arguments": {"topic": "Cross-window call"},
                                },
                            }
                        ),
                    ]
                ) + "\n"
                out1 = io.StringIO()
                await proxy1.serve_stdio(stdin=io.StringIO(in1), stdout=out1)
                res1 = {r["id"]: r for r in (json.loads(l) for l in out1.getvalue().splitlines() if l)}
                started1 = _parse_tool_json(res1[2]["result"])
                call_id = started1["call_id"]
                self.assertEqual(started1["bot_name"], "Claude")

                # Window 2 (separate stdio proxy as "Antigravity", SAME token) sees Window 1's call
                # AND starts its own call introduced as "Antigravity"
                proxy2 = StdioHTTPProxy(
                    token="op_bot_shared",
                    provider="openai",
                    bot_name="Antigravity",
                    quiet=True,
                    state_dir=state_dir,
                )
                in2 = "\n".join(
                    [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/call",
                                "params": {"name": "list_calls", "arguments": {}},
                            }
                        ),
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 3,
                                "method": "tools/call",
                                "params": {
                                    "name": "start_call",
                                    "arguments": {"topic": "Second host call"},
                                },
                            }
                        ),
                    ]
                ) + "\n"
                out2 = io.StringIO()
                await proxy2.serve_stdio(stdin=io.StringIO(in2), stdout=out2)
                res2 = {r["id"]: r for r in (json.loads(l) for l in out2.getvalue().splitlines() if l)}
                listed = _parse_tool_json(res2[2]["result"])
                self.assertEqual([c["call_id"] for c in listed["calls"]], [call_id])
                started2 = _parse_tool_json(res2[3]["result"])
                self.assertEqual(started2["bot_name"], "Antigravity")
            finally:
                bridge_release.set()
                await http_srv.stop()
            # State file cleaned up on daemon stop
            self.assertFalse(state_file.exists())

    async def test_auto_spawn_ephemeral_daemon_and_stdio_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_dir = Path(tmpdir)
            daemon_pid: int | None = None
            try:
                host, port = await ensure_http_daemon(state_dir=state_dir, required_provider="openai")
                self.assertEqual(host, "127.0.0.1")
                self.assertGreater(port, 0)

                health = await probe_http_daemon(host, port)
                self.assertIsNotNone(health)
                assert health is not None
                daemon_pid = int(health["pid"])

                # Second call reuses the exact same daemon PID/port
                host2, port2 = await ensure_http_daemon(state_dir=state_dir, required_provider="openai")
                self.assertEqual((host2, port2), (host, port))

                # Stdio proxy talks to the auto-spawned daemon cleanly
                proxy = StdioHTTPProxy(
                    token="op_bot_autospawn",
                    provider="openai",
                    quiet=True,
                    state_dir=state_dir,
                )
                stdin_data = "\n".join(
                    [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                    ]
                ) + "\n"
                out = io.StringIO()
                code = await proxy.serve_stdio(stdin=io.StringIO(stdin_data), stdout=out)
                self.assertEqual(code, 0)
                responses = {
                    r["id"]: r for r in (json.loads(l) for l in out.getvalue().splitlines() if l)
                }
                self.assertEqual(
                    [t["name"] for t in responses[2]["result"]["tools"]],
                    [t["name"] for t in TOOLS],
                )
            finally:
                if daemon_pid:
                    try:
                        os.kill(daemon_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
