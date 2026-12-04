"""
Zero-install CLI for Octophone (`uvx octophone ...`).

Subcommands:
  * `octophone echo`   — Loop back HD WebRTC audio (zero LLM keys needed).
  * `octophone bridge` — 1-line live voice call using your own OpenAI or Gemini key.
  * `octophone call`   — Pipe raw PCM over stdin/stdout or push mid-call approval cards.
  * `octophone mcp`    — Stdio MCP server for Claude Code / Antigravity / Cursor with
                         live WebRTC calls, mid-call context injection, and transcript extraction.

All status logs go to stderr so stdout stays strictly clean for PCM audio or card results.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import select
import signal
import sys
from collections import deque
from typing import Any, Awaitable, Callable

from octophone import CardAction, DEFAULT_URL, Octophone

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NO_ANSWER = 2

DEFAULT_RING_TIMEOUT = 45.0
DEFAULT_PCM_RATE = 16_000


def _log(msg: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(f"[octophone] {msg}", file=sys.stderr, flush=True)


def _error(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr, flush=True)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _slugify_action(label: str, index: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return slug or f"action_{index + 1}"


def parse_card_actions(raw: str | None) -> list[dict[str, str]]:
    """Parse a comma-separated list of labels (or `id:Label` pairs) into card action dicts."""
    if not raw:
        return []
    actions: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, part in enumerate(raw.split(",")):
        item = part.strip()
        if not item:
            continue
        if ":" in item:
            action_id, label = item.split(":", 1)
            action_id = action_id.strip() or _slugify_action(label, idx)
            label = label.strip() or action_id
        else:
            label = item
            action_id = _slugify_action(label, idx)
        base_id = action_id
        suffix = 2
        while action_id in seen:
            action_id = f"{base_id}_{suffix}"
            suffix += 1
        seen.add(action_id)
        actions.append({"id": action_id, "label": label})
    return actions


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--token",
        default=None,
        help="Bot contact token (defaults to OCTOPHONE_TOKEN).",
    )
    common.add_argument(
        "--url",
        default=None,
        help=f"Gateway WebSocket URL (defaults to OCTOPHONE_URL or {DEFAULT_URL}).",
    )
    common.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress status logs on stderr.",
    )

    ring_opts = argparse.ArgumentParser(add_help=False)
    ring_opts.add_argument(
        "--ring",
        action="store_true",
        help="Ring your iPhone immediately.",
    )
    ring_opts.add_argument(
        "--ring-timeout",
        type=float,
        default=DEFAULT_RING_TIMEOUT,
        metavar="SECONDS",
        help=f"Seconds to wait for answer when using --ring (default: {int(DEFAULT_RING_TIMEOUT)}).",
    )
    ring_opts.add_argument(
        "--once",
        action="store_true",
        help="Exit after a single call in passive mode.",
    )

    parser = argparse.ArgumentParser(
        prog="octophone",
        description="CLI for Octophone — pure WebRTC audio-in / audio-out calls to your iPhone.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. echo
    p_echo = sub.add_parser(
        "echo",
        parents=[common, ring_opts],
        help="Loop back HD WebRTC audio (zero API keys needed).",
        description="Ring your iPhone (or wait for an incoming call) and echo back HD WebRTC audio.",
    )
    p_echo.add_argument(
        "--delay-ms",
        type=int,
        default=0,
        metavar="MS",
        help="Optional loopback delay in milliseconds (default: 0).",
    )

    # 2. bridge
    p_bridge = sub.add_parser(
        "bridge",
        parents=[common, ring_opts],
        help="Connect your iPhone straight to OpenAI Live or Gemini Live using your own API key.",
        description=(
            "Bridge a live WebRTC call directly to OpenAI Live (OPENAI_API_KEY) "
            "or Gemini Live (GOOGLE_API_KEY / GEMINI_API_KEY)."
        ),
    )
    provider_group = p_bridge.add_mutually_exclusive_group()
    provider_group.add_argument(
        "--openai",
        action="store_true",
        help="Bridge to OpenAI Live (requires OPENAI_API_KEY).",
    )
    provider_group.add_argument(
        "--gemini",
        action="store_true",
        help='Bridge to Gemini Live (requires GOOGLE_API_KEY/GEMINI_API_KEY and octophone[gemini]).',
    )
    p_bridge.add_argument("--model", default=None, help="Override the model name.")
    p_bridge.add_argument("--voice", default=None, help="Override the voice name.")
    p_bridge.add_argument("--system", default=None, help="Custom system instructions.")
    p_bridge.add_argument("--greeting", default=None, help="Custom opening greeting prompt.")
    p_bridge.add_argument(
        "--no-greeting",
        action="store_true",
        help="Wait for the user to speak first instead of sending an opening greeting.",
    )
    p_bridge.add_argument(
        "--video",
        action="store_true",
        help="Forward iPhone camera frames (~1 fps) when using --gemini.",
    )

    # 3. call
    p_call = sub.add_parser(
        "call",
        parents=[common, ring_opts],
        help="Pipe raw PCM audio over stdin/stdout or push a mid-call approval card.",
        description=(
            "Stream raw signed 16-bit little-endian PCM (s16le) to/from a native iPhone call, "
            "or push an interactive approval card and print the tapped action to stdout."
        ),
    )
    p_call.add_argument(
        "--stdin",
        action="store_true",
        help="Read raw PCM (s16le) from stdin and play it to the iPhone speaker.",
    )
    p_call.add_argument(
        "--stdout",
        action="store_true",
        help="Stream iPhone microphone audio as raw PCM (s16le) to stdout.",
    )
    p_call.add_argument(
        "--rate",
        type=int,
        default=DEFAULT_PCM_RATE,
        help=f"PCM sample rate in Hz for --stdin/--stdout (default: {DEFAULT_PCM_RATE}).",
    )
    p_call.add_argument(
        "--channels",
        type=int,
        choices=[1, 2],
        default=1,
        help="PCM channel count for --stdin/--stdout (default: 1).",
    )
    p_call.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the call open after stdin EOF or card tap until the user hangs up.",
    )
    p_call.add_argument(
        "--card",
        default=None,
        metavar="TITLE",
        help="Push an interactive approval card onto the call screen and wait for a tap.",
    )
    p_call.add_argument(
        "--card-body",
        default="",
        metavar="TEXT",
        help="Optional body text for --card.",
    )
    p_call.add_argument(
        "--actions",
        default=None,
        metavar="A,B",
        help='Comma-separated button labels for --card (e.g. "Approve,Rollback" or "ok:Approve").',
    )
    p_call.add_argument(
        "--json",
        action="store_true",
        help="Print card tap result as JSON instead of plain action_id.",
    )

    # 4. mcp
    p_mcp = sub.add_parser(
        "mcp",
        parents=[common],
        help="Run a stdio MCP server for live WebRTC calls, context injection, and transcript extraction.",
        description=(
            "Start an Octophone stdio MCP server (JSON-RPC 2.0) for Claude Code, Antigravity, "
            "Cursor, or Codex. Handles 48 kHz Direct WebRTC audio via OpenAI Live or Gemini Live "
            "and exposes tools to start calls, inject context mid-call, and extract transcripts/notes."
        ),
    )
    mcp_provider_group = p_mcp.add_mutually_exclusive_group()
    mcp_provider_group.add_argument(
        "--openai",
        action="store_true",
        help="Use OpenAI Live (requires OPENAI_API_KEY).",
    )
    mcp_provider_group.add_argument(
        "--gemini",
        action="store_true",
        help='Use Gemini Live (requires GOOGLE_API_KEY/GEMINI_API_KEY and octophone[gemini]).',
    )
    p_mcp.add_argument("--model", default=None, help="Override the realtime voice model name.")
    p_mcp.add_argument("--voice", default=None, help="Override the voice name.")
    p_mcp.add_argument("--bot-name", default=None, help="Spoken assistant identity on calls.")
    p_mcp.add_argument(
        "--video",
        action="store_true",
        help="Forward iPhone camera frames (~1 fps) when using --gemini.",
    )
    p_mcp.add_argument(
        "--http",
        action="store_true",
        help="Run as a shared Streamable HTTP MCP server (POST /mcp) supporting multiple clients and bot tokens.",
    )
    p_mcp.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for --http mode (default: 127.0.0.1).",
    )
    p_mcp.add_argument(
        "--port",
        type=int,
        default=41415,
        help="Bind port for --http mode (default: 41415).",
    )
    p_mcp.add_argument(
        "--bot",
        action="append",
        default=[],
        metavar="NAME=TOKEN",
        help="Pre-register a named bot token for --http mode (repeatable, e.g. --bot claude=op_bot_...).",
    )
    p_mcp.add_argument(
        "--standalone",
        action="store_true",
        help="Run directly in-process over stdio without auto-spawning or sharing a background daemon.",
    )
    p_mcp.add_argument(
        "--state-dir",
        default=None,
        help="Directory for shared daemon discovery files (default: ~/.octophone or OCTOPHONE_STATE_DIR).",
    )
    p_mcp.add_argument(
        "--state-file",
        default=None,
        help="Write bound host/port JSON to this path when running in --http mode.",
    )

    return parser


def _resolve_bridge_provider(args: argparse.Namespace) -> str:
    if args.openai:
        return "openai"
    if args.gemini:
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    raise ValueError(
        "Specify --openai or --gemini (or set OPENAI_API_KEY / GOOGLE_API_KEY / GEMINI_API_KEY)."
    )


async def _run_echo_session(
    bot: Octophone,
    peer: Any,
    call_id: str,
    *,
    delay_ms: int,
    quiet: bool,
) -> None:
    import av
    import numpy as np
    from octophone.webrtc import WEBRTC_AUDIO_SAMPLE_RATE

    await bot.set_state(call_id, "listening", "Echo · WebRTC")
    stop = asyncio.Event()
    tasks: list[asyncio.Task[Any]] = []
    seen_tracks: set[int] = set()

    async def _pump_echo(track: Any) -> None:
        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=WEBRTC_AUDIO_SAMPLE_RATE,
        )
        delay_s = max(0.0, delay_ms / 1000.0)
        pending: deque[tuple[float, bytes]] = deque()
        loop = asyncio.get_running_loop()

        try:
            while not stop.is_set():
                frame = await track.recv()
                now = loop.time()
                for resampled in resampler.resample(frame):
                    pcm = resampled.to_ndarray().astype(np.int16, copy=False).tobytes()
                    if not pcm or peer.audio_track is None:
                        continue
                    if delay_s <= 0.0:
                        peer.audio_track.write_pcm(
                            pcm,
                            sample_rate=WEBRTC_AUDIO_SAMPLE_RATE,
                            num_channels=1,
                        )
                    else:
                        pending.append((now + delay_s, pcm))
                        while pending and pending[0][0] <= now:
                            _, due = pending.popleft()
                            peer.audio_track.write_pcm(
                                due,
                                sample_rate=WEBRTC_AUDIO_SAMPLE_RATE,
                                num_channels=1,
                            )
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    def _attach(track: Any) -> None:
        if id(track) in seen_tracks or track.kind != "audio":
            return
        seen_tracks.add(id(track))
        tasks.append(asyncio.create_task(_pump_echo(track)))

    unsub_track = peer.on("track", _attach)
    unsub_closed = peer.on("closed", lambda *_args: stop.set())

    try:
        for existing in list(peer.tracks):
            _attach(existing)
        await stop.wait()
    finally:
        stop.set()
        unsub_track()
        unsub_closed()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await peer.leave()


async def _run_bridge_session(
    bot: Octophone,
    peer: Any,
    call_id: str,
    *,
    provider: str,
    args: argparse.Namespace,
) -> None:
    if args.no_greeting:
        greeting = None
    elif args.greeting is not None:
        greeting = args.greeting
    else:
        greeting = "Greet the user briefly in one short sentence and ask how you can help."

    if provider == "openai":
        from octophone.openai import (
            DEFAULT_MODEL,
            DEFAULT_SYSTEM_PROMPT,
            DEFAULT_VOICE,
            bridge_openai_live,
        )

        await bridge_openai_live(
            peer,
            model=args.model or os.environ.get("OCTOPHONE_OPENAI_LIVE_MODEL", DEFAULT_MODEL),
            voice=args.voice or os.environ.get("OCTOPHONE_OPENAI_VOICE", DEFAULT_VOICE),
            instructions=args.system or DEFAULT_SYSTEM_PROMPT,
            greeting=greeting,
        )
    else:
        from octophone.gemini import (
            DEFAULT_MODEL,
            DEFAULT_SYSTEM_PROMPT,
            bridge_gemini_live,
        )

        await bridge_gemini_live(
            peer,
            model=args.model or os.environ.get("OCTOPHONE_GEMINI_LIVE_MODEL", DEFAULT_MODEL),
            voice=args.voice or os.environ.get("OCTOPHONE_GEMINI_VOICE", "Charon"),
            system_instruction=args.system or DEFAULT_SYSTEM_PROMPT,
            greeting=greeting,
            video_in=bool(args.video),
        )


async def _run_call_session(
    bot: Octophone,
    peer: Any,
    call_id: str,
    *,
    args: argparse.Namespace,
    card_event: asyncio.Event,
    card_result: list[CardAction],
) -> None:
    import av
    import numpy as np

    use_stdin = bool(args.stdin)
    use_stdout = bool(args.stdout)
    use_card = bool(args.card)
    if not use_stdin and not use_stdout and not use_card and not sys.stdin.isatty():
        use_stdin = True

    rate = args.rate
    channels = args.channels
    layout = "mono" if channels == 1 else "stereo"
    stop = asyncio.Event()
    tasks: list[asyncio.Task[Any]] = []
    seen_tracks: set[int] = set()

    await bot.set_state(call_id, "listening", "Connected · WebRTC")

    if use_card:
        actions = parse_card_actions(args.actions) or [
            {"id": "approve", "label": "Approve"},
            {"id": "reject", "label": "Reject"},
        ]
        await bot.send_card(
            title=args.card,
            body=args.card_body,
            actions=actions,
            call_id=call_id,
        )

    async def _pump_stdout(track: Any) -> None:
        resampler = av.AudioResampler(format="s16", layout=layout, rate=rate)
        out = sys.stdout.buffer
        try:
            while not stop.is_set():
                frame = await track.recv()
                for resampled in resampler.resample(frame):
                    pcm = resampled.to_ndarray().astype(np.int16, copy=False).tobytes()
                    if not pcm:
                        continue
                    try:
                        await asyncio.to_thread(out.write, pcm)
                        await asyncio.to_thread(out.flush)
                    except BrokenPipeError:
                        stop.set()
                        return
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _pump_stdin() -> None:
        chunk_bytes = max(320, int(rate * 0.020) * channels * 2)
        stdin_buf = sys.stdin.buffer
        try:
            fd = stdin_buf.fileno()
        except Exception:
            fd = None

        def _read_chunk() -> bytes | None:
            if fd is not None:
                try:
                    ready, _, _ = select.select([fd], [], [], 0.05)
                    if not ready:
                        return None
                    return os.read(fd, chunk_bytes)
                except (ValueError, OSError):
                    return stdin_buf.read(chunk_bytes)
            return stdin_buf.read(chunk_bytes)

        try:
            while not stop.is_set():
                data = await asyncio.to_thread(_read_chunk)
                if data is None:
                    continue
                if not data:
                    break
                if peer.audio_track is None:
                    break
                ok = await peer.audio_track.write_pcm_async(
                    data, sample_rate=rate, num_channels=channels
                )
                if not ok:
                    return
            # Let buffered audio finish playing out on the iPhone before hanging up.
            while not stop.is_set() and peer.audio_track is not None:
                if peer.audio_track.buffered_ms <= 0:
                    await asyncio.sleep(0.2)
                    break
                await asyncio.sleep(0.03)
            if not args.keep_open and not use_stdout and not use_card and not stop.is_set():
                try:
                    await bot.end_call(call_id)
                except Exception:
                    pass
                stop.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _wait_card() -> None:
        await card_event.wait()
        if not card_result:
            return
        action = card_result[0]
        if args.json:
            print(
                json.dumps(
                    {
                        "action_id": action.action_id,
                        "call_id": action.call_id,
                        "message_id": action.message_id,
                        "thread_id": action.thread_id,
                    }
                ),
                flush=True,
            )
        else:
            print(action.action_id, flush=True)
        if not args.keep_open and not stop.is_set():
            try:
                await bot.end_call(call_id)
            except Exception:
                pass
            stop.set()

    def _attach(track: Any) -> None:
        if not use_stdout or id(track) in seen_tracks or track.kind != "audio":
            return
        seen_tracks.add(id(track))
        tasks.append(asyncio.create_task(_pump_stdout(track)))

    unsub_track = peer.on("track", _attach)
    unsub_closed = peer.on("closed", lambda *_args: stop.set())

    try:
        if use_stdout:
            for existing in list(peer.tracks):
                _attach(existing)
        if use_stdin:
            tasks.append(asyncio.create_task(_pump_stdin()))
        if use_card:
            tasks.append(asyncio.create_task(_wait_card()))
        await stop.wait()
    finally:
        stop.set()
        unsub_track()
        unsub_closed()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await peer.leave()


async def _run_command(args: argparse.Namespace) -> int:
    if args.command == "mcp":
        from pathlib import Path

        from octophone.mcp import (
            MCPTokenRouter,
            OctophoneMCPHTTPServer,
            OctophoneMCPServer,
            StdioHTTPProxy,
            parse_bot_specs,
        )

        mcp_provider = "openai" if args.openai else ("gemini" if args.gemini else None)
        if args.http:
            try:
                named_bots = parse_bot_specs(args.bot)
            except ValueError as exc:
                _error(str(exc))
                return EXIT_ERROR
            router = MCPTokenRouter(
                default_token=args.token,
                named_bots=named_bots,
                url=args.url,
                provider=mcp_provider,
                model=args.model,
                voice=args.voice,
                bot_name=args.bot_name,
                video=bool(args.video),
                quiet=bool(args.quiet),
            )
            state_file = Path(args.state_file).expanduser() if args.state_file else None
            http_server = OctophoneMCPHTTPServer(
                router,
                host=args.host,
                port=args.port,
                state_file=state_file,
            )
            return await http_server.serve_forever()

        if args.standalone:
            server = OctophoneMCPServer(
                token=args.token,
                url=args.url,
                provider=mcp_provider,
                model=args.model,
                voice=args.voice,
                bot_name=args.bot_name,
                video=bool(args.video),
                quiet=bool(args.quiet),
            )
            return await server.serve_stdio()

        state_dir = Path(args.state_dir).expanduser() if args.state_dir else None
        proxy = StdioHTTPProxy(
            token=args.token,
            url=args.url,
            provider=mcp_provider,
            model=args.model,
            voice=args.voice,
            bot_name=args.bot_name,
            video=bool(args.video),
            quiet=bool(args.quiet),
            state_dir=state_dir,
        )
        return await proxy.serve_stdio()

    provider: str | None = None
    if args.command == "bridge":
        try:
            provider = _resolve_bridge_provider(args)
        except ValueError as exc:
            _error(str(exc))
            return EXIT_ERROR
        if provider == "gemini":
            try:
                import google.genai  # noqa: F401
            except ImportError:
                _error(
                    'Gemini bridge requires google-genai. Run: uvx --from "octophone[gemini]" octophone bridge --gemini'
                )
                return EXIT_ERROR
            if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
                _error("Set GOOGLE_API_KEY or GEMINI_API_KEY in your environment.")
                return EXIT_ERROR
        elif provider == "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                _error("Set OPENAI_API_KEY in your environment.")
                return EXIT_ERROR

    try:
        bot = Octophone(token=args.token, url=args.url, mode="realtime")
    except ValueError as exc:
        _error(str(exc))
        return EXIT_ERROR

    if bot.token.startswith(("op_line_", "op_pair_")):
        _error(
            "OCTOPHONE_TOKEN looks like a phone pairing key (op_pair_... / op_line_...). "
            "Use a bot contact token (op_bot_...) instead."
        )
        return EXIT_ERROR

    loop = asyncio.get_running_loop()
    shutdown_event = asyncio.Event()
    active_call_ids: set[str] = set()
    active_tasks: set[asyncio.Task[Any]] = set()

    def _request_shutdown() -> None:
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown)
        except NotImplementedError:
            pass

    ringing_mode = bool(args.ring)
    single_call = ringing_mode or bool(args.once) or (
        args.command == "call" and (bool(args.stdin) or bool(args.stdout) or bool(args.card) or not sys.stdin.isatty())
    )

    outbound_call_id: str | None = None
    answered_event = asyncio.Event()
    answered_ev: list[dict[str, Any]] = []
    ended_before_answer_reason: list[str] = []
    ended_before_answer_event = asyncio.Event()
    single_call_done = asyncio.Event()

    card_events: dict[str, tuple[asyncio.Event, list[CardAction]]] = {}

    @bot.on_card_action
    def _on_card(action: CardAction) -> None:
        entry = card_events.get(action.call_id or "")
        if entry is not None:
            ev, box = entry
            if not box:
                box.append(action)
                ev.set()

    async def _handle_call(ev: dict[str, Any], *, pre_peer: Any = None) -> None:
        call_id = ev["call_id"]
        active_call_ids.add(call_id)
        started_at = loop.time()
        card_ev = asyncio.Event()
        card_box: list[CardAction] = []
        card_events[call_id] = (card_ev, card_box)

        try:
            if pre_peer is not None and not getattr(pre_peer, "_closed", True):
                peer = pre_peer
                _log(f"answered ({call_id}) — WebRTC already connected (48 kHz Opus)", quiet=args.quiet)
            else:
                _log(f"answered ({call_id}) — joining WebRTC...", quiet=args.quiet)
                peer = await bot.join_webrtc(call_id)
                _log("WebRTC connected (48 kHz Opus)", quiet=args.quiet)

            if args.command == "echo":
                await _run_echo_session(
                    bot, peer, call_id, delay_ms=args.delay_ms, quiet=args.quiet
                )
            elif args.command == "bridge":
                assert provider is not None
                await _run_bridge_session(bot, peer, call_id, provider=provider, args=args)
            elif args.command == "call":
                await _run_call_session(
                    bot,
                    peer,
                    call_id,
                    args=args,
                    card_event=card_ev,
                    card_result=card_box,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _error(f"call {call_id} failed: {exc}")
        finally:
            active_call_ids.discard(call_id)
            card_events.pop(call_id, None)
            _log(f"ended ({_format_duration(loop.time() - started_at)})", quiet=args.quiet)
            if single_call:
                single_call_done.set()

    @bot.on_call_started
    def _on_call_started(ev: dict[str, Any]) -> None:
        cid = ev.get("call_id")
        if ringing_mode:
            if outbound_call_id is not None and cid != outbound_call_id:
                return
            if not answered_ev:
                answered_ev.append(ev)
                answered_event.set()
            return
        task = asyncio.create_task(_handle_call(ev))
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)

    @bot.on_call_ended
    def _on_call_ended(ev: dict[str, Any]) -> None:
        if ringing_mode and not answered_event.is_set():
            cid = ev.get("call_id")
            if outbound_call_id is None or cid == outbound_call_id:
                ended_before_answer_reason.append(str(ev.get("reason") or "ended"))
                ended_before_answer_event.set()

    try:
        try:
            bot_info = await bot.connect(timeout=15.0)
        except TimeoutError:
            _error(f"Timed out connecting to {bot.url}")
            return EXIT_ERROR
        except Exception as exc:
            _error(f"Failed to connect to {bot.url}: {exc}")
            return EXIT_ERROR

        handle = bot_info.get("handle") or bot_info.get("name") or "bot"

        if ringing_mode:
            try:
                ring_resp = await bot.ring()
            except Exception as exc:
                _error(f"ring failed: {exc}")
                return EXIT_ERROR

            outbound_call_id = ring_resp.get("call_id")
            _log(f"ringing iPhone as @{handle}...", quiet=args.quiet)

            # Pre-warm WebRTC in the SFU while the phone is still ringing so
            # audio is ready the instant the user taps Answer.
            prejoin_task: asyncio.Task[Any] | None = None
            if outbound_call_id:
                async def _prejoin(cid: str) -> Any:
                    try:
                        peer = await bot.join_webrtc(cid)
                        _log("WebRTC pre-warmed while ringing (48 kHz Opus)", quiet=args.quiet)
                        return peer
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        return None

                prejoin_task = asyncio.create_task(_prejoin(outbound_call_id))

            async def _cleanup_prejoin() -> None:
                if prejoin_task is None:
                    return
                if not prejoin_task.done():
                    prejoin_task.cancel()
                    try:
                        await prejoin_task
                    except (asyncio.CancelledError, Exception):
                        pass
                else:
                    try:
                        p = prejoin_task.result()
                        if p is not None:
                            await p.leave()
                    except Exception:
                        pass

            wait_answer = asyncio.create_task(answered_event.wait())
            wait_declined = asyncio.create_task(ended_before_answer_event.wait())
            wait_shutdown = asyncio.create_task(shutdown_event.wait())
            try:
                done, pending = await asyncio.wait(
                    {wait_answer, wait_declined, wait_shutdown},
                    timeout=args.ring_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

                if shutdown_event.is_set():
                    await _cleanup_prejoin()
                    if outbound_call_id:
                        try:
                            await bot.end_call(outbound_call_id, reason="cancelled")
                        except Exception:
                            pass
                    return EXIT_OK

                if not done:
                    _log("no answer (timed out)", quiet=args.quiet)
                    await _cleanup_prejoin()
                    if outbound_call_id:
                        try:
                            await bot.end_call(outbound_call_id, reason="timeout")
                        except Exception:
                            pass
                    return EXIT_NO_ANSWER

                if ended_before_answer_event.is_set() and not answered_event.is_set():
                    why = ended_before_answer_reason[0] if ended_before_answer_reason else "ended"
                    _log(f"call {why} before answer", quiet=args.quiet)
                    await _cleanup_prejoin()
                    return EXIT_NO_ANSWER
            finally:
                for t in (wait_answer, wait_declined, wait_shutdown):
                    if not t.done():
                        t.cancel()

            pre_peer = None
            if prejoin_task is not None:
                try:
                    pre_peer = await prejoin_task
                except Exception:
                    pre_peer = None

            call_task = asyncio.create_task(_handle_call(answered_ev[0], pre_peer=pre_peer))
            active_tasks.add(call_task)
            call_task.add_done_callback(active_tasks.discard)

            wait_stop = asyncio.create_task(shutdown_event.wait())
            _, pending = await asyncio.wait(
                {call_task, wait_stop},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            return EXIT_OK

        # Passive mode
        _log(f"ready (@{handle}) — tap Call in Octophone (Ctrl-C to quit)", quiet=args.quiet)
        if single_call:
            wait_single = asyncio.create_task(single_call_done.wait())
            wait_stop = asyncio.create_task(shutdown_event.wait())
            _, pending = await asyncio.wait(
                {wait_single, wait_stop},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        else:
            await shutdown_event.wait()
        return EXIT_OK
    finally:
        for cid in list(active_call_ids):
            try:
                await bot.end_call(cid, reason="hangup")
            except Exception:
                pass
        for task in list(active_tasks):
            if not task.done():
                task.cancel()
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)
        await bot.close()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = asyncio.run(_run_command(args))
    except KeyboardInterrupt:
        code = EXIT_OK
    raise SystemExit(code)


if __name__ == "__main__":
    main()
