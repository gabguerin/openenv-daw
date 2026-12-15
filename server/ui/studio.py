"""The "DAW Studio" Gradio UI: one private environment per visitor, live checks, manual tool
calls, oracle stepping, model stepping (OpenAI endpoint or in-process HF/PyTorch), free-form
custom prompts, and pure-NumPy audio playback.

Follows the official OpenEnv two-column numbered-card layout (``OPENENV_GRADIO_THEME`` and
``OPENENV_GRADIO_CSS``) both standalone (``app.py``) and mounted under ``/web`` via ``server/app.py``.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import gradio as gr
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction
from openenv_daw.server.audio.render import audition_item, render_session
from openenv_daw.server.backends import SimBackend
from openenv_daw.server.daw_environment import DawEnvironment
from openenv_daw.server.sim import ops
from openenv_daw.server.sim.catalog import load_catalog, load_library
from openenv_daw.server.sim.session import Session as SessionModel
from openenv_daw.server.tasks.generators import families

from . import agent, local_model, render, static_bridge
from .static_bridge import reset_kwargs, skeleton

CUSTOM_FAMILY = "(custom prompt)"
SANDBOX_MAX_STEPS_PER_TURN = 25

STARTER_TEMPLATES = (
    "Empty (120 BPM)",
    "Lo-Fi Sketch (85 BPM)",
    "House Sketch (124 BPM)",
)


def make_starter_session(template: str) -> SessionModel:
    """Build a starting ``Session`` for custom-prompt mode."""
    s = SessionModel(tempo_bpm=120.0, time_signature=(4, 4))
    if template == "Lo-Fi Sketch (85 BPM)":
        s.tempo_bpm = 85.0
        ops.create_track(s, "Drums", "midi")
        ops.insert_device(s, "Drums", "kit_lofi")
        ops.create_midi_clip(s, "Drums", 0.0, 8.0, "Beat")
        drum_notes = []
        for bar in range(2):
            off = bar * 4.0
            drum_notes.extend(
                [
                    {"pitch": 36, "start_beat": off + 0.0, "duration_beats": 0.25, "velocity": 110},
                    {"pitch": 36, "start_beat": off + 2.5, "duration_beats": 0.25, "velocity": 95},
                    {"pitch": 38, "start_beat": off + 1.0, "duration_beats": 0.25, "velocity": 100},
                    {"pitch": 38, "start_beat": off + 3.0, "duration_beats": 0.25, "velocity": 104},
                ]
            )
            for step in range(8):
                drum_notes.append(
                    {
                        "pitch": 42,
                        "start_beat": off + step * 0.5,
                        "duration_beats": 0.25,
                        "velocity": 84 if step % 2 == 0 else 60,
                    }
                )
        ops.insert_midi_notes(s, "Beat", drum_notes)

        ops.create_track(s, "Keys", "midi")
        ops.insert_device(s, "Keys", "mellow_keys")
        ops.set_mixer_channel(s, "Keys", volume_db=-3.0, pan=-0.15)
        ops.create_midi_clip(s, "Keys", 0.0, 8.0, "Chords")
        chords = [
            (0.0, [48, 55, 58, 63]),
            (2.0, [53, 56, 60, 63]),
            (4.0, [51, 55, 58, 62]),
            (6.0, [46, 53, 56, 62]),
        ]
        ops.insert_midi_notes(
            s,
            "Chords",
            [
                {"pitch": p, "start_beat": sb, "duration_beats": 1.75, "velocity": 82}
                for sb, ps in chords
                for p in ps
            ],
        )
    elif template == "House Sketch (124 BPM)":
        s.tempo_bpm = 124.0
        ops.create_track(s, "Drums", "midi")
        ops.insert_device(s, "Drums", "kit_house")
        ops.create_midi_clip(s, "Drums", 0.0, 8.0, "FourOnFloor")
        notes = []
        for bar in range(2):
            off = bar * 4.0
            for b in range(4):
                notes.append(
                    {"pitch": 36, "start_beat": off + b, "duration_beats": 0.25, "velocity": 118}
                )
                notes.append(
                    {
                        "pitch": 46 if b % 2 == 1 else 42,
                        "start_beat": off + b + 0.5,
                        "duration_beats": 0.25,
                        "velocity": 88,
                    }
                )
            notes.append(
                {"pitch": 39, "start_beat": off + 1.0, "duration_beats": 0.25, "velocity": 102}
            )
            notes.append(
                {"pitch": 39, "start_beat": off + 3.0, "duration_beats": 0.25, "velocity": 105}
            )
        ops.insert_midi_notes(s, "FourOnFloor", notes)

        ops.create_track(s, "Bass", "midi")
        ops.insert_device(s, "Bass", "sub_bass")
        ops.set_mixer_channel(s, "Bass", volume_db=-2.0)
        ops.create_midi_clip(s, "Bass", 0.0, 8.0, "Bassline")
        bass = [
            (0.0, 36, 0.75),
            (1.5, 36, 0.5),
            (2.0, 39, 0.75),
            (3.0, 41, 0.75),
            (4.0, 36, 0.75),
            (5.5, 43, 0.5),
            (6.0, 41, 0.75),
            (7.0, 39, 0.75),
        ]
        ops.insert_midi_notes(
            s,
            "Bassline",
            [
                {"pitch": p, "start_beat": sb, "duration_beats": d, "velocity": 108}
                for sb, p, d in bass
            ],
        )
    return s


class SandboxSession:
    """Free-form, multi-turn DAW session for manual model testing without Ableton."""

    def __init__(self, template: str = STARTER_TEMPLATES[0]) -> None:
        self.backend = SimBackend()
        self.initial = make_starter_session(template)
        self.backend.load(self.initial)
        self.turns: list[dict[str, Any]] = []
        self.step_log: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = [self.initial.snapshot()]
        self.step_replies: dict[int, str] = {}
        self.view_step: int | None = None
        self.turn_done: bool = False

    def reset(self, template: str = STARTER_TEMPLATES[0]) -> None:
        self.initial = make_starter_session(template)
        self.backend.load(self.initial)
        self.turns.clear()
        self.step_log.clear()
        self.snapshots = [self.initial.snapshot()]
        self.step_replies.clear()
        self.view_step = None
        self.turn_done = False

    def ensure_turn(self, prompt: str) -> None:
        prompt = prompt.strip()
        if not prompt:
            return
        if not self.turns or self.turn_done or self.turns[-1]["prompt"] != prompt:
            self.turns.append({"prompt": prompt, "steps": []})
            self.turn_done = False

    def execute_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "submit":
            status = str(args.get("status", "done"))
            reason = str(args.get("reason", ""))
            data: dict[str, Any] = {
                "ok": True,
                "status": status,
                "reason": reason,
                "message": "Turn submitted. Enter a follow-up prompt to keep editing this project.",
            }
            self.turn_done = True
        else:
            try:
                data = self.backend.call(tool, args)
            except Exception as e:
                data = {"ok": False, "error": {"code": "invalid_args", "message": str(e)}}

        err = data.get("error") if isinstance(data, dict) and data.get("ok") is False else None
        entry = {
            "step": len(self.step_log) + 1,
            "tool": tool,
            "arguments": args,
            "ok": err is None,
            "error": err,
            "result": data,
        }
        self.step_log.append(entry)
        if self.turns:
            self.turns[-1]["steps"].append(entry)
        self.snapshots.append(self.backend.session.snapshot())
        self.view_step = None
        return entry

    def current_session(self) -> SessionModel:
        if self.view_step is not None and 0 <= self.view_step < len(self.snapshots):
            return SessionModel.restore(self.snapshots[self.view_step])
        return self.backend.session

    def views(self) -> tuple[str, str, str, str, str]:
        """Return ``(task, arrangement, reward, checks, log)`` matching benchmark view tuple."""
        latest = len(self.snapshots) - 1
        vs = self.view_step if self.view_step is not None and self.view_step < latest else None
        k = latest if vs is None else vs
        cur = SessionModel.restore(self.snapshots[k])
        prev = SessionModel.restore(self.snapshots[k - 1]) if k > 0 else None
        sub = f"custom · {len(self.turns)} turn(s) · {len(self.step_log)} step(s)"
        if self.turn_done:
            sub += " · submitted"
        if vs is not None:
            sub += f" · viewing step {vs}"
        reward_html = (
            '<div class="ds-card"><h4>Mode</h4>'
            '<span class="ds-mut">Custom prompt · listen to evaluate.</span></div>'
        )
        return (
            render.custom_prompt_html(self.turns),
            render.arrangement_html(cur, self.initial, prev),
            reward_html,
            "",
            render.episode_html(
                self.step_log,
                k if k > 0 else None,
                sub,
                bool(self.step_log or self.turns),
            ),
        )


class Session:
    """Per-visitor state held in ``gr.State``."""

    def __init__(self, env: DawEnvironment) -> None:
        self.env = env
        self.oracle_i = 0
        self.snapshots: list[dict[str, Any]] = []  # [0] = initial, [k] = after step k
        self.step_replies: dict[int, str] = {}  # step index (1-based) -> formatted reply markdown
        self.view_step: int | None = None
        self.mode: Literal["benchmark", "custom"] = "benchmark"
        self.sandbox = SandboxSession()

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass


def sync_snapshots(sess: Session) -> None:
    """Keep ``snapshots`` aligned with the episode's steps (one snapshot per logged step)."""
    static_bridge.sync_snapshots(sess.env.episode, sess.snapshots)


def _views(sess: Session | None) -> tuple[Any, ...]:
    """task, project, reward, checks, episode."""
    if sess is None:
        return static_bridge.empty_views()
    if sess.mode == "custom":
        return sess.sandbox.views()
    if sess.env.episode is None:
        return static_bridge.empty_views()
    return static_bridge.episode_views(sess.env.episode, sess.snapshots, sess.view_step)


def _active_session(sess: Session | None) -> SessionModel:
    if sess is None:
        return SessionModel()
    if sess.mode == "custom":
        return sess.sandbox.current_session()
    if sess.env.episode is None:
        return SessionModel()
    sync_snapshots(sess)
    if sess.view_step is not None and 0 <= sess.view_step < len(sess.snapshots):
        return SessionModel.restore(sess.snapshots[sess.view_step])
    return sess.env.episode.backend.session


def _track_choices(s: SessionModel) -> list[tuple[str, str]]:
    choices = [("Full Mix", "__all__")]
    for t in s.tracks:
        if t.kind == "midi":
            choices.append((f"{t.name} ({t.id})", t.id))
    return choices


def _render_audio_for_session(
    s: SessionModel, track_choice: str = "__all__"
) -> tuple[int, Any] | None:
    """Render stereo audio when the session has notes, else ``None`` for a clean empty player."""
    has_notes = any(c.notes for t in s.tracks if t.kind == "midi" for c in t.clips)
    if not has_notes:
        return None
    solo_id = None if not track_choice or track_choice == "__all__" else track_choice
    if solo_id is not None and not any(t.id == solo_id for t in s.tracks):
        solo_id = None
    return render_session(s, solo_track_id=solo_id)


async def _call(sess: Session, tool: str, args: dict[str, Any]) -> None:
    # step_async: the sync step returns an un-awaited rubric coroutine inside a running loop
    await sess.env.step_async(CallToolAction(tool_name=tool, arguments=args))
    sess.view_step = None


async def _invoke_model(
    cfg: agent.ModelConfig | local_model.LocalModelConfig,
    messages: list[dict[str, Any]],
    oa_tools: list[dict[str, Any]],
    caller: Callable[
        [Any, list[dict[str, Any]], list[dict[str, Any]]],
        Awaitable[agent.ModelReply],
    ]
    | None = None,
) -> agent.ModelReply:
    if caller is not None:
        return await caller(cfg, messages, oa_tools)
    if isinstance(cfg, local_model.LocalModelConfig):
        return await local_model.next_local_call(cfg, messages, oa_tools)
    return await agent.next_call(cfg, messages, oa_tools)


async def step_with_model(
    sess: Session,
    cfg: agent.ModelConfig | local_model.LocalModelConfig,
    oa_tools: list[dict[str, Any]],
    *,
    caller: Callable[
        [Any, list[dict[str, Any]], list[dict[str, Any]]],
        Awaitable[agent.ModelReply],
    ]
    | None = None,
) -> tuple[bool, str]:
    """Ask the configured model for one tool call and execute it in ``sess``."""
    ep = sess.env.episode
    if ep is None:
        return False, "Reset first."
    if ep.done:
        return False, "The episode is over; reset."
    messages = agent.build_messages(ep.task.intent, ep.step_log)
    reply = await _invoke_model(cfg, messages, oa_tools, caller)
    failure = static_bridge.reply_failure(reply)
    if failure is not None or reply.tool is None:
        return False, failure or "Model returned no tool call."
    await _call(sess, reply.tool, reply.args)
    formatted = static_bridge.format_model_reply(reply, ep.step_log[-1])
    sess.step_replies[len(ep.step_log)] = formatted
    return True, formatted


async def step_sandbox_with_model(
    sess: Session,
    prompt: str,
    cfg: agent.ModelConfig | local_model.LocalModelConfig,
    oa_tools: list[dict[str, Any]],
    *,
    caller: Callable[
        [Any, list[dict[str, Any]], list[dict[str, Any]]],
        Awaitable[agent.ModelReply],
    ]
    | None = None,
) -> tuple[bool, str]:
    """Ask the configured model for one tool call in custom-prompt mode and execute it."""
    sb = sess.sandbox
    if not prompt.strip() and not sb.turns:
        return False, "Enter a prompt first (e.g. 'Make a 90 BPM lofi beat with mellow keys')."
    if prompt.strip():
        sb.ensure_turn(prompt)
    if sb.turn_done:
        return False, "Turn submitted. Enter a new prompt to continue editing this project."
    messages = agent.build_sandbox_messages(sb.turns)
    reply = await _invoke_model(cfg, messages, oa_tools, caller)
    failure = static_bridge.reply_failure(reply)
    if failure is not None or reply.tool is None:
        return False, failure or "Model returned no tool call."
    entry = sb.execute_tool(reply.tool, reply.args)
    formatted = static_bridge.format_model_reply(reply, entry)
    sb.step_replies[len(sb.step_log)] = formatted
    return True, formatted


def _library_catalog_rows(role_filter: str = "all", query: str = "") -> list[tuple[str, str]]:
    """Choices ``(label, item_id)`` covering every item in ``library.yaml`` and ``devices.yaml``."""
    q = query.strip().lower()
    rows: list[tuple[str, str]] = []
    for iid, item in load_library().items():
        if role_filter != "all" and item.role != role_filter:
            continue
        hay = f"{iid} {item.name} {item.kind} {item.base or ''} {' '.join(item.tags)}".lower()
        if q and q not in hay:
            continue
        base_tag = f" ({item.base})" if item.base else f" ({item.kind})"
        rows.append((f"{item.name} [{iid}]{base_tag}", iid))
    for did, spec in load_catalog().items():
        if role_filter != "all" and spec.role != role_filter:
            continue
        hay = f"{did} {spec.role} {spec.description}".lower()
        if q and q not in hay:
            continue
        rows.append((f"{did} [catalog {spec.role}]", did))
    return rows


def _library_item_markdown(item_id: str | None) -> str:
    if not item_id:
        return "Select a sound or device to inspect and audition."
    lib = load_library()
    if item_id in lib:
        it = lib[item_id]
        lines = [
            f"**{it.name}** (`{it.id}`) — `{it.kind}` · `{it.role}`"
            + (f" · base `{it.base}`" if it.base else ""),
        ]
        if it.tags:
            lines.append("Tags: " + ", ".join(f"`{t}`" for t in it.tags))
        if it.overrides:
            ov = ", ".join(f"`{k}={v}`" for k, v in it.overrides.items())
            lines.append(f"Overrides: {ov}")
        elif it.params:
            ps = ", ".join(f"`{k}: {v}`" for k, v in it.params)
            lines.append(f"Read-only params: {ps}")
        return "\n\n".join(lines)
    cat = load_catalog()
    if item_id in cat:
        sp = cat[item_id]
        pnames = ", ".join(f"`{k}`" for k in sp.params)
        return f"**{sp.id}** (catalog `{sp.role}`) — {sp.description}\n\nParams: {pnames}"
    return f"Unknown item `{item_id}`."


def build_daw_studio(
    web_manager: Any,
    action_fields: Any,
    metadata: Any,
    is_chat_env: bool,
    title: str,
    quick_start_md: str | None,
    *,
    env_factory: Callable[[], DawEnvironment],
) -> gr.Blocks:
    probe = env_factory()
    tools = probe.step(ListToolsAction()).tools  # type: ignore[attr-defined]
    schemas = {t.name: t.input_schema for t in tools}
    descriptions = {t.name: (t.description or "") for t in tools}
    oa_tools = agent.openai_tools(tools)
    probe.close()
    fams = ["(any)", *families()]
    on_space = agent.is_space()
    defaults = agent.default_config()
    default_backend = "Local HF Model" if local_model.is_zerogpu() else "OpenAI Endpoint"
    lib_rows = _library_catalog_rows()
    first_lib_id = lib_rows[0][1] if lib_rows else ""

    def new_session() -> Session:
        return Session(env_factory())

    def need(sess: Session | None) -> Session:
        return sess or new_session()

    def _audio_and_tracks(sess: Session, track_choice: str = "__all__"):
        cur = _active_session(sess)
        choices = _track_choices(cur)
        valid_ids = {v for _, v in choices}
        chosen = track_choice if track_choice in valid_ids else "__all__"
        return gr.update(choices=choices, value=chosen), _render_audio_for_session(cur, chosen)

    def _resolve_model_cfg(
        backend: str,
        url: str,
        model: str,
        key: str,
        local_id: str,
        adapter: str,
        thinking: bool,
        temperature: Any,
        max_tokens: Any,
        oauth_token: gr.OAuthToken | None,
    ) -> tuple[agent.ModelConfig | local_model.LocalModelConfig | None, str | None]:
        try:
            mt = max(int(max_tokens), 1) if max_tokens is not None else defaults.max_tokens
        except (TypeError, ValueError):
            mt = defaults.max_tokens
        try:
            temp = max(0.0, min(float(temperature), 2.0)) if temperature is not None else 0.0
        except (TypeError, ValueError):
            temp = 0.0

        if backend == "Local HF Model":
            mid = (local_id or "").strip() or local_model.DEFAULT_LOCAL_HF_MODEL
            return (
                local_model.LocalModelConfig(
                    model_id=mid,
                    adapter_path=(adapter or "").strip(),
                    temperature=temp,
                    max_tokens=mt,
                    enable_thinking=bool(thinking),
                ),
                None,
            )

        if on_space:
            if oauth_token is None or not oauth_token.token:
                return None, "Sign in with Hugging Face first (or switch to Local HF Model)."
            return (
                agent.ModelConfig(
                    base_url=agent.HF_ROUTER_URL,
                    model=(model or "").strip() or defaults.model,
                    api_key=oauth_token.token,
                    temperature=temp,
                    max_tokens=mt,
                ),
                None,
            )
        return (
            agent.ModelConfig(
                base_url=(url or "").strip() or defaults.base_url,
                model=(model or "").strip() or defaults.model,
                api_key=(key or "").strip(),
                temperature=temp,
                max_tokens=mt,
            ),
            None,
        )

    def _mode_updates(is_custom: bool):
        return (
            gr.update(visible=not is_custom),  # step_oracle_btn
            gr.update(visible=not is_custom),  # checks_acc
        )

    def _step_detail(sess: Session, step_i: int) -> str:
        if step_i <= 0:
            return ""
        replies = sess.sandbox.step_replies if sess.mode == "custom" else sess.step_replies
        if step_i in replies:
            return replies[step_i]
        log_entries = (
            sess.sandbox.step_log
            if sess.mode == "custom"
            else (sess.env.episode.step_log if sess.env.episode else [])
        )
        if 1 <= step_i <= len(log_entries):
            e = log_entries[step_i - 1]
            return (
                f"`{e['tool']}`\n```json\n{json.dumps(e['arguments'], indent=2)}\n```\n\n"
                f"```json\n{json.dumps(e['result'], indent=1)[:4000]}\n```"
            )
        return ""

    def init(sess):
        sess = need(sess)
        t_upd, audio = _audio_and_tracks(sess)
        return (sess, *_views(sess), t_upd, audio)

    def reset(sess, split, family, number, starter, randomize=False):
        sess = need(sess)
        sess.mode = "benchmark"
        kw = reset_kwargs(split, family, number, randomize)
        sess.env.reset(**kw)
        sess.oracle_i = 0
        sess.snapshots, sess.view_step = [], None
        sess.step_replies.clear()
        t_upd, audio = _audio_and_tracks(sess)
        return (sess, *_views(sess), "", "", kw["seed"], "", t_upd, audio, *_mode_updates(False))

    def random_task(sess, split, family, number, starter):
        return reset(sess, split, family, number, starter, True)

    def on_family_change(sess, split, family, number, starter):
        return reset(sess, split, family, number, starter, True)

    def on_starter_change(sess, starter):
        sess = need(sess)
        sess.mode = "custom"
        sess.sandbox.reset(starter or STARTER_TEMPLATES[0])
        t_upd, audio = _audio_and_tracks(sess)
        return (sess, *_views(sess), "", "", t_upd, audio, *_mode_updates(True))

    async def manual(sess, tool, raw, track_choice):
        sess = need(sess)
        try:
            args = json.loads(raw or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            return (sess, *_views(sess), f"Invalid JSON: {e}", gr.update(), gr.update())

        if sess.mode == "custom":
            entry = sess.sandbox.execute_tool(tool, args)
            t_upd, audio = _audio_and_tracks(sess, track_choice)
            msg = "```json\n" + json.dumps(entry["result"], indent=1)[:4000] + "\n```"
            return (sess, *_views(sess), msg, t_upd, audio)

        if sess.env.episode is None:
            return (sess, *_views(sess), "Reset first.", gr.update(), gr.update())
        if sess.env.episode.done:
            return (sess, *_views(sess), "The episode is over; reset.", gr.update(), gr.update())
        await _call(sess, tool, args)
        last = sess.env.episode.step_log[-1]
        t_upd, audio = _audio_and_tracks(sess, track_choice)
        return (
            sess,
            *_views(sess),
            "```json\n" + json.dumps(last["result"], indent=1)[:4000] + "\n```",
            t_upd,
            audio,
        )

    def pick_tool(tool):
        return skeleton(schemas.get(tool, {})), descriptions.get(tool, "")

    def select_step(sess, track_choice, evt: gr.EventData):
        sess = need(sess)
        data = getattr(evt, "_data", None) or {}
        detail: Any = gr.update()
        if isinstance(data, dict) and str(data.get("step", "")).isdigit():
            step_i = int(data["step"])
            if sess.mode == "custom":
                sess.sandbox.view_step = step_i
            else:
                sess.view_step = step_i
            detail = _step_detail(sess, step_i)
        t_upd, audio = _audio_and_tracks(sess, track_choice)
        return (sess, *_views(sess), detail, t_upd, audio)

    def select_track_audio(sess, track_choice):
        sess = need(sess)
        return _render_audio_for_session(_active_session(sess), track_choice)

    async def oracle_step(sess, track_choice):
        sess = need(sess)
        if sess.mode == "custom":
            return (sess, *_views(sess), "Oracle is only available for benchmark tasks.", gr.update(), gr.update())
        ep = sess.env.episode
        if ep is None or ep.done or sess.oracle_i >= len(ep.task.oracle):
            return (sess, *_views(sess), "Nothing left to replay.", gr.update(), gr.update())
        st = ep.task.oracle[sess.oracle_i]
        sess.oracle_i += 1
        await _call(sess, st.tool, st.args)
        t_upd, audio = _audio_and_tracks(sess, track_choice)
        return (sess, *_views(sess), f"oracle: `{st.tool}`", t_upd, audio)

    def _maybe_enter_custom_mode(sess: Session, custom_prompt: str | None, starter: str | None) -> str:
        prompt_text = (custom_prompt or "").strip()
        if prompt_text:
            if sess.mode != "custom":
                sess.mode = "custom"
                sess.sandbox.reset(starter or STARTER_TEMPLATES[0])
            sess.sandbox.ensure_turn(prompt_text)
        return prompt_text

    async def model_step(
        sess,
        custom_prompt,
        starter,
        backend,
        url,
        model,
        key,
        local_id,
        adapter,
        thinking,
        temperature,
        max_tokens,
        track_choice,
        oauth_token: gr.OAuthToken | None = None,
    ):
        sess = need(sess)
        cfg, err = _resolve_model_cfg(
            backend, url, model, key, local_id, adapter, thinking, temperature, max_tokens, oauth_token
        )
        if err is not None or cfg is None:
            return (
                sess,
                *_views(sess),
                err or "Missing model configuration.",
                gr.update(),
                gr.update(),
                *_mode_updates(sess.mode == "custom"),
            )
        prompt_text = _maybe_enter_custom_mode(sess, custom_prompt, starter)
        if sess.mode == "custom":
            _, msg = await step_sandbox_with_model(sess, prompt_text, cfg, oa_tools)
        else:
            _, msg = await step_with_model(sess, cfg, oa_tools)
        t_upd, audio = _audio_and_tracks(sess, track_choice)
        return (sess, *_views(sess), msg, t_upd, audio, *_mode_updates(sess.mode == "custom"))

    async def model_run(
        sess,
        custom_prompt,
        starter,
        backend,
        url,
        model,
        key,
        local_id,
        adapter,
        thinking,
        temperature,
        max_tokens,
        track_choice,
        oauth_token: gr.OAuthToken | None = None,
    ):
        sess = need(sess)
        cfg, err = _resolve_model_cfg(
            backend, url, model, key, local_id, adapter, thinking, temperature, max_tokens, oauth_token
        )
        if err is not None or cfg is None:
            yield (
                sess,
                *_views(sess),
                err or "Missing model configuration.",
                gr.update(),
                gr.update(),
                *_mode_updates(sess.mode == "custom"),
            )
            return

        prompt_text = _maybe_enter_custom_mode(sess, custom_prompt, starter)
        if sess.mode == "custom":
            if not prompt_text and not sess.sandbox.turns:
                yield (
                    sess,
                    *_views(sess),
                    "Enter a prompt first.",
                    gr.update(),
                    gr.update(),
                    *_mode_updates(True),
                )
                return
            last_msg = ""
            for step_idx in range(1, SANDBOX_MAX_STEPS_PER_TURN + 1):
                if sess.sandbox.turn_done:
                    break
                ok, msg = await step_sandbox_with_model(sess, "", cfg, oa_tools)
                last_msg = msg
                t_upd, _ = _audio_and_tracks(sess, track_choice)
                status = (
                    msg
                    if (not ok or sess.sandbox.turn_done)
                    else f"*Running step {step_idx}/{SANDBOX_MAX_STEPS_PER_TURN}...*\n\n{msg}"
                )
                yield (sess, *_views(sess), status, t_upd, gr.update(), *_mode_updates(True))
                if not ok or sess.sandbox.turn_done:
                    break
            t_upd, audio = _audio_and_tracks(sess, track_choice)
            yield (sess, *_views(sess), last_msg, t_upd, audio, *_mode_updates(True))
            return

        ep = sess.env.episode
        if ep is None:
            yield (
                sess,
                *_views(sess),
                "Reset first (or type a custom prompt above).",
                gr.update(),
                gr.update(),
                *_mode_updates(False),
            )
            return
        if ep.done:
            yield (
                sess,
                *_views(sess),
                "The episode is over; reset.",
                gr.update(),
                gr.update(),
                *_mode_updates(False),
            )
            return
        last_msg = ""
        for _ in range(ep.max_steps):
            ep = sess.env.episode
            if ep is None or ep.done:
                break
            ok, msg = await step_with_model(sess, cfg, oa_tools)
            last_msg = msg
            t_upd, _ = _audio_and_tracks(sess, track_choice)
            status = (
                msg
                if (not ok or ep.done)
                else f"*Running step {ep.step_count}/{ep.max_steps}...*\n\n{msg}"
            )
            yield (sess, *_views(sess), status, t_upd, gr.update(), *_mode_updates(False))
            if not ok:
                break
        t_upd, audio = _audio_and_tracks(sess, track_choice)
        yield (sess, *_views(sess), last_msg, t_upd, audio, *_mode_updates(False))

    def filter_library(role_filter, query):
        rows = _library_catalog_rows(role_filter, query)
        val = rows[0][1] if rows else None
        return gr.update(choices=rows, value=val), _library_item_markdown(val)

    def inspect_library_item(item_id):
        return _library_item_markdown(item_id)

    def audition_library_item(item_id):
        if not item_id:
            return None
        return audition_item(item_id)

    def toggle_backend(backend):
        is_local = backend == "Local HF Model"
        return gr.update(visible=(not is_local and not on_space)), gr.update(visible=is_local)

    # --- OpenEnv Two-Column Layout ----------------------------------------------------------
    step_js = (
        "element.addEventListener('click', e => { const r = e.target.closest('[data-step]');"
        " if (r) trigger('click', {step: r.dataset.step}); });"
    )
    header = (
        '<div class="oe-header"><span class="oe-eyebrow">openenv_daw · MCP environment</span>'
        "<h1>DAW</h1><p>A tool-use environment for music production: edit a project with "
        "portable DAW tools — manually, with the oracle, or with a model — and listen to "
        "the result.</p></div>"
    )
    first = next(iter(schemas))

    with gr.Blocks(title=title) as demo:
        state = gr.State(None, time_to_live=3600, delete_callback=lambda s: s and s.close())
        gr.HTML(render.STUDIO_CSS)
        gr.HTML(header)

        with gr.Row(equal_height=False):
            # Left column: 3 numbered OpenEnv cards
            with gr.Column(scale=3, min_width=360):
                # 1. Start an episode
                with gr.Column(elem_classes="oe-card"):
                    with gr.Row(elem_classes="oe-row", equal_height=True):
                        gr.HTML(
                            '<div class="oe-step"><h2>1. Start an episode</h2>'
                            "<p>Type any prompt below and press <code>Enter</code>, or reset a benchmark task.</p></div>"
                        )
                        reset_btn = gr.Button("Reset", scale=0, min_width=100)
                        random_btn = gr.Button("Random task", scale=0, min_width=130)
                    custom_prompt = gr.Textbox(
                        label="Ask anything (custom prompt)",
                        placeholder="e.g. Make a 92 BPM lo-fi beat with kit_lofi drums and mellow_keys in C minor — press Enter to run",
                        lines=1,
                    )
                    task_card = gr.HTML()
                    with gr.Accordion("Choose a task or starter", open=False, elem_classes="oe-raw"):
                        family = gr.Dropdown(fams, value="(any)", label="Task family")
                        with gr.Row():
                            split = gr.Radio(
                                ["train", "heldout"], value="train", label="Split"
                            )
                            number = gr.Number(
                                0,
                                precision=0,
                                minimum=0,
                                label="Seed",
                                info="heldout: wraps within the family's tasks",
                            )
                        starter_template = gr.Dropdown(
                            list(STARTER_TEMPLATES),
                            value=STARTER_TEMPLATES[0],
                            label="Starter project (for custom prompts)",
                        )

                # 2. Project & Listen
                with gr.Column(elem_classes="oe-card"):
                    gr.HTML(
                        '<div class="oe-step"><h2>2. Project &amp; Listen</h2>'
                        "<p>Inspect the arrangement and press Play to hear the current step.</p></div>"
                    )
                    arrangement = gr.HTML(render.arrangement_html(SessionModel(), SessionModel()))
                    with gr.Row(equal_height=True):
                        audio_out = gr.Audio(
                            type="numpy",
                            label="Listen",
                            interactive=False,
                            scale=3,
                        )
                        track_sel = gr.Dropdown(
                            choices=[("Full Mix", "__all__")],
                            value="__all__",
                            label="Source",
                            scale=1,
                            min_width=150,
                        )
                    with gr.Accordion("Call a tool manually", open=False, elem_classes="oe-raw"):
                        tool = gr.Radio(
                            list(schemas), value=first, show_label=False, elem_classes="oe-tools"
                        )
                        tool_doc = gr.Markdown(descriptions.get(first, ""))
                        args = gr.Code(skeleton(schemas[first]), language="json", label="Arguments")
                        run_btn = gr.Button("Run", variant="primary", elem_classes="oe-run")
                        result = gr.Markdown()
                    with gr.Accordion("Audition library sounds", open=False, elem_classes="oe-raw"):
                        with gr.Row():
                            lib_role = gr.Radio(
                                ["all", "instrument", "audio_fx"],
                                value="all",
                                label="Role",
                                scale=1,
                            )
                            lib_search = gr.Textbox(
                                label="Search",
                                placeholder="bass, lofi, pad, reverb, 808...",
                                scale=2,
                            )
                        with gr.Row(equal_height=True):
                            lib_picker = gr.Dropdown(
                                choices=lib_rows,
                                value=first_lib_id,
                                label=f"Library ({len(lib_rows)} sounds)",
                                scale=3,
                            )
                            lib_audition_btn = gr.Button("Audition", scale=0, min_width=110)
                        lib_info = gr.Markdown(_library_item_markdown(first_lib_id))
                        lib_audio = gr.Audio(
                            type="numpy",
                            label="Sound preview",
                            interactive=False,
                            autoplay=True,
                        )

                # 3. Run a model
                with gr.Column(elem_classes="oe-card"):
                    gr.HTML(
                        '<div class="oe-step"><h2>3. Run a model</h2>'
                        "<p>Ask a model for the next tool call and run it.</p></div>"
                    )
                    if on_space:
                        with gr.Row(equal_height=True):
                            gr.LoginButton(scale=0, min_width=190)
                            model_name: Any = gr.Dropdown(
                                choices=list(agent.SPACE_MODEL_CHOICES),
                                value=defaults.model,
                                allow_custom_value=True,
                                label="Model (HF Inference credits)",
                                info="Defaults to our Qwen3.5-4B SFT model; pick another or type any HF model ID.",
                                scale=3,
                            )
                        model_url: Any = gr.State(agent.HF_ROUTER_URL)
                        model_key: Any = gr.State("")
                    with gr.Row():
                        model_step_btn = gr.Button("Step model", variant="primary")
                        model_run_btn = gr.Button("Run to end")
                        model_stop_btn = gr.Button("Stop", variant="stop", scale=0, min_width=90)
                        step_oracle_btn = gr.Button("Step oracle")
                    with gr.Accordion("Model settings", open=False, elem_classes="oe-raw"):
                        model_backend = gr.Radio(
                            ["OpenAI Endpoint", "Local HF Model"],
                            value=default_backend,
                            label="Backend",
                        )
                        with gr.Group(
                            visible=(default_backend == "OpenAI Endpoint" and not on_space)
                        ) as endpoint_group:
                            if not on_space:
                                model_url = gr.Textbox(
                                    value=defaults.base_url,
                                    label="Base URL",
                                    placeholder=agent.DEFAULT_LOCAL_URL,
                                )
                                model_name = gr.Textbox(
                                    value=defaults.model,
                                    label="Model",
                                    placeholder=agent.DEFAULT_LOCAL_MODEL,
                                )
                                model_key = gr.Textbox(
                                    value=defaults.api_key,
                                    label="API key",
                                    type="password",
                                    placeholder="optional",
                                )
                        with gr.Group(visible=(default_backend == "Local HF Model")) as local_group:
                            local_model_id = gr.Textbox(
                                value=local_model.DEFAULT_LOCAL_HF_MODEL,
                                label="Checkpoint path or HF repo ID",
                                placeholder="gabguerin/openenv-daw-qwen35-4b-sft-r0 or /path/to/model",
                            )
                            local_adapter = gr.Textbox(
                                value="",
                                label="Optional LoRA adapter path",
                                placeholder="optional",
                            )
                            local_thinking = gr.Checkbox(
                                value=True, label="Enable thinking (<think>)"
                            )
                        with gr.Row():
                            model_temp = gr.Slider(
                                minimum=0.0,
                                maximum=1.5,
                                value=0.6,
                                step=0.05,
                                label="Temperature",
                            )
                            model_max_tokens = gr.Number(
                                value=defaults.max_tokens,
                                precision=0,
                                minimum=1,
                                label="Max tokens",
                            )
                    model_out = gr.Markdown()

            # Right column: Episode + Reward + Checks
            with gr.Column(scale=2, min_width=320):
                with gr.Column(elem_classes=["oe-card", "ds-epsec"]):
                    log = gr.HTML(js_on_load=step_js)
                    reward = gr.HTML()
                    with gr.Accordion("Checks", open=False, elem_classes="oe-raw") as checks_acc:
                        checks = gr.HTML()

        # --- Event wiring -------------------------------------------------------------------
        views = [task_card, arrangement, reward, checks, log]
        mode_outs = [step_oracle_btn, checks_acc]
        reset_inputs = [state, split, family, number, starter_template]
        reset_outs = [
            state,
            *views,
            result,
            model_out,
            number,
            custom_prompt,
            track_sel,
            audio_out,
            *mode_outs,
        ]
        action_outs = [state, *views, result, track_sel, audio_out]
        model_inputs = [
            state,
            custom_prompt,
            starter_template,
            model_backend,
            model_url,
            model_name,
            model_key,
            local_model_id,
            local_adapter,
            local_thinking,
            model_temp,
            model_max_tokens,
            track_sel,
        ]
        model_outs = [state, *views, model_out, track_sel, audio_out, *mode_outs]
        free: dict[str, Any] = {"concurrency_limit": None}

        demo.load(init, state, [state, *views, track_sel, audio_out], **free)
        reset_btn.click(reset, reset_inputs, reset_outs, **free)
        random_btn.click(random_task, reset_inputs, reset_outs, **free)
        family.input(on_family_change, reset_inputs, reset_outs, **free)
        starter_template.change(
            on_starter_change,
            [state, starter_template],
            [state, *views, result, model_out, track_sel, audio_out, *mode_outs],
            **free,
        )
        tool.change(pick_tool, tool, [args, tool_doc], **free)
        run_btn.click(manual, [state, tool, args, track_sel], action_outs, **free)
        step_oracle_btn.click(oracle_step, [state, track_sel], action_outs, **free)
        model_step_btn.click(model_step, model_inputs, model_outs, **free)
        run_evt = model_run_btn.click(model_run, model_inputs, model_outs, **free)
        prompt_submit_evt = custom_prompt.submit(model_run, model_inputs, model_outs, **free)
        model_stop_btn.click(None, None, None, cancels=[run_evt, prompt_submit_evt], **free)
        log.click(
            select_step,
            [state, track_sel],
            [state, *views, model_out, track_sel, audio_out],
            **free,
        )
        track_sel.change(select_track_audio, [state, track_sel], audio_out, **free)
        model_backend.change(toggle_backend, model_backend, [endpoint_group, local_group], **free)
        lib_role.change(filter_library, [lib_role, lib_search], [lib_picker, lib_info], **free)
        lib_search.input(filter_library, [lib_role, lib_search], [lib_picker, lib_info], **free)
        lib_picker.change(inspect_library_item, lib_picker, lib_info, **free)
        lib_audition_btn.click(audition_library_item, lib_picker, lib_audio, **free)

    return demo


def build_standalone_studio(
    env_factory: Callable[[], DawEnvironment] = DawEnvironment,
    title: str = "OpenEnv Agentic Environment: openenv_daw",
) -> gr.Blocks:
    """Build the standalone Gradio app (used by ``app.py`` and Hugging Face Gradio Spaces)."""
    return build_daw_studio(
        None,
        [],
        None,
        False,
        title,
        None,
        env_factory=env_factory,
    )
