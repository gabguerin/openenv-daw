"""TRL ``environment_factory`` class generated from the FastMCP tool registry.

Tool names, signatures and docstrings come from ``tools.registry`` (no duplication), and calls
go straight to the in-process simulator (no MCP client round trip) for training throughput.

    trainer = GRPOTrainer(model=..., train_dataset=build_dataset("train", 512, stratified=True),
                          environment_factory=DawToolEnv,
                          reward_funcs=[make_grpo_group_reward_func()],
                          args=GRPOConfig(...))
"""

from __future__ import annotations

import functools
import inspect
import itertools
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args, get_origin

from openenv.core.env_server.mcp_environment import get_server_tools
from openenv_daw.server.backends import Backend, SimBackend
from openenv_daw.server.episode import MAX_CONSECUTIVE_ERRORS, MAX_STEPS, Episode
from openenv_daw.server.music import detect_key, root_pc
from openenv_daw.server.rewards import DawRubric
from openenv_daw.server.rewards.musicality import track_notes
from openenv_daw.server.rewards.score import PASS_FLOOR
from openenv_daw.server.tasks.generators import families as all_families
from openenv_daw.server.tasks.generators import generate
from openenv_daw.server.tasks.store import TaskStore, default_store
from openenv_daw.server.tools import NoteIn, build_server, load_instructions

_SEEDS = itertools.count()


def _plain(annotation: Any) -> Any:
    """Swap pydantic models for ``dict`` so transformers' JSON-schema derivation accepts them."""
    if annotation is NoteIn:
        return dict
    args = get_args(annotation)
    if args and get_origin(annotation) is not None:
        new = tuple(_plain(a) for a in args)
        if new != args:
            origin = get_origin(annotation)
            try:
                return annotation.copy_with(new)  # typing generics, incl. Optional/Union
            except AttributeError:
                return (
                    origin[new]
                    if origin is not None and origin.__module__ == "builtins"
                    else annotation
                )
    return annotation


def _flatten(annotation: Any) -> list[Any]:
    return [annotation, *[x for a in get_args(annotation) for x in _flatten(a)]]


def _make_method(name: str, fn: Callable[..., Any]) -> Callable[..., str]:
    sig = inspect.signature(fn)
    hints = {
        k: _plain(v) for k, v in inspect.get_annotations(fn, eval_str=True).items() if k != "return"
    }

    def method(self: Any, *args: Any, **kwargs: Any) -> str:
        names = list(sig.parameters)
        arguments = {**dict(zip(names, args, strict=False)), **kwargs}
        return self._call(name, arguments)

    method.__name__ = name
    method.__qualname__ = f"DawToolEnv.{name}"
    doc = fn.__doc__ or ""
    if "notes" in sig.parameters and NoteIn in _flatten(
        inspect.get_annotations(fn, eval_str=True)["notes"]
    ):
        fields = ", ".join(f"{k} ({v.description})" for k, v in NoteIn.model_fields.items())
        doc = re.sub(
            r"^(\s*notes:.*)$",
            lambda m: f"{m.group(1)} Each note is an object with: {fields}.",
            doc,
            count=1,
            flags=re.M,
        )
    method.__doc__ = doc
    method.__annotations__ = {**hints, "return": str}
    method.__signature__ = sig.replace(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *[
                p.replace(annotation=hints.get(p.name, p.annotation))
                for p in sig.parameters.values()
            ],
        ],
        return_annotation=str,
    )
    return method


def _log_episode(path: Path, ep: Episode, split: str = "train") -> None:
    sc = ep.score
    assert sc is not None
    row = {
        "task_id": ep.task.task_id,
        "family": ep.task.family,
        "split": split,
        "reward": sc.reward,
        "success": sc.success,
        "gate_passed": sc.gate_passed,
        "musicality": sc.musicality,
        "calls": sc.calls,
        "error_count": sc.error_count,
        "termination": ep.termination,
        "failed_checks": sc.failed_checks,
    }
    line = json.dumps(row)
    with path.open("a") as f:
        f.write(line + "\n")
    print("GRPO_EPISODE", line, flush=True)


def make_environment_class(
    store: TaskStore | None = None,
    max_steps: int = MAX_STEPS,
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
    backend_factory: Callable[[], Backend] | None = None,
    shaped: bool = False,
    episode_log: Path | None = None,
) -> type:
    """Build an ``environment_factory`` class exposing every tool (plus submit). ``shaped`` scores
    ``train`` episodes with ``DawRubric(shaped=True)`` while always scoring ``dev`` and ``heldout``
    episodes with strict ``DawRubric(shaped=False)`` so ``eval_reward`` tracks true benchmark
    quality."""
    template = build_server(lambda: SimBackend(), on_submit=lambda s, r: {})
    tools = get_server_tools(template)

    class _Env:
        def __init__(self) -> None:
            self.store = store or default_store()
            self.episode: Episode | None = None
            self.split: str = "train"

        def reset(
            self,
            task_id: str | None = None,
            seed: int | None = None,
            split: str | None = None,
            **kwargs: Any,
        ) -> None:
            if task_id:
                task = self.store.get(task_id)
                resolved_split = split or task.split
            else:
                resolved_split = split or "train"
                gen_split = "train" if resolved_split == "dev" else resolved_split
                task = self.store.sample(gen_split, next(_SEEDS) if seed is None else seed)
            self.split = resolved_split
            use_shaped = shaped and self.split == "train"
            self.episode = Episode(
                task,
                max_steps,
                max_consecutive_errors,
                backend_factory,
                DawRubric(shaped=True) if use_shaped else DawRubric(shaped=False),
            )

        def get_reward(self) -> float:
            ep = self.episode
            if ep is None:
                return 0.0
            if not ep.done:  # stopped without submit or hit the generation limit: truncated
                ep.finalize(True, "no_submit")
            assert ep.score is not None
            if episode_log is not None:
                _log_episode(episode_log, ep, self.split)
            return float(ep.score.reward)

        def _call(self, name: str, arguments: dict[str, Any]) -> str:
            if self.episode is None:
                raise RuntimeError("environment not reset")
            if self.episode.done:
                raise ValueError("The episode is over; no further tool calls are accepted.")
            return json.dumps(self.episode.run(name, arguments))

    for name, tool in tools.items():
        setattr(_Env, name, _make_method(name, tool.fn))
    _Env.__name__ = _Env.__qualname__ = "DawToolEnv"
    return _Env


DawToolEnv = make_environment_class()


# --- GRPO group-level diversity (DRA-GRPO / GAPO) & tool-call efficiency (OTC-GRPO) ---------


def _symbolic_signature(
    ep: Episode,
) -> tuple[list[float], set[tuple[int, int]], set[int]] | None:
    """Extract tonic-normalized pitch-class histogram, interval bigrams, and 16th-onset set from
    newly created/edited tracks for intra-group diversity comparison."""
    old_ids = {t.id for t in ep.initial.tracks}
    tracks = [t for t in ep.backend.session.tracks if t.id not in old_ids and t.kind == "midi"]
    if not tracks:
        tracks = [t for t in ep.backend.session.tracks if t.kind == "midi"]
    notes = sorted(n for t in tracks for n in track_notes(t))
    if len(notes) < 2:
        return None
    key = next((m.key for m in ep.task.music if m.key), None)
    tonic = (
        root_pc(key.split()[0])
        if key
        else root_pc(detect_key([(n[1], n[2]) for n in notes])[0].split()[0])
    )
    hist = [0.0] * 12
    for _st, p, dur, _v in notes:
        hist[(p - tonic) % 12] += max(0.05, dur)
    norm = math.sqrt(sum(x * x for x in hist))
    if norm > 1e-9:
        hist = [x / norm for x in hist]
    pitches = [n[1] for n in notes]
    ivs = [max(-12, min(12, b - a)) for a, b in zip(pitches, pitches[1:], strict=False)]
    bigrams = {(ivs[i], ivs[i + 1]) for i in range(len(ivs) - 1)}
    onsets = {int(round(n[0] * 4.0)) for n in notes}
    return hist, bigrams, onsets


def _signature_similarity(
    a: tuple[list[float], set[tuple[int, int]], set[int]],
    b: tuple[list[float], set[tuple[int, int]], set[int]],
) -> float:
    pc_cos = sum(x * y for x, y in zip(a[0], b[0], strict=True))
    bg_jacc = len(a[1] & b[1]) / len(a[1] | b[1]) if (a[1] or b[1]) else 1.0
    on_jacc = len(a[2] & b[2]) / len(a[2] | b[2]) if (a[2] or b[2]) else 1.0
    return 0.40 * pc_cos + 0.35 * bg_jacc + 0.25 * on_jacc


FREE_DIVERSITY_FAMILIES = frozenset(
    {"melody_in_key", "vague_tonal", "accompany_clip", "vague_sketch"}
)


def make_grpo_group_reward_func(
    *,
    diversity_weight: float = 0.05,
    similarity_threshold: float = 0.88,
    otc_grace_calls: int = 2,
    otc_floor: float = 0.85,
) -> Callable[..., list[float]]:
    """Additive ``train``-only GRPO group reward function combining:

    1. **DRA-GRPO / GAPO Intra-Group Symbolic Novelty**: downweights near-duplicate musical
       rollouts among gate-passing completions in mixed groups (``2 <= len(passing) < len(group)``)
       for open-ended tonal families (``FREE_DIVERSITY_FAMILIES``) only.
    2. **OTC-GRPO Tool-Call Efficiency**: compares ``calls`` against the shortest gate-passing
       rollout in the same ``task_id`` group via a smooth sine multiplier (grace window + floor
       ``otc_floor``), never rewarding fast failure.

    All adjustments are clamped so ``base_reward + delta >= PASS_FLOOR`` (passing rollouts never
    drop below the failing-partial ceiling) and strictly ``0.0`` on ``dev``/``heldout`` episodes."""

    def grpo_group_reward(
        completions: list[Any],
        environments: list[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        if not environments or len(environments) != n:
            return [0.0] * n

        deltas = [0.0] * n
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, env in enumerate(environments):
            ep = getattr(env, "episode", None)
            split = getattr(env, "split", "train")
            if ep is None or ep.score is None or split != "train":
                continue
            groups[ep.task.task_id].append(idx)

        counts_by_family: dict[str, dict[str, int]] = {}
        for indices in groups.values():
            passing = [
                i for i in indices if environments[i].episode.score.gate_passed
            ]
            if len(passing) < 2:
                continue

            family = environments[passing[0]].episode.task.family
            # 1. DRA-GRPO symbolic diversity only for open-ended tonal families in mixed groups
            diversity_eligible = (
                diversity_weight > 0.0
                and family in FREE_DIVERSITY_FAMILIES
                and len(passing) < len(indices)
            )
            sigs: dict[int, tuple[list[float], set[tuple[int, int]], set[int]]] = {}
            if diversity_eligible:
                for i in passing:
                    if environments[i].episode.task.music:
                        sg = _symbolic_signature(environments[i].episode)
                        if sg is not None:
                            sigs[i] = sg

            # 2. OTC-GRPO minimum passing call count (preserved for all families & all-pass groups)
            min_calls = min(environments[i].episode.score.calls for i in passing)

            for i in passing:
                ep = environments[i].episode
                base_r = float(ep.score.reward)
                div_delta = 0.0
                otc_delta = 0.0

                if i in sigs and len(sigs) >= 2:
                    sg_i = sigs[i]
                    sims = [_signature_similarity(sg_i, sg_j) for j, sg_j in sigs.items() if j != i]
                    mean_sim = sum(sims) / len(sims)
                    if mean_sim > similarity_threshold:
                        excess = (mean_sim - similarity_threshold) / max(
                            1.0 - similarity_threshold, 1e-6
                        )
                        div_delta = -diversity_weight * min(1.0, excess)

                calls = ep.score.calls
                if calls > min_calls + otc_grace_calls:
                    ratio = min(1.0, (calls - (min_calls + otc_grace_calls)) / max(min_calls + 4, 4))
                    # Smooth sine decay from 1.0 down to otc_floor
                    mult = otc_floor + (1.0 - otc_floor) * math.cos(ratio * math.pi / 2.0)
                    otc_delta = -base_r * (1.0 - mult)

                if div_delta < 0.0 or otc_delta < 0.0:
                    entry = counts_by_family.setdefault(family, {"diversity": 0, "otc": 0})
                    if div_delta < 0.0:
                        entry["diversity"] += 1
                    if otc_delta < 0.0:
                        entry["otc"] += 1

                # Never push a passing rollout below PASS_FLOOR
                delta = div_delta + otc_delta
                min_delta = min(0.0, PASS_FLOOR - base_r)
                deltas[i] = round(max(min_delta, delta), 6)

        grpo_group_reward.last_stats = counts_by_family  # type: ignore[attr-defined]
        if counts_by_family:
            print("GRPO_GROUP_REWARD", json.dumps(counts_by_family, sort_keys=True), flush=True)
        return deltas

    grpo_group_reward.last_stats = {}  # type: ignore[attr-defined]
    return grpo_group_reward


@functools.cache
def tool_schemas() -> tuple[dict[str, Any], ...]:
    """The tool schemas TRL shows the model for ``DawToolEnv`` (``transformers.get_json_schema``
    over the generated methods, in TRL's order). The runner and the SFT export use these, so SFT
    data, rollouts and GRPO all render the same prompt."""
    from transformers.utils import get_json_schema

    cls = DawToolEnv
    inst = cls()
    return tuple(
        get_json_schema(getattr(inst, name))
        for name, _ in inspect.getmembers(cls, predicate=inspect.isfunction)
        if name not in ("reset", "get_reward") and not name.startswith("_")
    )


def _stratified_order(tasks: list[Any]) -> list[int]:
    """Indices of ``tasks`` interleaved round-robin across families (file order within one)."""
    by_family: dict[str, list[int]] = {}
    for i, t in enumerate(tasks):
        by_family.setdefault(t.family, []).append(i)
    order: list[int] = []
    for rank in range(max(map(len, by_family.values()), default=0)):
        order += [v[rank] for v in by_family.values() if rank < len(v)]
    return order


def build_dataset(
    split: str = "train",
    n: int = 256,
    store: TaskStore | None = None,
    stratified: bool = False,
    task_ids: list[str] | None = None,
    families: list[str] | None = None,
    tags: list[str] | None = None,
    seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Rows for ``train_dataset`` / ``eval_dataset``: a conversational ``prompt``, ``task_id``,
    ``split`` and ``family``. Supports ``stratified=True`` on both ``train`` (round-robin across
    families with optional ``families``/``tags``/``seed_offset``) and ``heldout``."""
    store = store or default_store()
    instructions = load_instructions()
    if task_ids is not None:
        tasks = [store.get(i) for i in task_ids]
    elif split == "heldout":
        pool = list(store.heldout)
        if families:
            fam_set = set(families)
            pool = [t for t in pool if t.family in fam_set]
        if tags:
            tag_set = set(tags)
            pool = [t for t in pool if tag_set & set(t.tags)]
        order = _stratified_order(pool) if stratified else list(range(len(pool)))
        tasks = [pool[order[i % len(order)]] for i in range(n)] if pool else []
    elif stratified or families or tags:
        fams = list(families) if families else list(all_families())
        tag_set = set(tags) if tags else set()
        tasks = []
        seed_by_fam = {f: seed_offset for f in fams}
        fam_idx = 0
        attempts = 0
        while len(tasks) < n and attempts < n * 25:
            f = fams[fam_idx % len(fams)]
            fam_idx += 1
            attempts += 1
            t = generate(f, seed_by_fam[f], "train")
            seed_by_fam[f] += 1
            if tag_set and not (tag_set & set(t.tags)):
                continue
            tasks.append(t)
    else:
        gen_split = "train" if split == "dev" else split
        tasks = [store.get_task(gen_split, seed_offset + i) for i in range(n)]
    return [
        {
            "prompt": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": t.intent},
            ],
            "task_id": t.task_id,
            "split": "dev" if split == "dev" else t.split,
            "family": t.family,
        }
        for t in tasks
    ]
