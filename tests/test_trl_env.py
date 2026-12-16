import json

import pytest

pytest.importorskip("transformers")
from openenv_daw.server.tools import build_server  # noqa: E402
from openenv_daw.trl_env import DawToolEnv, build_dataset  # noqa: E402
from transformers.utils import get_json_schema  # noqa: E402


def _tool_methods():
    return [
        n
        for n, f in vars(DawToolEnv).items()
        if callable(f) and not n.startswith("_") and n not in ("reset", "get_reward")
    ]


def test_methods_match_registry_and_have_schemas():
    from openenv.core.env_server.mcp_environment import get_server_tools
    from openenv_daw.server.backends import SimBackend

    reg = set(get_server_tools(build_server(lambda: SimBackend(), on_submit=lambda s, r: {})))
    assert set(_tool_methods()) == reg and "submit" in reg
    env = DawToolEnv()
    for n in reg:
        schema = get_json_schema(getattr(env, n))
        assert schema["function"]["name"] == n and schema["function"]["description"]


def test_oracle_through_wrapper_scores_one():
    rows = build_dataset("train", 12)
    for row in rows:
        env = DawToolEnv()
        env.reset(task_id=row["task_id"])
        for st in env.episode.task.oracle:
            out = json.loads(getattr(env, st.tool)(**st.args))
            assert out.get("ok") is True or st.tool == "submit", out
        assert env.get_reward() == 1.0
        with pytest.raises(ValueError):
            env.get_session()


def test_no_submit_is_truncated_and_scored():
    env = DawToolEnv()
    env.reset(task_id=build_dataset("train", 1)[0]["task_id"])
    assert env.get_reward() <= 0.0 + 1.0  # scored without raising
    assert env.episode.score.truncated


def test_split_aware_rubric_and_stratified_train_dataset():
    from openenv_daw.server.tasks.generators import families
    from openenv_daw.trl_env import make_environment_class

    rows = build_dataset("train", len(families()), stratified=True)
    assert len({r["family"] for r in rows}) == len(families())
    assert all(r["split"] == "train" for r in rows)

    env_cls = make_environment_class(shaped=True)
    env_h = env_cls()
    held_row = build_dataset("heldout", 1)[0]
    env_h.reset(task_id=held_row["task_id"], split="heldout")
    assert env_h.episode.rubric.shaped is False

    env_t = env_cls()
    env_t.reset(task_id=rows[0]["task_id"], split="train")
    assert env_t.episode.rubric.shaped is True

    # dev split: resolvable train IDs, marked split="dev", scored with strict rubric
    dev_rows = build_dataset("dev", len(families()), stratified=True, seed_offset=90000)
    assert len({r["family"] for r in dev_rows}) == len(families())
    assert all(r["split"] == "dev" and "-train-" in r["task_id"] for r in dev_rows)
    env_d = env_cls()
    env_d.reset(task_id=dev_rows[0]["task_id"], split=dev_rows[0]["split"])
    assert env_d.split == "dev"
    assert env_d.episode.rubric.shaped is False


def _run_group(env_cls, tid: str, *, split: str = "train", n_pass: int, n_fail: int, extra_calls_on: int | None = None):
    envs = []
    for k in range(n_pass + n_fail):
        e = env_cls()
        e.reset(task_id=tid, split=split)
        if k >= n_pass:
            e.submit(status="done")
        else:
            if extra_calls_on is not None and k == extra_calls_on:
                for _ in range(6):
                    e.list_devices()
            for st in e.episode.task.oracle:
                getattr(e, st.tool)(**st.args)
        e.get_reward()
        envs.append(e)
    return envs


def test_grpo_group_reward_diversity_and_otc_invariants():
    from openenv_daw.server.rewards.score import PASS_FLOOR
    from openenv_daw.trl_env import make_environment_class, make_grpo_group_reward_func

    env_cls = make_environment_class(shaped=True)
    fn = make_grpo_group_reward_func()
    fn_no_div = make_grpo_group_reward_func(diversity_weight=0.0)

    # 1. Eligible family (melody_in_key), mixed group: duplicate melodies incur diversity + OTC
    envs = _run_group(env_cls, "melody_in_key-train-0", n_pass=3, n_fail=1, extra_calls_on=2)
    deltas = fn(["c"] * 4, environments=envs)
    deltas_no_div = fn_no_div(["c"] * 4, environments=envs)
    assert deltas[3] == 0.0  # failing rollout never adjusted
    assert deltas[0] == pytest.approx(-0.05) and deltas[1] == pytest.approx(-0.05)
    assert deltas[2] < deltas[0]  # extra-call rollout gets additional OTC penalty
    assert deltas[2] < deltas_no_div[2]  # diversity + OTC both applied
    assert deltas_no_div[0] == 0.0 and deltas_no_div[2] < 0.0
    assert fn.last_stats == {"melody_in_key": {"diversity": 3, "otc": 1}}
    for i in range(3):
        assert envs[i].episode.score.reward + deltas[i] >= PASS_FLOOR

    # 2. Eligible family, all-gate-pass group: diversity skipped, OTC still preserved
    all_pass = _run_group(env_cls, "melody_in_key-train-0", n_pass=3, n_fail=0, extra_calls_on=2)
    assert fn(["c"] * 3, environments=all_pass) == fn_no_div(["c"] * 3, environments=all_pass)
    assert fn.last_stats == {"melody_in_key": {"diversity": 0, "otc": 1}}

    # 3. Constrained families (chord_progression, vague_beat): diversity excluded, OTC preserved
    for tid in ("chord_progression-train-0", "vague_beat-train-0"):
        c_envs = _run_group(env_cls, tid, n_pass=3, n_fail=1, extra_calls_on=2)
        c_deltas = fn(["c"] * 4, environments=c_envs)
        c_no_div = fn_no_div(["c"] * 4, environments=c_envs)
        assert c_deltas == c_no_div
        assert c_deltas[0] == 0.0 and c_deltas[1] == 0.0 and c_deltas[2] < 0.0 and c_deltas[3] == 0.0
        fam = tid.split("-", 1)[0]
        assert fn.last_stats == {fam: {"diversity": 0, "otc": 1}}

    # 4. dev and heldout splits receive neither diversity nor OTC
    for split in ("dev", "heldout"):
        tid = "melody_in_key-train-0" if split == "dev" else build_dataset("heldout", 1)[0]["task_id"]
        eval_envs = _run_group(env_cls, tid, split=split, n_pass=3, n_fail=1, extra_calls_on=2)
        assert fn(["c"] * 4, environments=eval_envs) == [0.0, 0.0, 0.0, 0.0]
        assert fn.last_stats == {}


def test_chord_progression_train_patterns_disjoint_and_oracle_valid():
    from importlib import resources

    import yaml
    from openenv_daw.server.episode import Episode
    from openenv_daw.server.music import roman_chord
    from openenv_daw.server.tasks.generators import generate
    from openenv_daw.server.tasks.store import load_heldout

    tpl_path = resources.files("openenv_daw.server.tasks").joinpath("templates.yaml")
    slots = yaml.safe_load(tpl_path.read_text())["chord_progression"]["slots"]
    held_progs = {
        "-".join(c.args["numerals"])
        for t in load_heldout()
        if t.family == "chord_progression"
        for c in t.checks
        if c.kind == "chord_progression"
    }
    for mode, slot_name, sample_key in (
        ("major", "prog_major", "C major"),
        ("minor", "prog_minor", "A minor"),
    ):
        train_p = set(slots[slot_name]["train"])
        held_slot_p = set(slots[slot_name]["heldout"])
        assert train_p.isdisjoint(held_slot_p), f"{slot_name} train/heldout overlap"
        assert train_p.isdisjoint(held_progs), f"{slot_name} train overlaps heldout.jsonl"
        for prog in train_p:
            for num in prog.split("-"):
                pcs = roman_chord(sample_key, num)
                assert len(pcs) == 3, (mode, prog, num)

    # Every train progression generated across 120 seeds passes its oracle cleanly
    seen_progs: set[str] = set()
    for seed in range(120):
        t = generate("chord_progression", seed, "train")
        for c in t.checks:
            if c.kind == "chord_progression":
                seen_progs.add("-".join(c.args["numerals"]))
        ep = Episode(t)
        for st in t.oracle:
            ep.run(st.tool, st.args)
        assert ep.score is not None and ep.score.success, (t.task_id, ep.score)
    expected_all = set(slots["prog_major"]["train"]) | set(slots["prog_minor"]["train"])
    assert expected_all <= seen_progs, expected_all - seen_progs
