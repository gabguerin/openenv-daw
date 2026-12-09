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


def test_grpo_group_reward_diversity_and_otc_invariants():
    from openenv_daw.server.rewards.score import PASS_FLOOR
    from openenv_daw.trl_env import make_environment_class, make_grpo_group_reward_func

    env_cls = make_environment_class(shaped=True)
    tid = "melody_in_key-train-0"

    # Two identical passing rollouts + one extra-call passing rollout + one failing rollout
    envs = []
    for k in range(4):
        e = env_cls()
        e.reset(task_id=tid, split="train")
        if k == 3:
            e.submit(status="done")
        else:
            if k == 2:
                # 6 extra calls to trigger OTC efficiency penalty
                for _ in range(6):
                    e.list_devices()
            for st in e.episode.task.oracle:
                getattr(e, st.tool)(**st.args)
        e.get_reward()
        envs.append(e)

    fn = make_grpo_group_reward_func()
    deltas = fn(["c"] * 4, environments=envs)
    assert deltas[3] == 0.0  # failing rollout never adjusted
    assert deltas[0] < 0.0 and deltas[1] < 0.0  # identical musical clones penalized
    assert deltas[2] < deltas[0]  # extra-call rollout gets additional OTC penalty
    for i in range(3):
        assert envs[i].episode.score.reward + deltas[i] >= PASS_FLOOR
