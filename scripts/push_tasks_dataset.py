#!/usr/bin/env python3
"""Export and push the ``openenv-daw-tasks`` dataset (train + heldout) to the Hugging Face Hub.

Preserves the exact schema of ``gabguerin/openenv-daw-tasks``:
- ``data/train.jsonl``: 4,096 deterministic generated tasks (``TaskStore.get_task("train", 0..4095)``)
- ``data/heldout.jsonl``: all held-out tasks from ``server/tasks/heldout.jsonl``
- ``README.md``: dataset card with exact per-family counts

    uv run python scripts/push_tasks_dataset.py --out dist/tasks-dataset
    uv run python scripts/push_tasks_dataset.py --push --repo-id gabguerin/openenv-daw-tasks
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from openenv_daw.server.daw_environment import TRAIN_EPOCH
from openenv_daw.server.tasks.model import Task
from openenv_daw.server.tasks.store import default_store

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "gabguerin/openenv-daw-tasks"


def task_row(t: Task) -> dict[str, Any]:
    """Serialize one ``Task`` to the exact dataset schema on ``gabguerin/openenv-daw-tasks``."""
    return {
        "task_id": t.task_id,
        "family": t.family,
        "split": t.split,
        "intent": t.intent,
        "expected_status": t.expected_status,
        "tags": list(t.tags),
        "touchable": list(t.touchable),
        "allowed_new": list(t.allowed_new),
        "initial_state_json": json.dumps(t.initial_state, separators=(",", ":")),
        "checks_json": json.dumps(
            [c.model_dump(mode="json") for c in t.checks], separators=(",", ":")
        ),
        "oracle_json": json.dumps(
            [o.model_dump(mode="json") for o in t.oracle], separators=(",", ":")
        ),
        "music_json": json.dumps(
            [m.model_dump(mode="json") for m in t.music], separators=(",", ":")
        ),
    }


def dataset_readme(train_tasks: list[Task], heldout_tasks: list[Task]) -> str:
    train_counts = Counter(t.family for t in train_tasks)
    heldout_counts = Counter(t.family for t in heldout_tasks)
    all_fams = sorted(set(train_counts) | set(heldout_counts))
    infeasible_n = sum(1 for t in heldout_tasks if t.expected_status == "blocked")
    rows = "\n".join(
        f"| `{fam}` | {train_counts.get(fam, 0)} | {heldout_counts.get(fam, 0)} |"
        for fam in all_fams
    )
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - rl-environment
  - openenv
  - audio
  - music
  - daw
  - midi
  - tool-use
  - mcp
  - ableton
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: heldout
        path: data/heldout.jsonl
---

# openenv-daw-tasks

Task suite for [`gabguerin/openenv-daw`](https://huggingface.co/spaces/gabguerin/openenv-daw), an OpenEnv MCP environment for training DAW tool-use agents.
The core simulator is DAW-agnostic; an Ableton Live adapter exposes the same tools over MCP.

- **`train`**: {len(train_tasks)} deterministic generated tasks (`TaskStore.get_task("train", 0..{len(train_tasks) - 1})`).
- **`heldout`**: {len(heldout_tasks)} held-out evaluation tasks across {len(all_fams)} families with unseen templates and values (including {infeasible_n} infeasible tasks where the expected status is `blocked`).

## Schema

Each row contains:
- `task_id`, `family`, `split`, `intent`, `expected_status` (`"done"` or `"blocked"`)
- `tags`, `touchable`, `allowed_new` (lists of strings)
- `initial_state_json`, `checks_json`, `oracle_json`, `music_json` (JSON-serialized environment specs)

## Families

| Family | Train | Held-out |
|---|---|---|
{rows}

## Links

- **Environment & Space**: [gabguerin/openenv-daw](https://huggingface.co/spaces/gabguerin/openenv-daw)
- **Qwen3.5-4B SFT R0 model**: [gabguerin/openenv-daw-qwen35-4b-sft-r0](https://huggingface.co/gabguerin/openenv-daw-qwen35-4b-sft-r0)
- **LFM3-1.7B SFT model**: [gabguerin/openenv-daw-lfm3-1.7b-sft](https://huggingface.co/gabguerin/openenv-daw-lfm3-1.7b-sft)
"""


def build_tasks_dataset(out_dir: Path, *, n_train: int = TRAIN_EPOCH) -> tuple[Path, int, int]:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True)

    store = default_store()
    train_tasks = [store.get_task("train", i) for i in range(n_train)]
    heldout_tasks = list(store.heldout)

    with (data_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(task_row(t), ensure_ascii=False) + "\n")

    with (data_dir / "heldout.jsonl").open("w", encoding="utf-8") as f:
        for t in heldout_tasks:
            f.write(json.dumps(task_row(t), ensure_ascii=False) + "\n")

    (out_dir / "README.md").write_text(dataset_readme(train_tasks, heldout_tasks), encoding="utf-8")
    return out_dir, len(train_tasks), len(heldout_tasks)


def push_tasks_dataset(out_dir: Path, repo_id: str, token: str | None = None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
        delete_patterns="*",
        commit_message="Update openenv-daw-tasks (train=4096, heldout=305)",
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=PACKAGE_ROOT / "dist" / "tasks-dataset")
    ap.add_argument("--n-train", type=int, default=TRAIN_EPOCH)
    ap.add_argument("--push", action="store_true", help="upload the built dataset to the Hub")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = ap.parse_args()
    out, n_tr, n_ho = build_tasks_dataset(args.out, n_train=args.n_train)
    print(f"built {out} (train={n_tr}, heldout={n_ho})")
    if args.push:
        print(f"pushed {push_tasks_dataset(out, args.repo_id)}")


if __name__ == "__main__":
    main()
