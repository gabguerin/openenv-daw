#!/usr/bin/env python3
"""Build (and optionally push) a portable Hugging Face Gradio Space (``sdk: gradio``) for DAW Studio.

Stages a self-contained folder with ``app.py``, the ``openenv_daw`` package, ``requirements.txt``
(excluding platform-managed ``gradio``, ``spaces``, and ``huggingface_hub``), and ``README.md``
frontmatter. Supports both lightweight CPU Spaces (OpenAI/HF Inference endpoint + pure-NumPy audio)
and ZeroGPU Spaces (in-process local HF model + pure-NumPy audio).

    python scripts/push_gradio_space.py --out dist/gradio-space --mode cpu
    python scripts/push_gradio_space.py --out dist/gradio-space --mode zerogpu --model gabguerin/openenv-daw-lfm3-1.7b-sft
    python scripts/push_gradio_space.py --push --repo-id <you>/openenv-daw-studio --mode cpu
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "gabguerin/openenv-daw"
DEFAULT_GRADIO_SDK_VERSION = "6.15.1"

# Package subdirectories copied into ``<out>/openenv_daw/`` so ``import openenv_daw`` works on Spaces.
PACKAGE_FILES = [
    "__init__.py",
    "models.py",
    "client.py",
    "cli.py",
    "app.py",
    "py.typed",
]
PACKAGE_DIRS = [
    "server",
    "adapters",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", "static"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

BASE_REQUIREMENTS = [
    "openenv>=0.13,<0.14",
    "fastmcp>=3,<4",
    "pydantic>=2.7",
    "pyyaml>=6.0",
    "numpy>=1.26",
    "httpx>=0.27",
]
ZEROGPU_EXTRA_REQUIREMENTS = [
    "transformers>=4.46",
    "accelerate>=0.34",
    "peft>=0.13",
]


def space_requirements(mode: str) -> str:
    """``requirements.txt`` for the Space (never pins gradio/spaces/huggingface_hub)."""
    reqs = list(BASE_REQUIREMENTS)
    if mode == "zerogpu":
        reqs.extend(ZEROGPU_EXTRA_REQUIREMENTS)
    return "\n".join(reqs) + "\n"


def space_readme(mode: str, model_id: str | None = None) -> str:
    """Space card with ``sdk: gradio`` frontmatter."""
    text = (PACKAGE_ROOT / "README.md").read_text()
    _, front, _ = text.split("---", 2)
    meta: dict[str, Any] = yaml.safe_load(front)
    for key in ("app_port", "base_path"):
        meta.pop(key, None)
    meta["sdk"] = "gradio"
    meta["sdk_version"] = DEFAULT_GRADIO_SDK_VERSION
    meta["app_file"] = "app.py"
    meta["python_version"] = "3.12"
    if mode == "zerogpu":
        meta["startup_duration_timeout"] = "30m"
        meta.pop("hf_oauth", None)
        meta.pop("hf_oauth_scopes", None)
    else:
        meta["hf_oauth"] = True
        meta["hf_oauth_scopes"] = ["inference-api"]

    card = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).rstrip()
    extra = (
        f"\n- Default local model (`OPENENV_DAW_LOCAL_MODEL`): `{model_id}`\n"
        if mode == "zerogpu" and model_id
        else ""
    )
    body = (
        "# DAW Studio (Gradio)\n\n"
        "Interactive Gradio environment for testing DAW tool-use models without Ableton Live:\n\n"
        "- **Custom prompt & Benchmark tasks**: evaluate on `train` / `heldout` tasks with live"
        " rubric checks and oracle stepping, or pick `(custom prompt)` to test any free-form"
        " music production request across multiple turns.\n"
        "- **Project & Listen**: inspect the arrangement piano roll and listen to the rendered"
        " mix (full mix or solo track) at any step via the built-in pure-NumPy synthesizer.\n"
        "- **Sound Library**: audition every preset, drum kit, audio FX, rack, and plugin in"
        " `library.yaml` (zero external soundbank downloads).\n\n"
        "## Links\n\n"
        "- **Qwen3.5-4B SFT R0 model**: [gabguerin/openenv-daw-qwen35-4b-sft-r0](https://huggingface.co/gabguerin/openenv-daw-qwen35-4b-sft-r0)\n"
        "- **LFM3-1.7B SFT model**: [gabguerin/openenv-daw-lfm3-1.7b-sft](https://huggingface.co/gabguerin/openenv-daw-lfm3-1.7b-sft)\n"
        "- **Task dataset**: [gabguerin/openenv-daw-tasks](https://huggingface.co/datasets/gabguerin/openenv-daw-tasks)\n"
        f"{extra}"
    )
    return f"---\n{card}\n---\n\n{body}"


def build_gradio_space(
    out_dir: Path,
    *,
    mode: str = "cpu",
    model_id: str | None = None,
) -> Path:
    """Stage a complete, portable HF Gradio Space into ``out_dir`` (recreated) and return it."""
    if mode not in ("cpu", "zerogpu"):
        raise ValueError(f"mode must be 'cpu' or 'zerogpu', got {mode!r}")

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    pkg_dir = out_dir / "openenv_daw"
    pkg_dir.mkdir()

    for rel in PACKAGE_FILES:
        src = PACKAGE_ROOT / rel
        if src.is_file():
            shutil.copy2(src, pkg_dir / rel)

    for rel_dir in PACKAGE_DIRS:
        src_root = PACKAGE_ROOT / rel_dir
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            if any(part in SKIP_PARTS for part in p.parts) or p.suffix in SKIP_SUFFIXES:
                continue
            if p.name == "Dockerfile":
                continue
            dst = pkg_dir / p.relative_to(PACKAGE_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

    # Root Space entrypoint (imports openenv_daw from the sibling package folder)
    shutil.copy2(PACKAGE_ROOT / "app.py", out_dir / "app.py")
    (out_dir / "requirements.txt").write_text(space_requirements(mode))
    (out_dir / "README.md").write_text(space_readme(mode, model_id=model_id))
    return out_dir


def push_gradio_space(
    out_dir: Path,
    repo_id: str,
    *,
    mode: str = "cpu",
    model_id: str | None = None,
    token: str | None = None,
) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    create_kw: dict[str, Any] = {
        "repo_type": "space",
        "space_sdk": "gradio",
        "exist_ok": True,
    }
    if mode == "zerogpu":
        create_kw["space_hardware"] = "zero-a10g"
    api.create_repo(repo_id, **create_kw)
    if mode == "zerogpu" and model_id:
        api.add_space_variable(repo_id, "OPENENV_DAW_LOCAL_MODEL", model_id)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="space",
        delete_patterns="*",
        commit_message=f"Update Gradio DAW Studio ({mode})",
    )
    return f"https://huggingface.co/spaces/{repo_id}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=PACKAGE_ROOT / "dist" / "gradio-space")
    ap.add_argument("--mode", choices=["cpu", "zerogpu"], default="cpu")
    ap.add_argument(
        "--model",
        default="gabguerin/openenv-daw-qwen35-4b-sft-r0",
        help="Default HF model repo for --mode zerogpu",
    )
    ap.add_argument("--push", action="store_true", help="upload the built Space to the Hub")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = ap.parse_args()
    site = build_gradio_space(args.out, mode=args.mode, model_id=args.model)
    n_files = sum(1 for p in site.rglob("*") if p.is_file())
    print(f"built {site} ({n_files} files, mode={args.mode})")
    if args.push:
        print(f"pushed {push_gradio_space(site, args.repo_id, mode=args.mode, model_id=args.model)}")


if __name__ == "__main__":
    main()
