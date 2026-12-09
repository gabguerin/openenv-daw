"""In-process local Hugging Face / PyTorch model runner for DAW Studio.

Supports local checkpoint folders, Hugging Face Hub repos, optional PEFT LoRA adapters, and
Hugging Face ZeroGPU (``@spaces.GPU``). All heavy imports (``torch``, ``transformers``, ``peft``)
are deferred so the app stays lightweight when only OpenAI-compatible endpoints are used.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import dataclass
from typing import Any

from . import agent

DEFAULT_LOCAL_HF_MODEL = os.getenv(
    "OPENENV_DAW_LOCAL_MODEL", "gabguerin/openenv-daw-qwen35-4b-sft-r0"
)

_LOCK = threading.Lock()
_CACHED_KEY: tuple[str, str, bool] | None = None
_CACHED_MODEL: Any = None
_CACHED_TOKENIZER: Any = None


@dataclass
class LocalModelConfig:
    model_id: str = DEFAULT_LOCAL_HF_MODEL
    adapter_path: str = ""
    temperature: float = 0.6
    max_tokens: int = 2048
    enable_thinking: bool = True
    trust_remote_code: bool = False


def is_zerogpu() -> bool:
    """True when running inside a Hugging Face ZeroGPU Space."""
    return os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true", "yes")


def _select_device_and_dtype() -> tuple[str, Any]:
    import torch

    if is_zerogpu() or torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


def load_local_model(
    model_id: str,
    adapter_path: str = "",
    *,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load and cache ``(model, tokenizer)`` for in-process inference."""
    global _CACHED_KEY, _CACHED_MODEL, _CACHED_TOKENIZER

    key = (model_id.strip(), adapter_path.strip(), trust_remote_code)
    with _LOCK:
        if _CACHED_KEY == key and _CACHED_MODEL is not None and _CACHED_TOKENIZER is not None:
            return _CACHED_MODEL, _CACHED_TOKENIZER

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Release previous weights before loading a new checkpoint
        if _CACHED_MODEL is not None:
            _CACHED_MODEL = None
            _CACHED_TOKENIZER = None
            _CACHED_KEY = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        device, dtype = _select_device_and_dtype()
        tok = AutoTokenizer.from_pretrained(key[0], trust_remote_code=trust_remote_code)
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token_id = tok.eos_token_id

        model: Any = AutoModelForCausalLM.from_pretrained(
            key[0],
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        if key[1]:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, key[1])
        model = model.to(device)
        model.eval()

        _CACHED_KEY = key
        _CACHED_MODEL = model
        _CACHED_TOKENIZER = tok
        return model, tok


def preload_zerogpu_model() -> None:
    """Eagerly load ``OPENENV_DAW_LOCAL_MODEL`` at module scope on ZeroGPU Spaces.

    ZeroGPU intercepts ``.to("cuda")`` at import time, packs weights to disk, and streams them into
    VRAM on ``@spaces.GPU`` calls. Must be called only after ``import spaces``.
    """
    model_id = os.getenv("OPENENV_DAW_LOCAL_MODEL", "").strip()
    if is_zerogpu() and model_id:
        load_local_model(model_id, os.getenv("OPENENV_DAW_LOCAL_ADAPTER", "").strip())


def _normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure ``tool_calls[].function.arguments`` are dicts when chat templates expect mappings."""
    out: list[dict[str, Any]] = []
    for m in messages:
        tcs = m.get("tool_calls")
        if not tcs:
            out.append(m)
            continue
        new_tcs = []
        for tc in tcs:
            fn = dict(tc.get("function") or {})
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        fn["arguments"] = parsed
                except ValueError:
                    pass
            new_tcs.append({**tc, "function": fn})
        out.append({**m, "tool_calls": new_tcs})
    return out


def _generate_sync(
    cfg: LocalModelConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> agent.ModelReply:
    try:
        import torch
    except ImportError:
        return agent.ModelReply(
            error=(
                "In-process local models require PyTorch and Transformers. "
                "Install with `uv sync --extra ui --extra local-model` or use OpenAI Endpoint mode."
            )
        )

    if not cfg.model_id.strip():
        return agent.ModelReply(error="Provide a local checkpoint path or Hugging Face repo ID.")

    try:
        model, tok = load_local_model(
            cfg.model_id, cfg.adapter_path, trust_remote_code=cfg.trust_remote_code
        )
    except Exception as e:
        return agent.ModelReply(error=f"Failed to load local model {cfg.model_id!r}: {e}")

    norm_msgs = _normalize_messages_for_template(messages)
    template_kwargs: dict[str, Any] = {
        "tools": tools,
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    try:
        encoded = tok.apply_chat_template(
            norm_msgs, enable_thinking=cfg.enable_thinking, **template_kwargs
        )
    except TypeError:
        encoded = tok.apply_chat_template(norm_msgs, **template_kwargs)

    device = next(model.parameters()).device
    input_ids = encoded["input_ids"].to(device)
    attn_mask = encoded.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max(int(cfg.max_tokens), 1),
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    }
    if cfg.temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(cfg.temperature)
        gen_kwargs["top_p"] = 0.95
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        out_ids = model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)

    prompt_len = input_ids.shape[1]
    new_ids = out_ids[0, prompt_len:].tolist()
    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(tok.eos_token_id)
    truncated = len(new_ids) >= gen_kwargs["max_new_tokens"] and (
        not new_ids or new_ids[-1] not in eos_ids
    )
    decoded = tok.decode(new_ids, skip_special_tokens=False)
    # Strip trailing EOS/turn-end tokens while keeping <think> and <tool_call> tags intact
    for tok_str in (tok.eos_token, "<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        if tok_str:
            decoded = decoded.replace(tok_str, "")

    return agent.parse_text_reply(decoded.strip(), max_tokens=cfg.max_tokens, truncated=truncated)


def _maybe_wrap_zerogpu(fn: Any) -> Any:
    if not is_zerogpu():
        return fn
    try:
        import spaces  # type: ignore[import-not-found]
    except ImportError:
        return fn
    return spaces.GPU(duration=60)(fn)


_run_generate = _maybe_wrap_zerogpu(_generate_sync)


async def next_local_call(
    cfg: LocalModelConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> agent.ModelReply:
    """Async wrapper around in-process model generation."""
    return await asyncio.to_thread(_run_generate, cfg, messages, tools)
