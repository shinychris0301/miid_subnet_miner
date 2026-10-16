"""Shared CUDA placement for model_testing scripts (CPU offload vs full GPU)."""

from __future__ import annotations

import os
import sys
from typing import Any


def place_diffusers_pipeline(
    pipe: Any,
    dev: str,
    *,
    default_offload_on_cuda: bool,
    prefer_sequential_offload: bool = False,
) -> None:
    """Move pipeline to device, or enable CPU offload on CUDA when requested.

    - If ``default_offload_on_cuda`` is True and ``dev == "cuda"``, offload is used unless
      ``MIID_ENABLE_CPU_OFFLOAD`` is ``0`` / ``false`` / ``no``.
    - If ``default_offload_on_cuda`` is False, offload is used only when
      ``MIID_ENABLE_CPU_OFFLOAD`` is ``1`` / ``true`` / ``yes``.
    - For huge models (e.g. FLUX Kontext), ``prefer_sequential_offload=True`` tries
      ``enable_sequential_cpu_offload()`` first (lower peak VRAM than model offload on ~16GB).
      Disable with ``MIID_SEQUENTIAL_CPU_OFFLOAD=0``.
    """
    if dev != "cuda":
        pipe.to(dev)
        return

    # Hybrid placement (2026-09-23). Measured on the live miner, a warm 1024x1024
    # generation costs 26.0s: encode 6.5s, denoise 14.1s (8 steps x 2.0s), and
    # "decode" 5.3s. A 161 MB VAE cannot spend 5.3s decoding one image on this
    # card -- that is enable_model_cpu_offload streaming the 7.4 GB transformer
    # back to CPU, and the same traffic inflates encode. About 11s of every 26s
    # is PCIe transfer rather than compute.
    #
    # Weights total 15.2 GB against 16.3 GB of VRAM, so the pipeline cannot stay
    # resident -- but it does not have to. The transformer (7.4 GB) runs on every
    # one of the 8 steps and the VAE (0.16 GB) twice; both stay on the GPU. Only
    # the text encoder (7.7 GB) is streamed, layer by layer, and it runs once per
    # generation. Peak VRAM is then the transformer plus activations plus one
    # text-encoder layer, not the whole pipeline.
    #
    # This cuts generation time WITHOUT cutting generations, which is what the
    # 2026-09-22 retry-budget experiment showed is the only safe way to do it:
    # fewer generations cost filled slots, and an unfilled slot scores zero.
    #
    # Off by default. MIID_PLACEMENT=hybrid enables it; anything else keeps the
    # previous behaviour exactly. Any failure falls through to that behaviour.
    if os.environ.get("MIID_PLACEMENT", "").strip().lower() == "hybrid":
        if _place_hybrid(pipe, dev):
            return

    env = os.environ.get("MIID_ENABLE_CPU_OFFLOAD", "").strip().lower()
    if default_offload_on_cuda:
        want_offload = env not in ("0", "false", "no")
    else:
        want_offload = env in ("1", "true", "yes")

    if not want_offload:
        pipe.to(dev)
        return

    seq_ok = os.environ.get("MIID_SEQUENTIAL_CPU_OFFLOAD", "1").strip().lower() not in (
        "0", "false", "no",
    )
    if prefer_sequential_offload and seq_ok:
        try:
            pipe.enable_sequential_cpu_offload()
            return
        except Exception as exc:  # noqa: BLE001
            print(
                f"enable_sequential_cpu_offload failed ({exc}); trying model CPU offload",
                file=sys.stderr,
            )

    try:
        pipe.enable_model_cpu_offload()
        return
    except Exception as exc:  # noqa: BLE001
        print(f"enable_model_cpu_offload failed ({exc}); falling back to pipe.to(cuda)", file=sys.stderr)
    pipe.to(dev)


def _pin_input_embeddings(text_encoder: Any, dev: str, weights: dict) -> str:
    """Keep the input embedding resident and un-hooked so ``text_encoder.device``
    is never ``meta``.

    Root cause found 2026-09-24 (traceback captured in a controlled window):
    diffusers' ``Flux2KleinPipeline._get_qwen3_prompt_embeds`` builds ``input_ids``
    on ``text_encoder.device``, and a transformers model reports the device of its
    first parameter - ``embed_tokens.weight``. Under accelerate's leaf-level
    offload that weight sits on ``meta`` between calls, so ``input_ids`` lands on
    ``meta`` and the embedding hook raises "Cannot copy out of meta tensor". The
    failing call has already loaded the weight to the GPU before it raises, so
    the very next call sees a real device and succeeds, then resets it to
    ``meta`` in post_forward: a strict fail/succeed alternation, which is exactly
    what 712 errors against 718 generations looked like. Reproduced and fixed on
    CPU with a tiny tied Qwen3ForCausalLM before this went live.

    Pinning only the embedding costs ~0.78 GB (151936 x 2560 bf16) while the 36
    transformer blocks keep streaming. Returns the state-dict key that was pinned.
    """
    from accelerate.hooks import remove_hook_from_module
    from accelerate.utils import set_module_tensor_to_device

    emb = text_encoder.get_input_embeddings()
    key = next(n for n, m in text_encoder.named_modules() if m is emb) + ".weight"
    remove_hook_from_module(emb)
    set_module_tensor_to_device(emb, "weight", dev, value=weights[key])
    if next(text_encoder.parameters()).device.type == "meta":
        raise RuntimeError("input embedding still on meta after pinning")
    return key


def _place_hybrid(pipe: Any, dev: str) -> bool:
    """Keep the transformer and VAE resident; stream only the text encoder.

    Returns True when the hybrid placement is fully in effect. On any failure it
    restores CPU placement and returns False so the caller can fall back to the
    standard offload path — a half-applied placement would strand components on
    the GPU and raise the OOM risk it is meant to avoid.
    """
    moved = []
    try:
        import torch
        from accelerate import cpu_offload

        for name in ("transformer", "vae"):
            component = getattr(pipe, name, None)
            if component is None:
                print(f"hybrid placement: pipeline has no {name}", file=sys.stderr)
                raise AttributeError(name)
            component.to(dev)
            moved.append(component)
        # Declare the resident pair the way diffusers expects: _execution_device
        # skips names in this list and reads the text encoder's accelerate hooks.
        # Without it, a hook-less vae/transformer met first in pipe.components
        # makes it fall through to pipe.device, i.e. the text encoder's device.
        pipe._exclude_from_cpu_offload = ["transformer", "vae"]

        text_encoder = getattr(pipe, "text_encoder", None)
        if text_encoder is None:
            raise AttributeError("text_encoder")
        # Build the CPU weight map ourselves so the pin below can restore from it;
        # the params are already on CPU, so .to("cpu") is a no-op view (no extra RAM).
        weights = {n: p.to("cpu") for n, p in text_encoder.state_dict().items()}
        cpu_offload(text_encoder, execution_device=torch.device(dev), state_dict=weights)
        pinned = _pin_input_embeddings(text_encoder, dev, weights)

        free, total = torch.cuda.mem_get_info()
        print(
            "hybrid placement: transformer+vae resident, text_encoder streamed, "
            f"{pinned} pinned; text_encoder.device={text_encoder.device}; "
            f"vram_used={(total - free) / 1024 ** 3:.1f}GB of "
            f"{total / 1024 ** 3:.1f}GB",
            file=sys.stderr, flush=True,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        print(
            f"hybrid placement failed ({exc}); falling back to CPU offload",
            file=sys.stderr, flush=True,
        )
        for component in moved:
            try:
                component.to("cpu")
            except Exception:  # noqa: BLE001
                pass
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        return False
