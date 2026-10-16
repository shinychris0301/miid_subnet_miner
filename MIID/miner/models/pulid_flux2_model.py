#!/usr/bin/env python3
"""FLUX.2 Klein (PuLID-FLUX2 compatible) image variation — pipeline loader and standalone test.

Model: black-forest-labs/FLUX.2-klein-4B
Type:  Image-conditioned generation via FLUX.2 Klein
VRAM:  ~8-16 GB recommended
Note:  PuLID-FLUX2 adapter weights (Fayens/Pulid-Flux2) can be loaded on top
       of this pipeline for stronger identity preservation.  Currently uses the
       base FLUX.2 Klein path.

Reusable API (imported by generate_variations.py):
    load_pipeline(device, token)  -> pipeline
    generate(pipe, image, prompt) -> PIL Image

Standalone test:
    python pulid_flux2_model.py [path/to/seed_image.png]
"""

import os
import sys
import time
from typing import Optional

import torch
from PIL import Image


MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_STEPS = int(os.environ.get("MIID_INFERENCE_STEPS", "20"))
DEFAULT_GUIDANCE = float(os.environ.get("MIID_GUIDANCE_SCALE", "3.5"))
# Intensity mult only used when caller does NOT pass an absolute guidance_scale.
# Prefer generate_variations.effective_strength → guidance mapping at the caller.
INTENSITY_GUIDANCE_MULT = {
    "light":  0.60,   # aligns with INTENSITY_TO_STRENGTH 0.18/0.30
    "medium": 1.00,
    "far":    1.40,   # aligns with 0.42/0.30
}


def _resolve_intensity_mult(intensity: str) -> float:
    """Map intensity (including combined `medium+far`) to a guidance multiplier."""
    parts = [p.strip() for p in str(intensity).split("+") if p.strip()]
    if not parts:
        return INTENSITY_GUIDANCE_MULT.get("medium", 1.0)
    vals = [INTENSITY_GUIDANCE_MULT.get(p, 1.0) for p in parts]
    return sum(vals) / len(vals)


def _device() -> str:
    explicit = os.environ.get("FLUX_DEVICE", "").strip()
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype(dev: str) -> torch.dtype:
    if dev.startswith("cuda"):
        return torch.bfloat16
    if dev == "mps":
        return torch.float16
    return torch.float32


def load_pipeline(
    device: Optional[str] = None,
    token: Optional[str] = None,
):
    """Load and return a ready-to-use Flux2KleinPipeline."""
    from diffusers import Flux2KleinPipeline

    dev = device or _device()
    dtype = _dtype(dev)
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    pipe = Flux2KleinPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, token=tok, low_cpu_mem_usage=True,
    )

    try:
        from ._cuda_place import place_diffusers_pipeline
    except ImportError:
        from _cuda_place import place_diffusers_pipeline

    place_diffusers_pipeline(
        pipe, dev,
        default_offload_on_cuda=True,
        prefer_sequential_offload=True,
    )
    return pipe


def generate(
    pipe,
    image: Image.Image,
    prompt: str,
    intensity: str = "medium",
    num_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    id_weight: Optional[float] = None,
    **_kwargs,
) -> Image.Image:
    """Generate a single variation and return the PIL Image.

    IMPORTANT: Do not stretch the seed. Prefer omitting width/height so the
    pipe derives size from the (already letterboxed) condition image. If
    width/height are passed they must equal ``image.size`` exactly.

    ``id_weight`` is accepted for API compatibility with true PuLID; FLUX.2
    Klein has no FaceID adapter, so it is ignored (identity comes from soft
    edits + prompts + letterbox I/O).
    """
    if guidance_scale is not None:
        guidance = float(guidance_scale)
    else:
        guidance = DEFAULT_GUIDANCE * _resolve_intensity_mult(intensity)
    steps = num_steps or DEFAULT_STEPS
    kw = {}
    if width is not None and height is not None:
        if (int(width), int(height)) != image.size:
            raise ValueError(
                f"Refusing mismatched size that would stretch: "
                f"image={image.size} width/height=({width},{height})"
            )
        kw["width"] = int(width)
        kw["height"] = int(height)
    # ── Timing instrumentation (2026-09-23, measurement only) ───────────────
    # A candidate costs a flat ~30s for every variation type, and generation is
    # ~94% of a request's wall time, so the 30s is the only thing worth cutting.
    # Splitting it needs no behaviour change: callback_on_step_end fires between
    # denoising steps, so the time before the first callback is prompt/image
    # encoding, the gaps are the steps, and the time after the last one is VAE
    # decode. If the installed pipeline rejects the kwarg we fall back silently.
    marks: list = []

    def _mark(_pipe, _i, _t, cb_kwargs):
        marks.append(time.monotonic())
        return cb_kwargs

    t_start = time.monotonic()
    try:
        out = pipe(
            prompt=prompt,
            image=[image],
            num_inference_steps=steps,
            guidance_scale=guidance,
            callback_on_step_end=_mark,
            **kw,
        )
    except TypeError:
        marks = []
        out = pipe(
            prompt=prompt,
            image=[image],
            num_inference_steps=steps,
            guidance_scale=guidance,
            **kw,
        )
    total = time.monotonic() - t_start
    try:
        if len(marks) >= 2:
            encode = marks[0] - t_start
            decode = (t_start + total) - marks[-1]
            step_mean = (marks[-1] - marks[0]) / (len(marks) - 1)
            print(
                f"Flux2Timing | total={total:.1f}s encode={encode:.1f}s "
                f"steps={len(marks)} step_mean={step_mean:.2f}s "
                f"denoise={marks[-1] - marks[0]:.1f}s decode={decode:.1f}s "
                f"size={image.size[0]}x{image.size[1]}",
                flush=True,
            )
        else:
            print(
                f"Flux2Timing | total={total:.1f}s (no step callbacks) "
                f"size={image.size[0]}x{image.size[1]}",
                flush=True,
            )
    except Exception:  # noqa: BLE001 - instrumentation must never break a generation
        pass
    return out.images[0]


# ── Testing ──────────────────────────────────────────────────────────────────

TEST_PROMPT = (
    "Same exact person as the reference photo. Same face geometry, age, gender, hairline. "
    "VERY SUBTLE edit: change ONLY the background. Do not redraw the person or face. "
    "Same exact person as the reference photo. Same face geometry. Identity first."
)


def main() -> None:
    """Run a test generation.

    Usage: python pulid_flux2_model.py [path/to/seed_image.png]
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN or HUGGINGFACE_TOKEN for Hugging Face model access.")

    seed_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "seed_images", "475c5c38e38b_m_doc.png",
    )

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "pulid_flux2_test.png")

    base = Image.open(seed_path).convert("RGB")
    pipe = load_pipeline(token=token)
    result = generate(pipe, base, TEST_PROMPT)
    result.save(out_path)
    print(out_path)


if __name__ == "__main__":
    main()
