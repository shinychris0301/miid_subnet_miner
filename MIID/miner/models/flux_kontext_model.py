#!/usr/bin/env python3
"""FLUX.1 Kontext image variation — pipeline loader and standalone test.

Model: black-forest-labs/FLUX.1-Kontext-dev
Type:  Context-aware text-guided image editing
VRAM:  ~24 GB recommended (uses CPU offload by default on CUDA)

Reusable API (imported by generate_variations.py):
    load_pipeline(device, token)  -> pipeline
    generate(pipe, image, prompt) -> PIL Image

Standalone test:
    python flux_kontext_model.py [path/to/seed_image.png]
"""

import gc
import os
import sys
from typing import Optional

import torch
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"
DEFAULT_STEPS = int(os.environ.get("MIID_INFERENCE_STEPS", "20"))
DEFAULT_GUIDANCE = float(os.environ.get("MIID_GUIDANCE_SCALE", "3.5"))
INTENSITY_GUIDANCE_MULT = {
    "light":  0.85,  # was 0.92 — softer prompt adherence
    "medium": 0.92,  # was 1.00 — identity-safe medium
    "far":    1.00,  # was 1.12 — no far amplification
}
INTENSITY_TO_STRENGTH = {
    "light":  0.18,
    "medium": 0.30,
    "far":    0.42,
}


def _device() -> str:
    explicit = os.environ.get("FLUX_DEVICE", "").strip()
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pipeline(
    device: Optional[str] = None,
    token: Optional[str] = None,
):
    """Load and return a ready-to-use FluxKontextPipeline."""
    from diffusers import FluxKontextPipeline

    dev = device or _device()
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    pipe = FluxKontextPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, token=tok,
    )

    try:
        from ._cuda_place import place_diffusers_pipeline
    except ImportError:
        from _cuda_place import place_diffusers_pipeline

    place_diffusers_pipeline(
        pipe, dev, default_offload_on_cuda=True, prefer_sequential_offload=True,
    )
    if dev == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    return pipe


def generate(
    pipe,
    image: Image.Image,
    prompt: str,
    intensity: str = "medium",
    num_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    strength: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Image.Image:
    """Generate a single variation and return the PIL Image.

    Prefer absolute ``strength`` from ``effective_strength()`` when provided.
    """
    if strength is not None:
        s = float(strength) * float(strength_scale)
    else:
        s = INTENSITY_TO_STRENGTH.get(intensity, 0.30) * float(strength_scale)
    s = max(0.05, min(1.0, s))
    guidance = guidance_scale or DEFAULT_GUIDANCE
    steps = num_steps or DEFAULT_STEPS

    kw = {}
    if width is not None and height is not None:
        kw["width"] = int(width)
        kw["height"] = int(height)
    else:
        _h = os.environ.get("MIID_KONTEXT_HEIGHT", "").strip()
        _w = os.environ.get("MIID_KONTEXT_WIDTH", "").strip()
        if _h.isdigit() and _w.isdigit():
            kw["height"], kw["width"] = int(_h), int(_w)

    # FluxKontextPipeline takes no `strength`; passing it raises TypeError and
    # kills the variation. Only send it to a pipeline that actually accepts it.
    import inspect

    if "strength" in inspect.signature(pipe.__call__).parameters:
        kw["strength"] = s

    out = pipe(
        prompt=prompt,
        image=image,
        num_inference_steps=steps,
        guidance_scale=guidance,
        **kw,
    )
    return out.images[0]


# ── Testing ──────────────────────────────────────────────────────────────────

TEST_PROMPT = (
    "Same exact person as the reference photo. Same face geometry, age, gender, hairline. "
    "VERY SUBTLE edit: change ONLY the background. Do not redraw the person or face. "
    "Same exact person as the reference photo. Same face geometry. Identity first."
)


def main() -> None:
    """Run a test generation.

    Usage: python flux_kontext_model.py [path/to/seed_image.png]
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
    out_path = os.path.join(out_dir, "flux_kontext_test.png")

    base = Image.open(seed_path).convert("RGB")
    pipe = load_pipeline(token=token)
    result = generate(pipe, base, TEST_PROMPT)
    result.save(out_path)
    print(out_path)


if __name__ == "__main__":
    main()
