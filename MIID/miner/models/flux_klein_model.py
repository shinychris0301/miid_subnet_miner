#!/usr/bin/env python3
"""FLUX.2 Klein image variation — pipeline loader and standalone test.

Model: black-forest-labs/FLUX.2-klein-4B
Type:  Image-conditioned generation (img2img)
VRAM:  ~8-16 GB recommended

Reusable API (imported by generate_variations.py):
    load_pipeline(device, token)  -> pipeline
    generate(pipe, image, prompt) -> PIL Image

Standalone test:
    python flux_klein_model.py [path/to/seed_image.png]
"""

import os
import sys
from typing import Optional

import torch
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_STEPS = int(os.environ.get("MIID_INFERENCE_STEPS", "20"))
DEFAULT_GUIDANCE = float(os.environ.get("MIID_GUIDANCE_SCALE", "3.5"))
# Guidance multipliers by intensity. Lower = less prompt push = better AdaFace.
# Previously far=1.12 amplified edits and hurt identity (~0.5–0.6).
INTENSITY_GUIDANCE_MULT = {
    "light":  0.85,  # was 0.92 — softer prompt adherence for light edits
    "medium": 0.92,  # was 1.00 — slightly under baseline to protect identity
    "far":    1.00,  # was 1.12 — remove far boost; still strongest of the three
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

    place_diffusers_pipeline(pipe, dev, default_offload_on_cuda=True)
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
) -> Image.Image:
    """Generate a single variation and return the PIL Image.

    Explicit ``guidance_scale`` is used as-is (caller applied effective_strength).
    """
    if guidance_scale is not None:
        guidance = float(guidance_scale)
    else:
        mult = INTENSITY_GUIDANCE_MULT.get(intensity, 1.0)
        guidance = DEFAULT_GUIDANCE * mult
    steps = num_steps or DEFAULT_STEPS
    kw = {}
    if width is not None and height is not None:
        kw["width"] = int(width)
        kw["height"] = int(height)
    out = pipe(
        prompt=prompt,
        image=[image],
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

    Usage: python flux_klein_model.py [path/to/seed_image.png]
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
    out_path = os.path.join(out_dir, "flux_klein_test.png")

    base = Image.open(seed_path).convert("RGB")
    pipe = load_pipeline(token=token)
    result = generate(pipe, base, TEST_PROMPT)
    result.save(out_path)
    print(out_path)


if __name__ == "__main__":
    main()
