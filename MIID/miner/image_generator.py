# MIID/miner/image_generator.py
#
# Phase 4: Image variation generator for miners.
# Uses model-based generation from generate_variations.py.
# See MIID.miner.generate_variations module docstring for setup.

import base64
import hashlib
import io
import bittensor as bt
from typing import List, Dict, Optional
from PIL import Image

from MIID.miner.generate_variations import generate_variations as generate_variations_backend
from MIID.miner.generate_variations import generate_single_variation as generate_single_variation_backend
from MIID.miner.generate_variations import get_selected_model_info
from MIID.miner.generate_variations import (
    has_expression,
    is_easy_variation,
    is_pure_background,
)
from MIID.miner.ada_face_compare import (
    validate_single_variation,
    score_face_similarity,
    score_face_geometry,
    geometry_gates_pass,
    FACE_ASPECT_DELTA_MAX,
    FACE_WIDTH_DELTA_MAX,
    FACE_HEIGHT_DELTA_MAX,
    FACE_SIZE_DELTA_MAX,
)


_HEADSCARF_QA = None
_HEADSCARF_QA_UNAVAILABLE = False


def confirm_requested_headscarf(candidate: Image.Image, parsed: Dict) -> Dict:
    """Positive-only evidence for the scoped outdoor headscarf pixel-QA miss.

    Unknown is not absence. Never downloads, uses CUDA, or changes torch threads.
    This is an object-category check, not a classifier of the person's beliefs.
    """
    global _HEADSCARF_QA, _HEADSCARF_QA_UNAVAILABLE
    from MIID.miner.generate_variations import _exact_accessory_prompt

    if (str(parsed.get("type", "")).strip().lower() != "background_out"
            or parsed.get("accessory_key") != "religious_head_covering"
            or "requested modest headscarf/hijab" not in _exact_accessory_prompt(parsed)):
        return {"confirmed": False, "reason": "out_of_scope"}
    if _HEADSCARF_QA_UNAVAILABLE:
        return {"confirmed": False, "reason": "unavailable"}
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if _HEADSCARF_QA is None:
            from pathlib import Path
            available_kib = next(int(line.split()[1]) for line in
                                 Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemAvailable:"))
            if available_kib < 2 * 1024 ** 2:
                return {"confirmed": False, "reason": "low_memory"}
            model_id = "openai/clip-vit-base-patch32"
            revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
            processor = CLIPProcessor.from_pretrained(model_id, revision=revision, local_files_only=True)
            model = CLIPModel.from_pretrained(model_id, revision=revision, local_files_only=True).eval().to("cpu")
            _HEADSCARF_QA = (processor, model)
        processor, model = _HEADSCARF_QA
        labels = ("headscarf", "turban", "skullcap", "knit_hat", "brim_hat",
                  "baseball_cap", "bandana", "headphones", "none")
        texts = (
            "a portrait of a person wearing a draped headscarf around the hair and neck, with the face visible",
            "a portrait of a person wearing a wrapped fabric turban on the head",
            "a portrait of a person wearing a small brimless skullcap or prayer cap on the head",
            "a portrait of a person wearing a knitted winter beanie hat",
            "a portrait of a person wearing a fedora or wide brim sun hat",
            "a portrait of a person wearing a baseball cap with a front visor",
            "a portrait of a person wearing a tied patterned bandana on the head",
            "a portrait of a person wearing over-ear headphones",
            "a portrait of a bareheaded person with uncovered hair and ears",
        )
        image = candidate.convert("RGB")
        w, h = image.size
        head = image.crop((int(w * .1), 0, int(w * .9), int(h * .8)))
        inputs = processor(text=list(texts), images=head, return_tensors="pt", padding=True)
        with torch.inference_mode():
            scores = model(**inputs).logits_per_image[0]
        if not bool(torch.isfinite(scores).all()):
            return {"confirmed": False, "reason": "nonfinite"}
        values, indices = scores.topk(2)
        margin = float(values[0] - values[1])
        winner = labels[int(indices[0])]
        return {"confirmed": winner == "headscarf" and margin >= 2.0,
                "reason": "measured", "winner": winner, "margin": margin}
    except Exception as exc:
        _HEADSCARF_QA_UNAVAILABLE = True
        return {"confirmed": False, "reason": type(exc).__name__}


def decode_base_image(base64_image: str) -> Image.Image:
    """Decode a Base64 encoded image to a PIL Image.

    Applies EXIF orientation and converts to RGB. Never resizes/stretches.
    """
    from PIL import ImageOps

    image_bytes = base64.b64decode(base64_image)
    img = Image.open(io.BytesIO(image_bytes))
    img.load()  # ensure fully decoded before stream closes
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def encode_image_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
    """Encode a PIL Image to bytes.

    Args:
        image: PIL Image object
        format: Image format (PNG, JPEG, etc.)

    Returns:
        Image as bytes
    """
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def calculate_image_hash(image_bytes: bytes) -> str:
    """Calculate SHA256 hash of image bytes.

    Args:
        image_bytes: Raw image bytes

    Returns:
        SHA256 hash as hex string
    """
    return hashlib.sha256(image_bytes).hexdigest()


def score_background_scene_change(
    base_image: Image.Image,
    candidate: Image.Image,
) -> Dict[str, float]:
    """Measure whether the backdrop became a different structured scene.

    A colour cast can have a large pixel delta while retaining the seed's exact
    background geometry. This gate therefore requires both colour replacement
    and new edge structure in an outer-frame mask that avoids most of the face.
    The requested indoor/outdoor direction remains enforced by the prompt.
    """
    import numpy as np

    size = (256, 256)
    original = np.asarray(
        base_image.convert("RGB").resize(size, Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    changed = np.asarray(
        candidate.convert("RGB").resize(size, Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    height, width = original.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    background_mask = (
        (xx < width * 0.24)
        | (xx >= width * 0.76)
        | (yy < height * 0.18)
        | (yy >= height * 0.84)
    )

    pixel_delta = float(
        np.abs(original - changed).mean(axis=2)[background_mask].mean() / 255.0
    )

    def _edge_strength(rgb):
        gray = (
            rgb[..., 0] * 0.299
            + rgb[..., 1] * 0.587
            + rgb[..., 2] * 0.114
        )
        grad_y, grad_x = np.gradient(gray)
        return np.hypot(grad_x, grad_y) / 255.0

    original_edges = _edge_strength(original)
    changed_edges = _edge_strength(changed)
    edge_delta = float(
        np.abs(original_edges - changed_edges)[background_mask].mean()
    )
    candidate_structure = float(changed_edges[background_mask].mean())
    scene_score = float(
        np.clip(
            0.55 * (pixel_delta / 0.24)
            + 0.30 * (edge_delta / 0.055)
            + 0.15 * (candidate_structure / 0.045),
            0.0,
            1.0,
        )
    )
    return {
        "scene_score": scene_score,
        "pixel_delta": pixel_delta,
        "edge_delta": edge_delta,
        "candidate_structure": candidate_structure,
    }


def generate_variations(
    base_image: Image.Image,
    variation_requests: List,
    seed_filename: Optional[str] = None,
) -> List[Dict]:
    """Generate image variations from a base image (see generate_variations.py).

    Flow: validator sends image_request with variation_requests (each has type + intensity)
    -> miner passes base_image + variation_requests here -> selected model gets base image and
    the correct prompt per request (type + intensity from IMAGE_VARIATION_PROMPTS)
    -> one variation image per request. We add image_bytes and image_hash for S3/submission.

    Args:
        base_image: PIL Image of the base face (decoded from image_request.base_image).
        variation_requests: List of validator variation requests; each has .type and .intensity
            (e.g. protocol.VariationRequest, or dict with "type"/"intensity").
            Order is preserved: first request -> first result.
        seed_filename: Optional seed filename for ``_m_`` / ``_f_`` gender hints.

    Returns:
        List of dicts, each containing:
            - image: PIL Image object
            - variation_type: str - which type this is (matches request order)
            - image_bytes: bytes - raw image data
            - image_hash: str - SHA256 hash for verification
    """
    if not variation_requests:
        return []

    model_info = get_selected_model_info()
    bt.logging.info(
        f"Using model: {model_info['key']} ({model_info['model_id']}, "
        f"{model_info['params']})"
    )

    raw_results = generate_variations_backend(
        base_image,
        variation_requests,
        model_key=model_info["key"],
        seed_filename=seed_filename,
    )

    variations = []
    for item in raw_results:
        variation_image = item["image"]
        var_type = item["variation_type"]
        image_bytes = encode_image_to_bytes(variation_image)
        image_hash = calculate_image_hash(image_bytes)

        variations.append({
            "image": variation_image,
            "variation_type": var_type,
            "image_bytes": image_bytes,
            "image_hash": image_hash,
            "intensity": item.get("intensity"),
            "raw_intensity": item.get("raw_intensity", item.get("intensity")),
            "resolved_intensity": item.get("resolved_intensity", item.get("intensity")),
            "strength_scale": item.get("strength_scale", 1.0),
            "effective_strength": item.get("effective_strength"),
        })

        bt.logging.debug(
            f"Generated {var_type} variation, hash: {image_hash[:16]}..."
        )

    bt.logging.info(f"Generated {len(variations)} variations")
    return variations


def validate_face_variation(
    variation: Dict,
    base_image: Image.Image,
    min_similarity: float = 0.8
) -> bool:
    """Validate that a variation maintains face identity using AdaFace.

    Args:
        variation: Variation dict from generate_variations (must have "image" key).
        base_image: Original base image (PIL Image).
        min_similarity: Minimum AdaFace cosine similarity threshold (default 0.8).

    Returns:
        True if variation maintains face identity, False otherwise.
    """
    return validate_single_variation(
        base_image,
        variation["image"],
        min_similarity=min_similarity,
    )


def score_face_variation(
    variation: Dict,
    base_image: Image.Image,
) -> Optional[float]:
    """Return AdaFace cosine similarity for a variation, or None on failure."""
    return score_face_similarity(base_image, variation["image"])


def score_variation_geometry(
    variation: Dict,
    base_image: Image.Image,
) -> Dict:
    """Return face aspect geometry metrics for seed vs variation."""
    return score_face_geometry(base_image, variation["image"])


def _log_pose_expression_replay(base_image, variation_request, **generation):
    """Record PE/LE/LP/BG-out inputs without changing RNG state or submission fields.

    The existing end-of-request image archive supplies the seed; its pixel hash
    links it to this record without logging images, wallets, or access tokens.
    A cold CUDA context is deliberately not initialized just for diagnostics.
    """
    replay_tag = "Phase4PEReplay"
    try:
        request = {
            key: (variation_request.get(key, "") if isinstance(variation_request, dict)
                  else getattr(variation_request, key, ""))
            for key in ("type", "intensity", "description", "detail")
        }
        components = {part.strip().lower() for part in str(request["type"]).split("+")}
        if components == {"lighting_edit", "expression_edit"}:
            replay_tag = "Phase4LEReplay"
        elif components == {"lighting_edit", "pose_edit"}:
            replay_tag = "Phase4LPReplay"
        elif components == {"background_out"}:
            replay_tag = "Phase4BGOutReplay"
        elif components != {"pose_edit", "expression_edit"}:
            return
        import json
        import random
        import numpy as np
        import torch

        numpy_state = np.random.get_state()
        cuda_initialized = torch.cuda.is_initialized()
        record = {
            "request": request,
            "generation": generation,
            "seed_wh": list(base_image.size),
            "seed_pixel_sha256": hashlib.sha256(base_image.convert("RGB").tobytes()).hexdigest(),
            "rng_python": random.getstate(),
            "rng_numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "rng_torch_cpu_hex": torch.get_rng_state().numpy().tobytes().hex(),
            "cuda_initialized": cuda_initialized,
            "rng_torch_cuda_hex": [state.cpu().numpy().tobytes().hex()
                                   for state in torch.cuda.get_rng_state_all()]
                                  if cuda_initialized else None,
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
        }
        # One record per existing matched attempt, no new retries or PNG encoding.
        bt.logging.info(replay_tag + " | " + json.dumps(record, separators=(",", ":")))
    except Exception as exc:
        # Diagnostics must never turn a generation/submission into a lost slot.
        bt.logging.warning(f"{replay_tag} unavailable: {type(exc).__name__}")


def generate_one_variation(
    base_image: Image.Image,
    variation_request,
    *,
    seed_filename: Optional[str] = None,
    strength_scale: Optional[float] = None,
    identity_boost: bool = True,  # identity-first by default
    geometry_lock: bool = False,
    sequential_combo: Optional[bool] = None,  # None → follow MIID_SEQUENTIAL_COMBO
    edit_method: Optional[str] = None,
    challenge_id: Optional[str] = None,
    edit_boost: int = 0,
    pe_identity_reference: bool = False,
) -> Dict:
    """Generate a single variation (for per-request Phase 4 loop) with bytes/hash.

    ``edit_method`` forwarded to generate_single_variation (auto/composite/pasteback/…).
    """
    from MIID.miner.generate_variations import initial_retry_scale, _get_type_and_intensity

    model_info = get_selected_model_info()
    if not getattr(generate_one_variation, "_logged_model", False):
        bt.logging.info(
            f"Using model: {model_info['key']} ({model_info['model_id']}, "
            f"{model_info['params']})"
        )
        generate_one_variation._logged_model = True  # type: ignore[attr-defined]
    if strength_scale is None:
        var_type, _, _ = _get_type_and_intensity(variation_request)
        strength_scale = initial_retry_scale(var_type)
    _log_pose_expression_replay(
        base_image, variation_request, model_key=model_info["key"],
        seed_filename=seed_filename, strength_scale=float(strength_scale),
        identity_boost=identity_boost, geometry_lock=geometry_lock,
        sequential_combo=sequential_combo, edit_method=edit_method,
        challenge_id=challenge_id, edit_boost=edit_boost,
        pe_identity_reference=pe_identity_reference,
    )
    # Prefer env-driven sequential for "+" types when caller leaves it unset.
    item = generate_single_variation_backend(
        base_image,
        variation_request,
        model_key=model_info["key"],
        seed_filename=seed_filename,
        strength_scale=float(strength_scale),
        identity_boost=identity_boost,
        geometry_lock=geometry_lock,
        sequential_combo=sequential_combo,
        edit_method=edit_method,
        challenge_id=challenge_id,
        edit_boost=edit_boost,
        pe_identity_reference=pe_identity_reference,
    )
    image_bytes = encode_image_to_bytes(item["image"])
    return {
        "image": item["image"],
        "variation_type": item["variation_type"],
        "image_bytes": image_bytes,
        "image_hash": calculate_image_hash(image_bytes),
        "intensity": item.get("intensity"),
        "raw_intensity": item.get("raw_intensity", item.get("intensity")),
        "resolved_intensity": item.get("resolved_intensity", item.get("intensity")),
        "strength_scale": item.get("strength_scale", strength_scale),
        "effective_strength": item.get("effective_strength"),
        "subject_gender": item.get("subject_gender"),
        "sequential_combo": item.get("sequential_combo", False),
        "id_weight": item.get("id_weight"),
        "edit_method": item.get("edit_method"),
        "accessory_key": item.get("accessory_key"),
        "accessory_prompt": item.get("accessory_prompt"),
        "env": item.get("env"),
        "screen_replay": item.get("screen_replay"),  # composer device/cues for Phase4ScreenPL
    }



def regenerate_variation(
    base_image: Image.Image,
    variation_request,
    *,
    seed_filename: Optional[str] = None,
    strength_scale: float = 1.0,
    identity_boost: bool = True,  # identity-first on retries
    geometry_lock: bool = False,
    sequential_combo: Optional[bool] = None,
    edit_method: Optional[str] = None,
    challenge_id: Optional[str] = None,
    edit_boost: int = 0,
    pe_identity_reference: bool = False,
) -> Dict:
    """Regenerate one variation (for AdaFace / geometry retries) and attach bytes/hash."""
    return generate_one_variation(
        base_image,
        variation_request,
        seed_filename=seed_filename,
        strength_scale=strength_scale,
        identity_boost=identity_boost,
        geometry_lock=geometry_lock,
        sequential_combo=sequential_combo,
        edit_method=edit_method,
        challenge_id=challenge_id,
        edit_boost=edit_boost,
        pe_identity_reference=pe_identity_reference,
    )
