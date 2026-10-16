#!/usr/bin/env python3
"""
Face identity comparison using AdaFace.

This module is used by the miner to validate that generated image variations
preserve the identity of the original face. It loads a pretrained AdaFace model
(ir_50 on MS1MV2), extracts normalized face embeddings via MTCNN alignment,
and compares embeddings using cosine similarity. A variation is considered
identity-preserving if similarity is at or above the threshold (default 0.7).

  - validate_single_variation(base_image, variation_image, model=None, min_similarity=0.8, device='cpu') -> bool
  - compare_faces(original_image_path, variation_image_paths, model=None, device='cpu') -> dict

Prerequisites:
  1. Clone the AdaFace repository:
     git clone https://github.com/mk-minchul/AdaFace.git MIID/miner/AdaFace

  2. Install dependencies (if not already installed):
     pip install -r requirements-miner.txt
     (includes opencv-python and pytorch-lightning for loading .ckpt checkpoints)

  3. Download a pretrained AdaFace model from:
     https://github.com/mk-minchul/AdaFace#pretrained-models
     Recommended: ir_50 model trained on MS1MV2

  4. Place the model file at:
     MIID/miner/AdaFace/pretrained/adaface_ir50_ms1mv2.ckpt
"""

import os
import re
import sys
import tempfile
import types
from functools import lru_cache
from threading import Lock
import torch
import numpy as np
from PIL import Image

# Check for required dependencies
import cv2

# Add AdaFace to path (relative to this file)
_this_dir = os.path.dirname(os.path.abspath(__file__))
ADA_FACE_PATH = os.path.join(_this_dir, "AdaFace")


def _cuda_works() -> bool:
    """True only if a tiny CUDA tensor can be created (driver matches PyTorch CUDA)."""
    if not torch.cuda.is_available():
        return False
    try:
        torch.zeros(1, device="cuda:0")
        return True
    except RuntimeError:
        return False


def _resolve_mtcnn_device() -> str:
    """
    Device string for AdaFace MTCNN. Respects ADA_FACE_DEVICE, then FLUX_DEVICE, else auto.

    ``torch.cuda.is_available()`` alone is insufficient: an outdated NVIDIA driver can
    still report available CUDA but fail on first use (matches your traceback).
    """
    override = os.environ.get("ADA_FACE_DEVICE", "").strip()
    if not override:
        override = os.environ.get("FLUX_DEVICE", "").strip()

    want_cuda = False
    if override:
        o = override.lower()
        if o == "cpu":
            return "cpu"
        if o.startswith("cuda"):
            want_cuda = True
        elif o == "mps":
            return "cpu"
        else:
            want_cuda = _cuda_works()
    else:
        want_cuda = True

    if want_cuda and _cuda_works():
        return "cuda:0"
    return "cpu"


def _load_face_alignment_align():
    """
    AdaFace's ``face_alignment/align.py`` instantiates MTCNN on ``cuda:0`` at import time,
    before we can patch it. Load that module from source with the correct device string.
    """
    align_path = os.path.join(ADA_FACE_PATH, "face_alignment", "align.py")
    if not os.path.isfile(align_path):
        raise ImportError(f"Missing {align_path}")

    with open(align_path, "r", encoding="utf-8") as f:
        src = f.read()

    dev = _resolve_mtcnn_device()
    old = "mtcnn_model = mtcnn.MTCNN(device='cuda:0', crop_size=(112, 112))"
    new = f"mtcnn_model = mtcnn.MTCNN(device={repr(dev)}, crop_size=(112, 112))"
    if old in src:
        src = src.replace(old, new)
    else:
        src, n = re.subn(
            r"mtcnn_model\s*=\s*mtcnn\.MTCNN\s*\(\s*device\s*=\s*['\"]cuda:0['\"]\s*,\s*crop_size\s*=\s*\(\s*112\s*,\s*112\s*\)\s*\)",
            f"mtcnn_model = mtcnn.MTCNN(device={repr(dev)}, crop_size=(112, 112))",
            src,
            count=1,
        )
        if n != 1:
            raise ImportError(
                "Could not patch AdaFace face_alignment/align.py for MTCNN device; "
                "expected the upstream line with device='cuda:0'."
            )

    if "face_alignment" not in sys.modules:
        fa_pkg = types.ModuleType("face_alignment")
        fa_pkg.__path__ = [os.path.join(ADA_FACE_PATH, "face_alignment")]
        sys.modules["face_alignment"] = fa_pkg

    align_mod = types.ModuleType("face_alignment.align")
    align_mod.__file__ = align_path
    align_mod.__package__ = "face_alignment"
    align_mod.__loader__ = None
    sys.modules["face_alignment.align"] = align_mod
    exec(compile(src, align_path, "exec"), align_mod.__dict__)
    return align_mod


if os.path.isdir(ADA_FACE_PATH):
    sys.path.insert(0, ADA_FACE_PATH)

try:
    align = _load_face_alignment_align()
    from face_alignment import mtcnn
    from inference import load_pretrained_model, to_input

except ImportError as e:
    raise ImportError(
        f"AdaFace modules could not be imported: {e}. "
        f"Ensure AdaFace is cloned at {ADA_FACE_PATH}. See module docstring for setup."
    ) from e


def load_adaface_model(architecture='ir_50', model_path=None, device='cpu'):
    """
    Load AdaFace model for face recognition.
    
    Args:
        architecture: Model architecture ('ir_50', 'ir_101', etc.)
        model_path: Optional path to pretrained model. If None, uses default from inference.py
        device: Device to load model on ('cpu' or 'cuda')
    
    Returns:
        Loaded AdaFace model
    """
    import inference
    
    # Set default model path to absolute path if not provided
    if model_path is None:
        model_path = os.path.join(ADA_FACE_PATH, "pretrained", "adaface_ir50_ms1mv2.ckpt")
    
    # Convert to absolute path if it's relative
    if not os.path.isabs(model_path):
        model_path = os.path.join(ADA_FACE_PATH, model_path)
    
    # Update the model path in inference module
    inference.adaface_models[architecture] = model_path
    
    # Verify file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Please download it from: https://drive.google.com/file/d/1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI/view?usp=sharing"
        )
    
    print(f"Loading AdaFace model: {architecture}")
    print(f"Model path: {model_path}")
    
    # Temporarily override torch.load to use CPU map_location and weights_only=False
    import torch
    original_load = torch.load
    
    def cpu_load(*args, **kwargs):
        if 'map_location' not in kwargs:
            kwargs['map_location'] = 'cpu'
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False  # Required for PyTorch 2.6+ with checkpoint files
        return original_load(*args, **kwargs)
    
    # Monkey patch torch.load for this call
    torch.load = cpu_load
    
    try:
        model = load_pretrained_model(architecture)
    finally:
        # Restore original torch.load
        torch.load = original_load
    
    model.eval()
    
    # Move model to device
    if device == "cuda" and _cuda_works():
        model = model.cuda()
    
    print("✓ Model loaded successfully")
    return model


def extract_face_embedding(model, image_path, device='cpu'):
    """
    Extract face embedding from an image using AdaFace.
    
    Args:
        model: AdaFace model
        image_path: Path to image file
        device: Device to run inference on ('cpu' or 'cuda')
    
    Returns:
        Face embedding tensor (normalized) or None if face detection fails
    """
    try:
        # Align face using MTCNN
        aligned_rgb_img = align.get_aligned_face(image_path)
        
        if aligned_rgb_img is None:
            print(f"⚠ Warning: Face detection failed for {image_path}")
            return None
        
        # Convert to BGR tensor input (AdaFace expects BGR)
        bgr_input = to_input(aligned_rgb_img)
        
        # Move to device
        if device == "cuda" and _cuda_works():
            bgr_input = bgr_input.cuda()
            model = model.cuda()
        
        # Extract feature embedding
        with torch.no_grad():
            feature, norm = model(bgr_input)
        
        # Normalize feature
        feature = feature / torch.norm(feature, 2, dim=1, keepdim=True)
        
        return feature.cpu()
    
    except Exception as e:
        print(f"✗ Error processing {image_path}: {e}")
        import traceback
        traceback.print_exc()
        return None


def compute_cosine_similarity(embedding1, embedding2):
    """
    Compute cosine similarity between two embeddings.
    
    Args:
        embedding1: First embedding tensor
        embedding2: Second embedding tensor
    
    Returns:
        Cosine similarity score (0-1, where 1 is identical)
    """
    if embedding1 is None or embedding2 is None:
        return None
    
    # Compute cosine similarity
    similarity = torch.mm(embedding1, embedding2.t()).item()
    
    # Clamp to [0, 1] range (though cosine similarity is typically [-1, 1])
    # For face recognition, we usually expect positive similarities
    similarity = max(0.0, similarity)
    
    return similarity


def _path_from_image(img):
    """Return (path, cleanup_path). If img is a path str, return (img, None). If PIL Image, write to temp file and return (path, path)."""
    if isinstance(img, str) and os.path.isfile(img):
        return img, None
    if isinstance(img, Image.Image):
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.save(f.name, format="PNG")
        return f.name, f.name
    raise TypeError("base_image and variation_image must be a file path (str) or PIL Image")


def score_face_similarity(base_image, variation_image, model=None, device='cpu'):
    """Return AdaFace cosine similarity, or None if embedding extraction fails."""
    base_path, cleanup_base = _path_from_image(base_image)
    var_path, cleanup_var = _path_from_image(variation_image)
    try:
        results = compare_faces(base_path, [var_path], model=model, device=device)
        return results.get(var_path)
    finally:
        for path in (cleanup_base, cleanup_var):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass


def validate_single_variation(base_image, variation_image, model=None, min_similarity=0.8, device='cpu'):
    """
    Validate that a single variation image preserves the identity of the base face.
    Used by image_generator.validate_variation and by the miner to filter variations.

    Args:
        base_image: Original face image as file path (str) or PIL Image
        variation_image: Variation image as file path (str) or PIL Image
        model: AdaFace model (if None, will be loaded)
        min_similarity: Minimum cosine similarity to consider identity preserved (default 0.8)
        device: Device to run inference on ('cpu' or 'cuda')

    Returns:
        True if similarity >= min_similarity, False otherwise (or if embedding extraction fails)
    """
    similarity = score_face_similarity(
        base_image, variation_image, model=model, device=device
    )
    if similarity is None:
        return False
    return similarity >= min_similarity


# =============================================================================
# Face geometry / aspect-ratio checks (external grader rejects stretched faces)
# =============================================================================

# Slightly stricter than grader ~0.155 — leave margin. Focus on FACE BBOX, not canvas WxH.
FACE_ASPECT_DELTA_MAX = float(os.environ.get("MIID_FACE_ASPECT_DELTA_MAX", "0.12"))
FACE_WIDTH_DELTA_MAX = float(os.environ.get("MIID_FACE_WIDTH_DELTA_MAX", "0.12"))
FACE_HEIGHT_DELTA_MAX = float(os.environ.get("MIID_FACE_HEIGHT_DELTA_MAX", "0.12"))
FACE_SIZE_DELTA_MAX = float(os.environ.get("MIID_FACE_SIZE_DELTA_MAX", "0.15"))


def _ensure_mtcnn():
    """Return the shared MTCNN model used by AdaFace alignment."""
    if not hasattr(align, "mtcnn_model") or align.mtcnn_model is None:
        align.mtcnn_model = mtcnn.MTCNN(
            device=_resolve_mtcnn_device(),
            crop_size=(112, 112),
        )
    return align.mtcnn_model


def detect_face_bbox(image):
    """Largest face bbox as (x1, y1, x2, y2) or None."""
    if isinstance(image, str):
        img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        raise TypeError("image must be a file path or PIL Image")

    mt = _ensure_mtcnn()
    boxes, _ = mt.detect_faces(
        img, mt.min_face_size, mt.thresholds, mt.nms_thresholds, mt.factor,
    )
    if boxes is None or len(boxes) == 0:
        return None
    boxes = sorted(
        boxes,
        key=lambda b: float(b[2] - b[0]) * float(b[3] - b[1]),
        reverse=True,
    )
    x1, y1, x2, y2 = [float(v) for v in boxes[0][:4]]
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def face_metrics(image):
    """Return dict with face_w, face_h, face_area, face_ratio — or None if no face."""
    box = detect_face_bbox(image)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    w = float(x2 - x1)
    h = float(y2 - y1)
    if w <= 0 or h <= 0:
        return None
    return {
        "face_w": w,
        "face_h": h,
        "face_area": w * h,
        "face_ratio": w / h,
        "bbox": box,
    }


def face_wh_ratio(image):
    """Face width/height ratio of the largest detected face, or None."""
    m = face_metrics(image)
    return None if m is None else m["face_ratio"]


def face_aspect_delta(seed_image, variation_image):
    """Relative face aspect change vs seed.

    delta = abs(var_w/h - seed_w/h) / (seed_w/h)
    Matches grader language: face X% wider/narrower than seed.
    Returns None if either face cannot be detected.
    """
    seed_m = face_metrics(seed_image)
    var_m = face_metrics(variation_image)
    if seed_m is None or var_m is None or seed_m["face_ratio"] <= 1e-6:
        return None
    return abs(var_m["face_ratio"] - seed_m["face_ratio"]) / seed_m["face_ratio"]


def score_face_geometry(seed_image, variation_image):
    """Return face-bbox geometry metrics for gating (not canvas WxH).

    Measures detected face width/height/area/aspect on seed vs variation.
    Detector failure → deltas are None (caller must REJECT, never submit blind).
    """
    if isinstance(seed_image, Image.Image):
        seed_wh = seed_image.size
    elif isinstance(seed_image, str):
        seed_wh = Image.open(seed_image).size
    else:
        seed_wh = None

    if isinstance(variation_image, Image.Image):
        out_wh = variation_image.size
    elif isinstance(variation_image, str):
        out_wh = Image.open(variation_image).size
    else:
        out_wh = None

    seed_m = face_metrics(seed_image)
    var_m = face_metrics(variation_image)

    aspect_delta = width_delta = height_delta = size_delta = None
    if seed_m is not None and var_m is not None:
        if seed_m["face_ratio"] > 1e-6:
            aspect_delta = abs(var_m["face_ratio"] - seed_m["face_ratio"]) / seed_m["face_ratio"]
        if seed_m["face_w"] > 1e-6:
            width_delta = abs(var_m["face_w"] - seed_m["face_w"]) / seed_m["face_w"]
        if seed_m["face_h"] > 1e-6:
            height_delta = abs(var_m["face_h"] - seed_m["face_h"]) / seed_m["face_h"]
        if seed_m["face_area"] > 1e-6:
            size_delta = abs(var_m["face_area"] - seed_m["face_area"]) / seed_m["face_area"]

    return {
        "seed_wh": seed_wh,
        "out_wh": out_wh,
        "seed_face_w": None if seed_m is None else seed_m["face_w"],
        "seed_face_h": None if seed_m is None else seed_m["face_h"],
        "seed_face_area": None if seed_m is None else seed_m["face_area"],
        "seed_face_ratio": None if seed_m is None else seed_m["face_ratio"],
        "var_face_w": None if var_m is None else var_m["face_w"],
        "var_face_h": None if var_m is None else var_m["face_h"],
        "var_face_area": None if var_m is None else var_m["face_area"],
        "var_face_ratio": None if var_m is None else var_m["face_ratio"],
        "face_aspect_delta": aspect_delta,
        "face_width_delta": width_delta,
        "face_height_delta": height_delta,
        "face_size_delta": size_delta,
        "detector_ok": seed_m is not None and var_m is not None,
    }


def geometry_gates_pass(
    geom: dict,
    *,
    max_aspect: float = None,
    max_width: float = None,
    max_height: float = None,
    max_size: float = None,
):
    """Return (ok, gate_label) for FACE BBOX geometry checks.

    Detector failure → REJECT_NO_FACE (do not submit blind).
    Any size/proportion fail → REJECT_GEOMETRY.
    """
    max_aspect = FACE_ASPECT_DELTA_MAX if max_aspect is None else float(max_aspect)
    max_width = FACE_WIDTH_DELTA_MAX if max_width is None else float(max_width)
    max_height = FACE_HEIGHT_DELTA_MAX if max_height is None else float(max_height)
    max_size = FACE_SIZE_DELTA_MAX if max_size is None else float(max_size)

    if not geom.get("detector_ok"):
        return False, "REJECT_NO_FACE"

    aspect = geom.get("face_aspect_delta")
    width = geom.get("face_width_delta")
    height = geom.get("face_height_delta")
    size = geom.get("face_size_delta")
    if aspect is None or width is None or height is None or size is None:
        return False, "REJECT_NO_FACE"

    fails = []
    if width >= max_width:
        fails.append("WIDTH")
    if height >= max_height:
        fails.append("HEIGHT")
    if size >= max_size:
        fails.append("AREA")
    if aspect >= max_aspect:
        fails.append("ASPECT")
    if fails:
        return False, "REJECT_GEOMETRY"
    return True, "GEOM_OK"


def passes_face_aspect(seed_image, variation_image, max_delta=None):
    """True if face aspect delta is under threshold."""
    limit = FACE_ASPECT_DELTA_MAX if max_delta is None else float(max_delta)
    delta = face_aspect_delta(seed_image, variation_image)
    if delta is None:
        return False, None
    return delta < limit, delta


_ADAFACE_CPU_CACHE_LOCK = Lock()


@lru_cache(maxsize=1)
def _cached_cpu_adaface_model(checkpoint_path, checkpoint_stamp):
    # Stamp includes process/file identity: never reuse replaced weights or a
    # parent process's model. Keep only one CPU model; CUDA remains uncached.
    return load_adaface_model(model_path=checkpoint_path, device='cpu')


def compare_faces(original_image_path, variation_image_paths, model=None, device='cpu'):
    """
    Compare original face with variation faces.
    
    Args:
        original_image_path: Path to original face image
        variation_image_paths: List of paths to variation images
        model: AdaFace model (if None, will be loaded)
        device: Device to run inference on
    
    Returns:
        Dictionary mapping variation paths to similarity scores
    """
    # Load model if not provided
    if model is None:
        if device == 'cpu':
            checkpoint_path = os.path.join(ADA_FACE_PATH, 'pretrained', 'adaface_ir50_ms1mv2.ckpt')
            checkpoint_stat = os.stat(checkpoint_path)
            stamp = (os.getpid(), checkpoint_stat.st_ino, checkpoint_stat.st_size, checkpoint_stat.st_mtime_ns)
            # lru_cache alone permits duplicate concurrent cold loads.
            with _ADAFACE_CPU_CACHE_LOCK:
                model = _cached_cpu_adaface_model(checkpoint_path, stamp)
        else:
            model = load_adaface_model(device=device)
        # Initialize MTCNN if not already done
        if not hasattr(align, "mtcnn_model") or align.mtcnn_model is None:
            mtcnn_device = (
                _resolve_mtcnn_device()
                if device == "cuda" and _cuda_works()
                else "cpu"
            )
            align.mtcnn_model = mtcnn.MTCNN(device=mtcnn_device, crop_size=(112, 112))
    
    print(f"\nExtracting embedding from original image: {original_image_path}")
    original_embedding = extract_face_embedding(model, original_image_path, device=device)
    
    if original_embedding is None:
        print("✗ Failed to extract embedding from original image. Cannot proceed.")
        return {}
    
    print("✓ Original embedding extracted")
    
    # Compare with each variation
    results = {}
    
    for var_path in variation_image_paths:
        print(f"\nProcessing variation: {var_path}")
        var_embedding = extract_face_embedding(model, var_path, device=device)
        
        if var_embedding is None:
            print(f"⚠ Skipping {var_path} - face detection failed")
            results[var_path] = None
            continue
        
        similarity = compute_cosine_similarity(original_embedding, var_embedding)
        results[var_path] = similarity
        
        print(f"✓ Similarity score: {similarity:.4f}")
    
    return results
