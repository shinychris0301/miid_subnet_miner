# MIID/miner/face_ops.py
#
# Portrait matting, compositing, edit-applied gates, and visual QA.
# Prefer rembg / MODNet when available; fall back to studio-BG chroma matting
# (ID/passport seeds are near-white), never ellipse vignettes for subject alpha.

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

USE_PASTEBACK = os.environ.get("MIID_USE_PASTEBACK", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
ALIGN_FACE = os.environ.get("MIID_ALIGN_FACE", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
COMPOSITE_BACKGROUND = os.environ.get("MIID_COMPOSITE_BACKGROUND", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
MATTING_BACKEND = os.environ.get("MIID_MATTING_BACKEND", "auto").strip().lower()
MATTE_REFINE = os.environ.get("MIID_MATTE_REFINE", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
DECONTAMINATE_FG = os.environ.get("MIID_DECONTAMINATE_FG", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
HARMONIZE = os.environ.get("MIID_HARMONIZE", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
EDIT_APPLIED_GATE = os.environ.get("MIID_EDIT_APPLIED_GATE", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
DEDUPE_VARIATIONS = os.environ.get("MIID_DEDUPE_VARIATIONS", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
QA_METRICS = os.environ.get("MIID_QA_METRICS", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
QA_HALO_MAX = float(os.environ.get("MIID_QA_HALO_MAX", "0.08"))
QA_GHOST_MAX = float(os.environ.get("MIID_QA_GHOST_MAX", "0.18"))
# Face-changing types with AdaFace this high ≈ bit-identical face → no edit.
NO_EDIT_ADAFACE = float(os.environ.get("MIID_NO_EDIT_ADAFACE", "0.999"))
# Normalized nose-vs-eye-mid offset; above this, RGB paste is forbidden.
YAW_PASTE_MAX = float(os.environ.get("MIID_YAW_PASTE_MAX", "0.08"))
SEED_GRAFT_MAX_DYAW = float(os.environ.get("MIID_SEED_GRAFT_MAX_DYAW", "0.12"))
SEED_GRAFT_MAX_RESIDUAL = float(os.environ.get("MIID_SEED_GRAFT_MAX_RESIDUAL", "0.10"))
ALIGN_SCALE_MIN = 0.90
ALIGN_SCALE_MAX = 1.10
ALIGN_MAX_EXPOSED_PX = 2  # never smear a replicated border band into the frame

# Soft floors for edit_applied_score (intensity-scaled in callers).
_EDIT_FLOORS = {
    "pose": {"light": 0.08, "medium": 0.14, "far": 0.22},
    # 2026-10-26: light/medium expression near-copies (edit 0.11-0.29) were
    # graded -0.4/0 by the validator at identity >= 0.81; raised from
    # 0.06/0.12/0.20. First-pass medians were 0.36 light, 0.25 medium, 0.55 far.
    "expression": {"light": 0.10, "medium": 0.18, "far": 0.25},
    "lighting": {"light": 0.05, "medium": 0.10, "far": 0.18},
    # Raised 2026-08-20: validator graded background -0.8 at identity 0.89 —
    # a near-copy SCENE with the face intact. The background metric is mean
    # abs-diff over the non-subject region (x2.2); a global tint or small prop
    # change clears 0.25-0.45 but is not the environment swap the task asks
    # for. A real indoor<->outdoor replacement measures 0.79-1.00 on live
    # accepted submissions, so these floors reject tints while passing swaps.
    "background": {"light": 0.45, "medium": 0.55, "far": 0.65},
}

_REMBG_SESSION = None
_USED_BG_PLATES: Dict[str, Set[int]] = {}  # challenge → plate hashes


def _to_rgb_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _from_rgb_np(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def detect_face(img: Image.Image) -> Dict[str, Any]:
    """Detect largest face → ``{bbox, landmarks5, ok}``."""
    from MIID.miner.ada_face_compare import _ensure_mtcnn

    pil = img.convert("RGB")
    mt = _ensure_mtcnn()
    boxes, lands = mt.detect_faces(
        pil, mt.min_face_size, mt.thresholds, mt.nms_thresholds, mt.factor,
    )
    if boxes is None or len(boxes) == 0:
        return {"bbox": None, "landmarks5": None, "ok": False}

    areas = [(float(b[2] - b[0]) * float(b[3] - b[1]), i) for i, b in enumerate(boxes)]
    _, idx = max(areas)
    b = boxes[idx]
    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if x2 <= x1 or y2 <= y1:
        return {"bbox": None, "landmarks5": None, "ok": False}

    landmarks5 = None
    if lands is not None and len(lands) > idx:
        raw = np.asarray(lands[idx], dtype=np.float64).reshape(-1)
        if raw.size >= 10:
            xs, ys = raw[:5], raw[5:10]
            landmarks5 = np.stack([xs, ys], axis=1)

    return {"bbox": (x1, y1, x2, y2), "landmarks5": landmarks5, "ok": True}


def head_mask(
    img: Image.Image,
    bbox: Tuple[float, float, float, float],
    landmarks5: Optional[np.ndarray] = None,
    *,
    feather_px: int = 28,
    expand: float = 1.35,
) -> np.ndarray:
    """Feathered face-local mask for skin/texture ops only — NOT full-subject compositing."""
    import cv2

    w, h = img.size
    mask = np.zeros((h, w), dtype=np.float32)
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * expand, (y2 - y1) * expand * 1.15
    cy = cy - bh * 0.05
    axes = (max(8, int(bw * 0.52)), max(8, int(bh * 0.52)))
    cv2.ellipse(mask, (int(cx), int(cy)), axes, 0, 0, 360, 1.0, -1)

    if landmarks5 is not None and landmarks5.shape == (5, 2):
        pts = landmarks5.astype(np.float32)
        hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.int32))
        hull_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 255)
        k = max(3, int(min(bw, bh) * 0.28) | 1)
        hull_mask = cv2.dilate(
            hull_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        )
        mask = np.maximum(mask, hull_mask.astype(np.float32) / 255.0)

    f = max(1, int(feather_px)) | 1
    mask = cv2.GaussianBlur(mask, (f, f), 0)
    return np.clip(mask, 0.0, 1.0)


def inner_face_mask(
    img: Image.Image,
    bbox: Tuple[float, float, float, float],
    landmarks5: Optional[np.ndarray] = None,
    *,
    feather_px: int = 16,
) -> np.ndarray:
    """Eyes–nose–mouth only. Excludes forehead, hair, ears, and accessories."""
    import cv2

    w, h = img.size
    mask = np.zeros((h, w), dtype=np.float32)
    if landmarks5 is not None and np.asarray(landmarks5).shape == (5, 2):
        lm = np.asarray(landmarks5, dtype=np.float32)
        eye_m = (lm[0] + lm[1]) * 0.5
        mouth_m = (lm[3] + lm[4]) * 0.5
        cx = float(lm[2][0])
        cy = float((eye_m[1] + mouth_m[1] + lm[2][1]) / 3.0)
        eye_d = float(np.linalg.norm(lm[1] - lm[0]))
        ax = max(8, int(eye_d * 1.05))
        ay = max(8, int(eye_d * 1.35))
        cv2.ellipse(mask, (int(cx), int(cy)), (ax, ay), 0, 0, 360, 1.0, -1)
    else:
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        cx = (x1 + x2) * 0.5
        cy = y1 + bh * 0.58  # shift down off the forehead / covering
        ax = max(8, int(bw * 0.32))
        ay = max(8, int(bh * 0.38))
        cv2.ellipse(mask, (int(cx), int(cy)), (ax, ay), 0, 0, 360, 1.0, -1)

    f = max(1, int(feather_px)) | 1
    mask = cv2.GaussianBlur(mask, (f, f), 0)
    return np.clip(mask, 0.0, 1.0)


# =============================================================================
# Subject matting (real alpha — not ellipses)
# =============================================================================


def _estimate_studio_bg_color(rgb: np.ndarray, border: int = 12) -> np.ndarray:
    """Sample near-white studio BG from image borders (passport/ID seeds)."""
    h, w = rgb.shape[:2]
    b = max(2, min(border, h // 8, w // 8))
    strips = np.concatenate([
        rgb[:b, :, :].reshape(-1, 3),
        rgb[-b:, :, :].reshape(-1, 3),
        rgb[:, :b, :].reshape(-1, 3),
        rgb[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    # Prefer bright pixels (studio).
    lum = strips.astype(np.float32).mean(axis=1)
    bright = strips[lum >= np.percentile(lum, 60)]
    if bright.size == 0:
        bright = strips
    return bright.astype(np.float32).mean(axis=0)


def _studio_chroma_alpha(rgb: np.ndarray, bg_color: np.ndarray) -> np.ndarray:
    """Soft subject alpha via Lab distance to studio background colour."""
    import cv2

    img = rgb.astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(
        bg_color.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB,
    ).astype(np.float32).reshape(3)
    diff = lab - bg_lab
    # Emphasize chroma (a,b) so hair/skin separate from white.
    dist = np.sqrt(
        (diff[..., 0] * 0.35) ** 2
        + (diff[..., 1] * 1.1) ** 2
        + (diff[..., 2] * 1.1) ** 2
    )
    # Soft thresholds — tuned for near-white passport BG.
    lo, hi = 6.0, 28.0
    alpha = np.clip((dist - lo) / max(1e-3, hi - lo), 0.0, 1.0)
    # Morphological clean: fill holes in subject, kill speckles in BG.
    a8 = (alpha * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    a8 = cv2.morphologyEx(a8, cv2.MORPH_CLOSE, k, iterations=2)
    a8 = cv2.morphologyEx(a8, cv2.MORPH_OPEN, k, iterations=1)
    alpha = a8.astype(np.float32) / 255.0
    return alpha


def _rembg_alpha(img: Image.Image) -> Optional[np.ndarray]:
    """Portrait alpha via rembg (u2net_human_seg) when installed."""
    global _REMBG_SESSION
    try:
        from rembg import remove, new_session
    except ImportError:
        return None
    try:
        if _REMBG_SESSION is None:
            # Prefer human-seg model when available.
            try:
                _REMBG_SESSION = new_session("u2net_human_seg")
            except Exception:
                _REMBG_SESSION = new_session("u2net")
            logger.info("rembg session loaded (%s)", getattr(_REMBG_SESSION, "model_name", "?"))
        rgba = remove(
            img.convert("RGB"),
            session=_REMBG_SESSION,
            only_mask=False,
            force_return_bytes=False,
        )
        if isinstance(rgba, bytes):
            from io import BytesIO
            rgba = Image.open(BytesIO(rgba))
        rgba = rgba.convert("RGBA")
        if rgba.size != img.size:
            rgba = rgba.resize(img.size, Image.Resampling.LANCZOS)
        alpha = np.asarray(rgba.split()[-1], dtype=np.float32) / 255.0
        return alpha
    except Exception as e:
        logger.warning("rembg matting failed: %s", e)
        return None


def _refine_alpha(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Trimap + guided smooth of the alpha band (hair strands)."""
    import cv2

    if not MATTE_REFINE:
        return alpha

    a = np.clip(alpha, 0.0, 1.0)
    # Trimap: erode=FG, dilate-erode band=unknown, rest=BG.
    a8 = (a * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.erode(a8, k, iterations=2)
    bg_inv = cv2.erode(255 - a8, k, iterations=2)
    # Soften unknown band with bilateral-ish blur guided by luminance.
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    soft = cv2.bilateralFilter(a8, d=9, sigmaColor=40, sigmaSpace=40)
    soft = soft.astype(np.float32) / 255.0
    # Keep hard FG/BG, blend soft only in the band.
    band = (fg < 200) & (bg_inv < 200)
    out = a.copy()
    out[band] = soft[band]
    out[fg >= 200] = 1.0
    out[bg_inv >= 200] = 0.0
    # Edge feather.
    out = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
    # Protect FG core.
    out = np.maximum(out, (fg.astype(np.float32) / 255.0) * 0.95)
    return np.clip(out, 0.0, 1.0)


def subject_alpha(img: Image.Image) -> np.ndarray:
    """Genuine soft alpha for the whole person (hair, ears, shoulders, clothing).

    Backend via ``MIID_MATTING_BACKEND``: rembg | studio | auto.
    """
    rgb = _to_rgb_np(img)
    backend = MATTING_BACKEND
    alpha = None

    if backend in ("auto", "rembg", "modnet", "u2net"):
        alpha = _rembg_alpha(img)

    if alpha is None:
        # Studio / passport BG chroma — excellent for near-white seeds; no ellipse.
        bg = _estimate_studio_bg_color(rgb)
        alpha = _studio_chroma_alpha(rgb, bg)
        # If face exists, force face bbox interior toward FG so we never cut the face.
        det = detect_face(img)
        if det["ok"]:
            import cv2
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            pad = int(0.08 * max(x2 - x1, y2 - y1))
            h, w = alpha.shape
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
            core = np.zeros_like(alpha)
            cv2.ellipse(
                core,
                ((x1 + x2) // 2, (y1 + y2) // 2),
                (max(4, (x2 - x1) // 2), max(4, (y2 - y1) // 2)),
                0, 0, 360, 1.0, -1,
            )
            alpha = np.maximum(alpha, core * 0.92)
        logger.debug("subject_alpha: using studio chroma matting")
    else:
        logger.debug("subject_alpha: using rembg")

    return _refine_alpha(rgb, alpha)


def decontaminate_foreground(
    rgb: np.ndarray,
    alpha: np.ndarray,
    bg_color: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Recover true FG colour: F = (I - (1-a)*B) / max(a, eps). Kills white fringe."""
    if not DECONTAMINATE_FG:
        return rgb.astype(np.float32)

    img = rgb.astype(np.float32)
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    if bg_color is None:
        bg_color = _estimate_studio_bg_color(rgb)
    B = bg_color.reshape(1, 1, 3).astype(np.float32)
    eps = 0.08
    F = (img - (1.0 - a) * B) / np.maximum(a, eps)
    F = np.clip(F, 0, 255)
    # Only replace in soft edge band; keep solid FG as-is.
    soft = (alpha > 0.02) & (alpha < 0.95)
    out = img.copy()
    soft3 = soft[..., None]
    out = np.where(soft3, F, out)
    # Solid FG stays original.
    out = np.where(a >= 0.95, img, out)
    return out


def harmonize_subject(
    subject_rgb: np.ndarray,
    alpha: np.ndarray,
    background_rgb: np.ndarray,
) -> np.ndarray:
    """Match subject colour temp / luminance to the new plate (LAB mean-std)."""
    import cv2

    if not HARMONIZE:
        return subject_rgb.astype(np.float32)

    sub = subject_rgb.astype(np.uint8)
    bg = background_rgb.astype(np.uint8)
    if sub.shape[:2] != bg.shape[:2]:
        bg = cv2.resize(bg, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_LINEAR)

    sub_lab = cv2.cvtColor(sub, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = alpha > 0.5
    # Sample plate near subject for local lighting (dilated ring).
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dil = cv2.dilate((alpha > 0.3).astype(np.uint8), k)
    ring = (dil > 0) & (alpha < 0.2)
    if int(ring.sum()) < 64:
        ring = alpha < 0.15  # fall back to any BG pixel

    # Statistics are sampled on the solid interior, but the correction is applied
    # with the CONTINUOUS alpha. A binary `np.where(alpha > 0.5, ...)` switches the
    # colour transfer on across one pixel, which is exactly the visible tone step
    # between the forehead/edge region and the centre of the face.
    w = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    out = sub_lab.copy()
    for c in range(3):
        sc = sub_lab[..., c][m]
        bc = bg_lab[..., c][ring]
        if sc.size < 16 or bc.size < 16:
            continue
        sm, ss = float(sc.mean()), float(sc.std()) + 1e-6
        bm, bs = float(bc.mean()), float(bc.std()) + 1e-6
        # Mild transfer — preserve identity (don't crush contrast).
        mix = 0.45 if c == 0 else 0.55  # softer on L*
        transferred = (sub_lab[..., c] - sm) * ((1 - mix) + mix * (bs / ss)) + (
            (1 - mix) * sm + mix * bm
        )
        out[..., c] = (1.0 - w) * sub_lab[..., c] + w * transferred

    # Mild directional shade from plate brightness gradient.
    gray = bg_lab[..., 0]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    shade = 1.0 + 0.08 * np.clip(gx / (np.abs(gx).mean() + 1e-3), -1, 1)
    shaded = np.clip(out[..., 0] * shade, 0, 255)
    out[..., 0] = (1.0 - w) * out[..., 0] + w * shaded

    rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float32)


def composite_subject_on_background(
    subject_img: Image.Image,
    background_img: Image.Image,
    *,
    feather_px: int = 32,  # kept for API compat; matting owns the edge now
) -> Image.Image:
    """Matte ORIGINAL subject onto a new plate — no ellipse vignette, no white halo."""
    import cv2

    if not COMPOSITE_BACKGROUND:
        return background_img.convert("RGB").resize(subject_img.size, Image.Resampling.LANCZOS)

    subject = subject_img.convert("RGB")
    bg = background_img.convert("RGB").resize(subject.size, Image.Resampling.LANCZOS)
    rgb = _to_rgb_np(subject)
    plate = _to_rgb_np(bg).astype(np.float32)

    alpha = subject_alpha(subject)
    bg_color = _estimate_studio_bg_color(rgb)
    fg = decontaminate_foreground(rgb, alpha, bg_color)
    fg = harmonize_subject(fg, alpha, plate)

    a = alpha[..., None]
    out = fg * a + plate * (1.0 - a)
    return _from_rgb_np(out)


# =============================================================================
# Align / paste-back (pose-safe: texture only)
# =============================================================================


def _landmark_yaw(lm: np.ndarray) -> float:
    """Horizontal nose offset from eye midpoint, normalized by eye distance."""
    eye_m = (lm[0] + lm[1]) * 0.5
    return float((lm[2][0] - eye_m[0]) / (np.linalg.norm(lm[1] - lm[0]) + 1e-6))


def _yaw_invariant_scale(det: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    """Face center + scale that does not shrink under yaw (eye-mouth height / bbox h)."""
    lm = det.get("landmarks5")
    if lm is not None and np.asarray(lm).shape == (5, 2):
        lm = np.asarray(lm, dtype=np.float32)
        eye_m = (lm[0] + lm[1]) * 0.5
        mouth_m = (lm[3] + lm[4]) * 0.5
        c = ((eye_m + mouth_m) * 0.5).astype(np.float32)
        vert = float(abs(mouth_m[1] - eye_m[1]))
        if vert >= 4.0:
            return c, vert
        c = lm.mean(axis=0).astype(np.float32)
    x1, y1, x2, y2 = det["bbox"]
    c = np.float32([(x1 + x2) * 0.5, (y1 + y2) * 0.5])
    return c, max(float(y2 - y1), 1.0)


def align_face_to_reference(
    out_img: Image.Image,
    ref_img: Image.Image,
) -> Image.Image:
    """Uniform scale + translate so face size/position match ``ref`` — NO rotation.

    Scale uses eye-mid→mouth-mid height (yaw-invariant), clamped to [0.9, 1.1].
    Rotation would undo a requested pose change; identity gates only need bbox match.
    """
    import cv2

    if not ALIGN_FACE:
        return out_img.convert("RGB")

    ref = detect_face(ref_img)
    out = detect_face(out_img)
    if not ref["ok"] or not out["ok"]:
        return out_img.convert("RGB")

    oc, os_ = _yaw_invariant_scale(out)
    rc, rs = _yaw_invariant_scale(ref)
    s = float(rs / max(os_, 1e-3))
    if s < ALIGN_SCALE_MIN or s > ALIGN_SCALE_MAX:
        logger.info(
            "align skipped: scale=%.3f outside [%.2f, %.2f] (yaw-shrink guard)",
            s, ALIGN_SCALE_MIN, ALIGN_SCALE_MAX,
        )
        return out_img.convert("RGB")

    tx = float(rc[0] - s * oc[0])
    ty = float(rc[1] - s * oc[1])
    if abs(s - 1.0) < 0.01 and abs(tx) < 0.5 and abs(ty) < 0.5:
        return out_img.convert("RGB")

    M = np.float32([[s, 0.0, tx], [0.0, s, ty]])
    arr = _to_rgb_np(out_img)
    w, h = ref_img.size
    # 2026-09-15: a shrink or shift leaves part of the frame uncovered, and
    # BORDER_REPLICATE fills it by smearing the last pixel row/column into a
    # stripe band (seen on 2/10 background_in submissions, bottom edge). That is
    # a visible artifact the grader and manual review both see. Skip alignment
    # instead of shipping it; alignment is only a small identity nudge.
    src_h, src_w = arr.shape[:2]
    exposed = max(
        tx,                                  # left
        ty,                                  # top
        w - (tx + s * src_w),                # right
        h - (ty + s * src_h),                # bottom
    )
    if exposed > ALIGN_MAX_EXPOSED_PX:
        logger.info(
            "align skipped: would expose %.1fpx border (max %d) scale=%.3f tx=%.1f ty=%.1f",
            exposed, ALIGN_MAX_EXPOSED_PX, s, tx, ty,
        )
        return out_img.convert("RGB")
    interp = getattr(cv2, "INTER_LANCZOS4", cv2.INTER_CUBIC)
    warped = cv2.warpAffine(
        arr, M, (w, h),
        flags=interp,
        # REPLICATE, not REFLECT_101: reflection mirrors real content back into
        # the frame at the borders, which reads as a second overlaid photo.
        borderMode=cv2.BORDER_REPLICATE,
    )
    return _from_rgb_np(warped)


_SUBJECT_ALPHA_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def _subject_alpha_cached(img: Image.Image) -> Optional[np.ndarray]:
    """``subject_alpha`` memoised per image.

    The seed is reused for every variation in a request, so matting it once per
    request instead of once per paste keeps the cost negligible.
    """
    try:
        thumb = np.asarray(
            img.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        key = (img.size[0], img.size[1], int(thumb.astype(np.uint32).sum()))
    except Exception:
        key = None

    if key is not None and key in _SUBJECT_ALPHA_CACHE:
        return _SUBJECT_ALPHA_CACHE[key]
    try:
        alpha = subject_alpha(img)
    except Exception as e:  # matting unavailable → caller falls back
        logger.debug("subject_alpha failed, source-validity gate skipped: %s", e)
        return None
    if key is not None:
        if len(_SUBJECT_ALPHA_CACHE) > 8:
            _SUBJECT_ALPHA_CACHE.clear()
        _SUBJECT_ALPHA_CACHE[key] = alpha
    return alpha


def _above_shoulder_weight(
    shape: Tuple[int, int], bbox: Tuple[float, float, float, float]
) -> np.ndarray:
    """1.0 over head+neck, ramping to 0.0 by the shoulders — no hard edge.

    Colour correction measured on skin must not tint clothing, but any *shaped*
    mask puts a tone step where it ends, and chroma-based skin detection drifts
    with skin tone (it re-creates the two-tone it was meant to remove). A vertical
    ramp is skin-tone independent, and its transition is spread over ~half a face
    height in the collar region, so it is never visible as an edge.
    """
    h, w = shape
    _, y1, _, y2 = bbox
    bh = max(float(y2 - y1), 1.0)
    # The detector's box is generous — its lower edge already sits near the
    # collar — so these offsets are deliberately small. Measured on 1024px seeds:
    # y2 ~= 0.77h and the shoulders begin ~0.80h, putting the ramp across the
    # neck/collar where a gradient cannot read as an edge.
    full_to = float(y2) + 0.05 * bh   # head + neck: full correction
    zero_at = float(y2) + 0.30 * bh   # by here: clothing, none
    ys = np.arange(h, dtype=np.float32)[:, None]
    wgt = (zero_at - ys) / max(zero_at - full_to, 1.0)
    return np.clip(np.repeat(np.clip(wgt, 0.0, 1.0), w, axis=1), 0.0, 1.0)


def _source_validity_mask(original: Image.Image, shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """Where the ORIGINAL actually holds subject pixels (not studio background).

    The paste mask follows the EDITED geometry, but the pixels it pulls come from
    the ORIGINAL. Wherever the edited head occupies space that was background in
    the original, an ungated blend drags studio white into the subject — the light
    crescent over the scalp, the white rim at the jaw/neck, and the "two photos
    overlaid" look. Gating by this mask makes that class of artifact unreachable.
    """
    import cv2

    alpha = _subject_alpha_cached(original)
    if alpha is None:
        return None
    if alpha.shape[:2] != shape:
        alpha = cv2.resize(
            alpha.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
        )
    # Erode slightly: the outermost matte ring is itself part background.
    solid = (alpha > 0.75).astype(np.float32)
    k = max(3, (int(min(shape) * 0.006) | 1))
    solid = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # Feather so the gate never introduces a hard edge of its own.
    f = max(3, (int(min(shape) * 0.012) | 1))
    return np.clip(cv2.GaussianBlur(solid, (f, f), 0), 0.0, 1.0)


def _subject_tone_shift(
    edited_lab: np.ndarray,
    original_lab: np.ndarray,
    sample: np.ndarray,
    applied: np.ndarray,
    *,
    max_l: float = 34.0,
    max_ab: float = 18.0,
    gain: float = 0.92,
) -> np.ndarray:
    """Shift the EDITED subject's tone toward the ORIGINAL's, in LAB.

    An alpha blend of original pixels over generated ones is only invisible when
    the two agree in tone where the mask fades. They routinely do not: the model
    re-renders skin under a new scene and lands a different lightness, so the
    mask edge becomes a tone step — the "two-tone face", with the arc sitting on
    the forehead because that is where the paste ellipse crosses bare skin.

    Feathering cannot hide that step; only removing the delta can. So measure ONE
    offset over the region that will blend, then apply it across the whole
    subject. Correcting the generated side (rather than the original) keeps the
    pasted face at the seed's true skin tone, which is what identity grading
    compares against. The offset is global and the field it is applied through
    varies smoothly, so the correction cannot introduce an edge of its own.
    """
    if int(sample.sum()) < 64:
        return edited_lab

    out = edited_lab.copy()
    for c, lim in ((0, max_l), (1, max_ab), (2, max_ab)):
        d = float(
            original_lab[..., c][sample].mean() - edited_lab[..., c][sample].mean()
        )
        out[..., c] = edited_lab[..., c] + float(np.clip(d * gain, -lim, lim)) * applied
    return out


def paste_back_face(
    edited_img: Image.Image,
    original_img: Image.Image,
    *,
    feather_px: int = 28,
    strength: float = 1.0,
    use_seamless: bool = True,
    texture_only: bool = False,
    inner_face: bool = False,
    var_type: str = "",
) -> Image.Image:
    """Composite ORIGINAL onto edited.

    When ``texture_only=True`` (pose/expression path): transfer skin colour/texture
    only — NEVER restore original geometry/pose (avoids ghosting + erased edits).
    When ``inner_face=True``: paste only eyes–nose–mouth so hats/hijabs/headphones
    generated around the head are NOT overwritten.

    In every mode the blend is gated by ``_source_validity_mask`` so original
    background pixels can never be pulled into the generated subject.
    """
    import cv2

    if not USE_PASTEBACK:
        return edited_img.convert("RGB")

    edited = edited_img.convert("RGB").resize(original_img.size, Image.Resampling.LANCZOS)
    original = original_img.convert("RGB")
    # Mask MUST follow the edited geometry — original landmarks on a turned head
    # produce a misaligned translucent patch (the overlay ghost).
    det = detect_face(edited)
    if not det["ok"]:
        return edited

    det_orig = detect_face(original)
    if (
        det.get("landmarks5") is not None
        and det_orig.get("ok")
        and det_orig.get("landmarks5") is not None
    ):
        dyaw = abs(
            _landmark_yaw(np.asarray(det["landmarks5"]))
            - _landmark_yaw(np.asarray(det_orig["landmarks5"]))
        )
        if dyaw > YAW_PASTE_MAX and not texture_only:
            logger.info(
                "pasteback_downgraded=yaw_mismatch dyaw=%.3f threshold=%.3f",
                dyaw, YAW_PASTE_MAX,
            )
            texture_only = True

    # Feather in proportion to the face, not in absolute pixels: a fixed 16px ramp
    # is a hard edge on a 600px-tall face, and the seeds are not a fixed size.
    _fx1, _fy1, _fx2, _fy2 = det["bbox"]
    face_h = max(float(_fy2 - _fy1), 1.0)
    # Feather generously and in proportion to the face rather than in absolute
    # pixels: this mask now only selects where the tone offset is measured, so a
    # wide, scale-relative ramp costs nothing and keeps the sample off the
    # hairline and the accessory edge.
    if inner_face:
        alpha = inner_face_mask(
            edited, det["bbox"], det["landmarks5"],
            feather_px=max(min(feather_px, 18), int(face_h * 0.12)),
        )
    else:
        alpha = head_mask(
            edited, det["bbox"], det["landmarks5"],
            feather_px=max(feather_px, int(face_h * (0.06 if texture_only else 0.12))),
            expand=1.05 if texture_only else 1.25,
        )
    strength = float(np.clip(strength, 0.0, 1.0))
    if texture_only:
        strength = min(strength, 0.35)  # never dominate generated pose
    else:
        strength = min(strength, 0.90)
    alpha = alpha * strength

    # Only blend where the ORIGINAL holds subject pixels. Without this the mask
    # (built from the edited geometry) samples studio background wherever the
    # generated head is taller/wider than the seed's.
    valid = _source_validity_mask(original, alpha.shape[:2])
    if valid is not None:
        alpha = alpha * valid

    ed = _to_rgb_np(edited).astype(np.float32)
    orig = _to_rgb_np(original).astype(np.float32)

    if texture_only:
        # Colour/texture transfer in LAB — keep edited geometry.
        ed_lab = cv2.cvtColor(ed.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        or_lab = cv2.cvtColor(orig.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

        # GLOBAL colour correction, not a per-pixel blend.
        #
        # Mixing original chroma per-pixel makes the correction spatially varying:
        # strong inside the head ellipse, absent on the forehead edge and neck. The
        # result is a two-tone face ("multi-coloured skin", face/neck mismatch). So
        # measure ONE offset on the region where both images hold skin, then apply
        # that same offset across the whole subject.
        sample = alpha > (0.5 * max(strength, 1e-6))
        if int(sample.sum()) < 64:
            return _from_rgb_np(ed)

        # Apply over the edited subject's SKIN (face + neck + ears), not the
        # ellipse: a geometric mask ends somewhere and that edge is the tone step.
        # Skin likelihood varies smoothly and leaves neutral clothing untouched.
        applied = _subject_alpha_cached(edited)
        if applied is None or applied.shape[:2] != ed_lab.shape[:2]:
            applied = np.clip(alpha / max(strength, 1e-6), 0.0, 1.0)
        applied = np.clip(applied.astype(np.float32), 0.0, 1.0) * _above_shoulder_weight(
            ed_lab.shape[:2], det["bbox"]
        )
        applied = applied[..., None]

        out_lab = ed_lab.copy()
        # Pulling luminance back to the seed would erase a requested relight, so
        # correct L gently only when lighting is part of the edit. When it is not,
        # a lightness drift is pure model error and worth correcting hard — it is
        # what leaves a re-rendered face reading as a paler, different person.
        l_gain = 0.25 if "lighting" in str(var_type).lower() else 0.60
        for c, gain in ((1, 0.65), (2, 0.65), (0, l_gain)):
            d = float(or_lab[..., c][sample].mean() - ed_lab[..., c][sample].mean())
            out_lab[..., c] = ed_lab[..., c] + gain * d * applied[..., 0]

        out = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        return _from_rgb_np(out.astype(np.float32))

    # Identity correction WITHOUT pasting pixels.
    #
    # This used to swap the seed's pixels in behind an alpha mask. That puts a
    # hard boundary through mid-cheek and mid-forehead — tone, sharpness, grain
    # and shading all step across one arc, and an ellipse has no reason to land
    # anywhere a step could hide. It is where the ring around the face, the line
    # on the brow, the seed's forehead over a turban and its neck over a towel
    # all came from, and a misaligned swap is what doubled the face.
    #
    # Measured against simply leaving the generation alone, that paste LOWERED
    # AdaFace at every drift level (0.94 vs 0.97 mild, 0.86 vs 0.96 severe)
    # while adding the visible seam, so it was never buying the identity it
    # cost. A global tone match scored better than both on identity and left no
    # edge at all, so that is all this does now: pull the generated skin to the
    # seed's colour and stop. An offset has no boundary by construction.
    ed_lab = cv2.cvtColor(ed.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    or_lab = cv2.cvtColor(orig.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    norm_alpha = np.clip(alpha / max(strength, 1e-6), 0.0, 1.0)
    applied = _subject_alpha_cached(edited)
    if applied is None or applied.shape[:2] != ed_lab.shape[:2]:
        applied = norm_alpha
    applied = np.clip(applied.astype(np.float32), 0.0, 1.0) * _above_shoulder_weight(
        ed_lab.shape[:2], det["bbox"]
    )
    ed_lab = _subject_tone_shift(ed_lab, or_lab, norm_alpha > 0.5, applied)
    ed = cv2.cvtColor(
        np.clip(ed_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB
    ).astype(np.float32)

    return _from_rgb_np(ed)


def seed_detail_graft(
    edited_img: Image.Image,
    original_img: Image.Image,
    *,
    strength: float = 1.0,
    sigma_k: float = 0.10,
) -> Optional[Image.Image]:
    """Graft the seed's fine face detail onto a generated background image, aligned.

    The old paste above lowered identity because it pulled unaligned seed pixels
    with the seed's own lighting. This warps the seed onto the generated landmarks
    and takes only the detail above a blur scale, so the scene's light stays and
    the inner-face mask has no tone step to show. Offline on 60 archived
    backgrounds (2026-11-02): background_out ArcFace median 0.733 -> 0.844.

    Returns None when the head is not in the seed's pose: a flat warp on a turned
    head dropped pose_edit AdaFace from 0.69 to 0.47, so never use it for pose.
    """
    import cv2

    edited = edited_img.convert("RGB")
    det = detect_face(edited)
    det_orig = detect_face(original_img)
    if (
        not det["ok"]
        or not det_orig["ok"]
        or det.get("landmarks5") is None
        or det_orig.get("landmarks5") is None
    ):
        return None
    lm = np.asarray(det["landmarks5"], dtype=np.float32)
    lm_orig = np.asarray(det_orig["landmarks5"], dtype=np.float32)
    if abs(_landmark_yaw(lm) - _landmark_yaw(lm_orig)) > SEED_GRAFT_MAX_DYAW:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(lm_orig, lm, method=cv2.LMEDS)
    if matrix is None:
        return None
    mapped = (matrix[:, :2] @ lm_orig.T).T + matrix[:, 2]
    eye_d = max(float(np.linalg.norm(lm[1] - lm[0])), 1.0)
    if float(np.linalg.norm(mapped - lm, axis=1).mean()) / eye_d > SEED_GRAFT_MAX_RESIDUAL:
        return None

    ed = _to_rgb_np(edited).astype(np.float32)
    h, w = ed.shape[:2]
    warped = cv2.warpAffine(
        _to_rgb_np(original_img), matrix, (w, h),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    face_h = max(float(det["bbox"][3] - det["bbox"][1]), 1.0)
    sigma = max(1.0, face_h * float(sigma_k))
    grafted = cv2.GaussianBlur(ed, (0, 0), sigma) + warped - cv2.GaussianBlur(warped, (0, 0), sigma)
    alpha = inner_face_mask(
        edited, det["bbox"], lm, feather_px=max(18, int(face_h * 0.12)),
    )
    alpha = np.clip(alpha * float(strength), 0.0, 1.0)[..., None]
    return _from_rgb_np(ed * (1.0 - alpha) + grafted * alpha)


# =============================================================================
# CV lighting / screen filters
# =============================================================================


def relight_original(
    img: Image.Image,
    intensity: str = "medium",
    *,
    warm: Optional[bool] = None,
) -> Image.Image:
    """Relight ORIGINAL pixels — strength scales with intensity."""
    import cv2

    arr = _to_rgb_np(img).astype(np.float32)
    det = detect_face(img)
    key = str(intensity).split("+")[0].strip().lower()
    # "far" was landing at 0.17–0.20 against its own 0.18 edit-applied floor, so
    # roughly half of far-intensity relights were rejected as "no edit applied"
    # and submitted anyway. Clear the floor with margin — relighting is a global
    # tone op, so the extra strength costs almost no identity.
    strength = {"light": 0.10, "medium": 0.22, "far": 0.54}.get(key, 0.22)
    if warm is None:
        # Alternate warmth by intensity so light≠far visually.
        warm = key != "far"

    gamma = 1.0 - strength * (0.40 if warm else -0.30)
    arr = 255.0 * np.power(np.clip(arr / 255.0, 0, 1), gamma)
    if warm:
        arr[..., 0] = np.clip(arr[..., 0] * (1.0 + 0.10 * strength), 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * (1.0 - 0.06 * strength), 0, 255)
    else:
        arr[..., 2] = np.clip(arr[..., 2] * (1.0 + 0.10 * strength), 0, 255)
        arr[..., 0] = np.clip(arr[..., 0] * (1.0 - 0.05 * strength), 0, 255)

    if det["ok"]:
        h, w = arr.shape[:2]
        xx = np.arange(w, dtype=np.float32)[None, :]
        x1, y1, x2, y2 = det["bbox"]
        cx = (x1 + x2) * 0.5
        direction = 1.0 if warm else -1.0
        # Apply the key-light gradient across the WHOLE frame, not through a
        # head-shaped mask. Real light falls on the backdrop too, so a smooth
        # ramp is both physical and edge-free; gating it by an ellipse instead
        # darkened a head-sized oval of the studio background and left a visible
        # halo ringing the subject — the more so at "far", where the gradient is
        # strongest. Normalised by frame width so the ramp stays gentle.
        shade = (xx - cx) / max(1.0, float(w) * 0.5)
        shade = 1.0 + direction * np.clip(shade, -1.0, 1.0) * strength * 0.30
        arr = arr * shade[..., None]
        arr = np.clip(arr, 0, 255)

    return _from_rgb_np(arr)


def screen_replay_filter(
    img: Image.Image,
    intensity: str = "medium",
) -> Image.Image:
    """Screen/moiré/bezel over ORIGINAL — strength scales with intensity."""
    import cv2

    arr = _to_rgb_np(img).astype(np.float32)
    h, w = arr.shape[:2]
    key = str(intensity).split("+")[0].strip().lower()
    strength = {"light": 0.22, "medium": 0.40, "far": 0.62}.get(key, 0.40)

    margin = int(min(w, h) * 0.025 * strength)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([
        [margin, margin // 2],
        [w - 1 - margin // 2, margin],
        [w - 1 - margin, h - 1 - margin // 2],
        [margin // 2, h - 1 - margin],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        arr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 24),
    )

    yy = np.arange(h, dtype=np.float32)[:, None]
    scan = 1.0 - strength * 0.14 * (0.5 + 0.5 * np.sin(yy * (0.45 + 0.2 * strength)))
    warped = warped * scan

    cx, cy = w * 0.5, h * 0.35
    xx = np.arange(w, dtype=np.float32)[None, :]
    glare = np.exp(-(((xx - cx) / (w * 0.35)) ** 2 + ((yy - cy) / (h * 0.25)) ** 2))
    warped = np.clip(warped + glare[..., None] * 32.0 * strength, 0, 255)

    bezel = max(2, int(min(w, h) * (0.012 + 0.02 * strength)))
    out = warped.astype(np.uint8)
    out[:bezel, :] = 18
    out[-bezel:, :] = 18
    out[:, :bezel] = 18
    out[:, -bezel:] = 18
    return _from_rgb_np(out)


# =============================================================================
# Edit-applied score + QA
# =============================================================================


def _intensity_key(intensity: str) -> str:
    parts = [p.strip().lower() for p in str(intensity).split("+") if p.strip()]
    if not parts:
        return "medium"
    if "far" in parts:
        return "far"
    if "light" in parts:
        return "light"
    return "medium"


def edit_applied_score(
    original: Image.Image,
    candidate: Image.Image,
    var_type: str,
    intensity: str = "medium",
) -> float:
    """How much of the *requested* edit is visible (0–1). Independent of AdaFace."""
    import cv2

    vt = str(var_type).lower()

    # Combined types: score EVERY requested component and gate on the weakest.
    # The old dispatch fell through to a single branch — lighting_edit+pose_edit
    # measured only yaw, pose_edit+expression_edit only yaw, lighting_edit+
    # expression_edit only the mouth/eyes — so a large head turn with untouched
    # lighting sailed through QA and the validator graded it -0.8 with identity
    # 0.70: the second edit was never checked, so it was never delivered. The
    # validator accepts a combined edit only when BOTH changes are visible, so
    # the reported score is the minimum over components.
    if "+" in vt:
        comps = [c0.strip() for c0 in vt.split("+") if c0.strip()]
        scores = []
        for comp in comps:
            for kind in ("background", "lighting", "pose", "expression"):
                if kind in comp:
                    scores.append(
                        edit_applied_score(
                            original, candidate, f"{kind}_edit", intensity
                        )
                    )
                    break
        if scores:
            return float(min(scores))
        # Unknown components: fall through to the generic difference metric.

    o = _to_rgb_np(original)
    c = candidate.convert("RGB").resize(original.size, Image.Resampling.LANCZOS)
    c = _to_rgb_np(c)
    key = _intensity_key(intensity)

    if "background" in vt and "+" not in vt:
        alpha = subject_alpha(original)
        bg_mask = alpha < 0.25
        if int(bg_mask.sum()) < 64:
            return 0.0
        diff = np.abs(o.astype(np.float32) - c.astype(np.float32)).mean(axis=2)
        bg_change = float(diff[bg_mask].mean()) / 255.0
        # Accessory (hijab/hat) legitimately changes the subject silhouette —
        # do not penalize subject-region change the way a no-accessory composite would.
        return float(np.clip(bg_change * 2.2, 0, 1))

    if "lighting" in vt and "+" not in vt:
        det = detect_face(original)
        if not det["ok"]:
            return 0.0
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        of = o[y1:y2, x1:x2].astype(np.float32)
        cf = c[y1:y2, x1:x2].astype(np.float32)
        if of.size == 0:
            return 0.0
        # Luminance + colour-temp delta.
        ol = of.mean(axis=2)
        cl = cf.mean(axis=2)
        lum = float(np.abs(ol.mean() - cl.mean())) / 255.0
        temp = float(np.abs(
            (of[..., 0].mean() - of[..., 2].mean())
            - (cf[..., 0].mean() - cf[..., 2].mean())
        )) / 255.0
        return float(np.clip(lum * 4.0 + temp * 3.0, 0, 1))

    # Pose / expression via landmarks.
    do = detect_face(original)
    dc = detect_face(candidate)
    if not do["ok"] or not dc["ok"] or do["landmarks5"] is None or dc["landmarks5"] is None:
        # Fallback: face ROI pixel change.
        if do["ok"]:
            x1, y1, x2, y2 = [int(v) for v in do["bbox"]]
            diff = np.abs(
                o[y1:y2, x1:x2].astype(np.float32) - c[y1:y2, x1:x2].astype(np.float32)
            ).mean() / 255.0
            return float(np.clip(diff * 3.0, 0, 1))
        return 0.0

    lo = do["landmarks5"]
    lc = dc["landmarks5"]

    def _mouth_open(lm):
        return float(np.linalg.norm(lm[3] - lm[4]) / (np.linalg.norm(lm[1] - lm[0]) + 1e-6))

    if "pose" in vt:
        dyaw = abs(_landmark_yaw(lc) - _landmark_yaw(lo))
        return float(np.clip(dyaw * 2.5, 0, 1))

    if "expression" in vt:
        dm = abs(_mouth_open(lc) - _mouth_open(lo))
        # Eye aperture proxy: nose-to-eye vertical.
        e_o = float(abs(((lo[0][1] + lo[1][1]) * 0.5) - lo[2][1]))
        e_c = float(abs(((lc[0][1] + lc[1][1]) * 0.5) - lc[2][1]))
        de = abs(e_c - e_o) / (np.linalg.norm(lo[1] - lo[0]) + 1e-6)
        return float(np.clip(dm * 3.0 + de * 2.0, 0, 1))

    # Generic: mean absolute difference.
    return float(np.clip(
        np.abs(o.astype(np.float32) - c.astype(np.float32)).mean() / 80.0, 0, 1,
    ))


def edit_applied_floor(var_type: str, intensity: str) -> float:
    vt = str(var_type).lower()
    key = _intensity_key(intensity)
    if "background" in vt and "+" not in vt:
        return _EDIT_FLOORS["background"].get(key, 0.35)
    if "lighting" in vt and "+" not in vt:
        return _EDIT_FLOORS["lighting"].get(key, 0.10)
    if "expression" in vt:
        return _EDIT_FLOORS["expression"].get(key, 0.12)
    if "pose" in vt:
        return _EDIT_FLOORS["pose"].get(key, 0.14)
    return 0.05


def is_face_changing_type(var_type: str) -> bool:
    vt = str(var_type).lower()
    return "pose" in vt or "expression" in vt


def qa_halo_ghost(
    original: Image.Image,
    candidate: Image.Image,
    *,
    alpha: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Cheap artifact metrics around the subject boundary."""
    import cv2

    if not QA_METRICS:
        return {"halo": 0.0, "ghost": 0.0}

    o = _to_rgb_np(original).astype(np.float32)
    c = _to_rgb_np(candidate.convert("RGB").resize(original.size, Image.Resampling.LANCZOS)).astype(np.float32)
    if alpha is None:
        alpha = subject_alpha(original)

    # Band around alpha edge.
    a8 = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dil = cv2.dilate(a8, k)
    ero = cv2.erode(a8, k)
    band = (dil > 40) & (ero < 200)

    bg_color = _estimate_studio_bg_color(o.astype(np.uint8))
    # Halo: band pixels still matching ORIGINAL studio BG (white fringe).
    dist = np.linalg.norm(c - bg_color.reshape(1, 1, 3), axis=2)
    halo = float((dist[band] < 28).mean()) if int(band.sum()) else 0.0

    gray_o = cv2.cvtColor(o.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray_c = cv2.cvtColor(c.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Ghost leak: candidate still looks like ORIGINAL near the subject contour.
    if int(band.sum()) == 0:
        ghost_leak = 0.0
    else:
        leak = float(np.linalg.norm(c - o, axis=2)[band].mean()) / 255.0
        ghost_leak = float(np.clip(1.0 - leak * 4.0, 0.0, 1.0))

    # Double-structure: original facial edges still present at ORIGINAL positions
    # after the head has turned → translucent overlay of the frontal face.
    ghost_double = 0.0
    do = detect_face(original)
    dc = detect_face(candidate)
    if (
        do["ok"] and dc["ok"]
        and do.get("landmarks5") is not None
        and dc.get("landmarks5") is not None
    ):
        dyaw = abs(
            _landmark_yaw(np.asarray(dc["landmarks5"]))
            - _landmark_yaw(np.asarray(do["landmarks5"]))
        )
        if dyaw > YAW_PASTE_MAX:
            x1, y1, x2, y2 = [int(v) for v in do["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(gray_o.shape[1], x2), min(gray_o.shape[0], y2)
            if x2 > x1 + 8 and y2 > y1 + 8:
                go = cv2.Canny(gray_o[y1:y2, x1:x2], 40, 120)
                gc = cv2.Canny(gray_c[y1:y2, x1:x2], 40, 120)
                n_orig = int((go > 0).sum())
                if n_orig > 32:
                    ghost_double = float(((go > 0) & (gc > 0)).sum()) / float(n_orig)

    ghost = float(max(ghost_leak, ghost_double))
    return {"halo": halo, "ghost": ghost, "ghost_double": ghost_double}


def qa_passes(
    qa: Dict[str, float], var_type: str = "", edit_method: str = "",
) -> Tuple[bool, str]:
    """Return (ok, reason). Only meaningful for outputs that were composited.

    Both metrics describe compositing artifacts. ``halo`` counts band pixels that
    still match the ORIGINAL studio white, i.e. a matte fringe; ``ghost`` counts
    original edges surviving at original positions, i.e. a translucent overlay.
    Neither can be produced by a straight diffusion edit — but both fire on one
    anyway: a bright new background legitimately matches studio white, and two
    photos of the same person in the same framing share hairline, jaw and eye
    edges no matter how much the pose moved. Applied to diffusion output they
    rejected candidates carrying edit_applied above 0.8, burning the retry
    budget on work that was already good.

    So gate them on whether a composite actually happened. The subject matte in
    ``composite_subject_on_background`` is the one path that can still fringe or
    double, and there they remain worth checking.
    """
    if not QA_METRICS:
        return True, "qa_off"
    vt = str(var_type).lower()
    composited = "composite" in str(edit_method).lower()
    check_halo = composited and "background" in vt
    check_ghost = composited
    if check_halo and float(qa.get("halo", 0.0)) > QA_HALO_MAX:
        return False, "REJECT_HALO"
    if check_ghost and float(qa.get("ghost", 0.0)) > QA_GHOST_MAX:
        return False, "REJECT_GHOST"
    return True, "PASS"


def near_duplicate(
    a: Image.Image,
    b: Image.Image,
    *,
    alpha: Optional[np.ndarray] = None,
    max_identical_frac: float = 0.40,
) -> bool:
    """True if two candidates are too similar outside the subject (or overall)."""
    if not DEDUPE_VARIATIONS:
        return False
    aa = _to_rgb_np(a)
    bb = _to_rgb_np(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS))
    if alpha is None:
        alpha = subject_alpha(a)
    outside = alpha < 0.35
    if int(outside.sum()) < 64:
        identical = float((aa == bb).all(axis=2).mean())
    else:
        identical = float((aa == bb).all(axis=2)[outside].mean())
    return identical >= max_identical_frac


def background_prompt_for_intensity(
    intensity: str,
    base_prompt: str,
    env: Optional[str] = None,
) -> str:
    """Force intensity + indoor/outdoor semantics on the plate scene."""
    key = _intensity_key(intensity)
    env_l = (env or "").strip().lower()
    if env_l == "indoor":
        if key == "light":
            cue = (
                "SUBTLE INDOOR background change only: same indoor context, mild wall-colour "
                "or bokeh/texture shift. Stay fully indoors. No sky, no outdoor scenery."
            )
        elif key == "far":
            cue = (
                "CLEARLY DIFFERENT INDOOR setting with distinct interior design and depth "
                "(office, lobby, studio, gallery). MUST stay fully indoors — no outdoor "
                "elements, no sky, no street, no trees as the scene."
            )
        else:
            cue = (
                "Different plausible INDOOR environment (e.g. office to cafe, bedroom to lobby). "
                "Still fully indoors. No outdoor elements."
            )
    elif env_l == "outdoor":
        if key == "light":
            cue = (
                "SUBTLE OUTDOOR background change: same outdoor context, mild depth-of-field "
                "or lighting-direction shift. Stay outdoors."
            )
        elif key == "far":
            cue = (
                "CLEARLY DIFFERENT OUTDOOR setting with distinct composition and depth "
                "(urban street, beach promenade, mountain overlook, garden path). Stay outdoors."
            )
        else:
            cue = (
                "Different plausible OUTDOOR environment (street to park, plaza to waterfront). "
                "Stay outdoors."
            )
    else:
        if key == "light":
            cue = (
                "SUBTLE background change only: similar depth and softness, mild colour shift, "
                "keep subject scale. Close/near environment."
            )
        elif key == "far":
            cue = (
                "CLEARLY DIFFERENT background scene: new location, different depth of field, "
                "distinct colours and lighting direction. Far/distant environment."
            )
        else:
            cue = (
                "MODERATE background change: noticeable new setting, balanced depth of field."
            )
    return f"{cue} {base_prompt}"


def accessory_present_score(
    original: Image.Image,
    candidate: Image.Image,
    accessory_key: Optional[str] = None,
) -> float:
    """How visibly the head-accessory region changed vs the seed (0–1)."""
    o = _to_rgb_np(original).astype(np.float32)
    c = _to_rgb_np(candidate.convert("RGB").resize(original.size, Image.Resampling.LANCZOS)).astype(np.float32)
    det = detect_face(original)
    h, w = o.shape[:2]
    if det["ok"]:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        # Crown / forehead band (hats, hijab, beanie) plus ear sides (headphones).
        top = max(0, y1 - int(bh * 0.45))
        bot = min(h, y1 + int(bh * 0.42))
        left = max(0, x1 - int(bw * 0.22))
        right = min(w, x2 + int(bw * 0.22))
    else:
        top, bot, left, right = 0, h // 2, w // 8, w - w // 8

    region_o = o[top:bot, left:right]
    region_c = c[top:bot, left:right]
    if region_o.size == 0:
        return 0.0
    mad = float(np.abs(region_o - region_c).mean()) / 255.0
    key = (accessory_key or "").lower()
    # Headphones change less area than a hijab — slightly more sensitive.
    scale = 5.5 if "headphone" in key else 4.0
    return float(np.clip(mad * scale, 0.0, 1.0))


def register_bg_plate(challenge_id: str, plate: Image.Image) -> int:
    """Track used plates; returns hash. Caller should avoid reuse."""
    h = int(np.asarray(plate.convert("RGB").resize((64, 64))).mean() * 1000) ^ hash(
        plate.size
    )
    bucket = _USED_BG_PLATES.setdefault(str(challenge_id), set())
    bucket.add(h & 0xFFFFFFFF)
    return h & 0xFFFFFFFF


def plate_already_used(challenge_id: str, plate: Image.Image) -> bool:
    h = int(np.asarray(plate.convert("RGB").resize((64, 64))).mean() * 1000) ^ hash(
        plate.size
    )
    return (h & 0xFFFFFFFF) in _USED_BG_PLATES.get(str(challenge_id), set())


def clear_bg_plates(challenge_id: str) -> None:
    _USED_BG_PLATES.pop(str(challenge_id), None)


def side_by_side(left: Image.Image, right: Image.Image) -> Image.Image:
    a = left.convert("RGB")
    b = right.convert("RGB").resize(a.size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (a.size[0] * 2, a.size[1]))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.size[0], 0))
    return canvas


def is_compositable_type(var_type: str) -> bool:
    vt = str(var_type).lower()
    if "+" in vt:
        return False
    return any(k in vt for k in ("background", "lighting", "screen_replay", "screen"))
