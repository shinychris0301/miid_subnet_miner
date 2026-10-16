#!/usr/bin/env python3
"""Passive Liveness V2 probe for screen-replay captures.

The validator grades a replay by cropping the FACE-CENTERED region from the
submitted close-up and sending THAT CROP to the is_live API — not (only) the
full frame. This script reproduces that check locally so a capture can be
graded before it is queued:

    python MIID/miner/real_image_miner_guide/probe_is_live.py <closeup.jpg>

It detects the face (MTCNN, same detector the miner QA uses), crops a
face-centered box with margin, POSTs both the crop and the full frame to
POST /is_live, and prints a verdict line per image:

    crop:  live=False  -> this capture BREAKS PL V2 (submit this one first)
    crop:  live=True   -> did not break the model; still fine to submit as a
                          real, well-shot replay (partial credit)

Options:
    --api    API base URL      (default http://98.90.28.118:5001)
    --wallet / --hotkey        (default miner / yanez_hotkey)
    --margin face-box margin   (default 0.6 = 60% padding around the bbox)
    --save-crop PATH           write the crop that was sent, for inspection
"""
import argparse
import base64
import io
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def face_centered_crop(img, margin: float):
    """Crop a face-centered box (bbox + margin), like the grader does."""
    from MIID.miner.face_ops import detect_face
    det = detect_face(img)
    if not det.get("ok"):
        return None
    x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(w, h) * (1.0 + margin) / 2
    left = max(0, int(cx - half)); top = max(0, int(cy - half))
    right = min(img.width, int(cx + half)); bottom = min(img.height, int(cy + half))
    return img.crop((left, top, right, bottom))


def post_is_live(api: str, wallet_name: str, hotkey: str, image_b64: str):
    import bittensor
    import requests
    wallet = bittensor.Wallet(name=wallet_name, hotkey=hotkey)
    keypair = wallet.hotkey
    ts = datetime.now()
    signed = f"<Bytes>On {ts} {ts.astimezone().tzname()} API Request</Bytes>"
    sig = keypair.sign(data=signed)
    signature = (
        f"{signed}\n\tSigned by: {keypair.ss58_address}\n\tSignature: {sig.hex()}"
    )
    r = requests.post(
        f"{api}/is_live",
        json={"image": image_b64, "signature": signature},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("closeup", help="face close-up capture (photo of the screen)")
    ap.add_argument("--api", default="http://98.90.28.118:5001")
    ap.add_argument("--wallet", default="miner")
    ap.add_argument("--hotkey", default="yanez_hotkey")
    ap.add_argument("--margin", type=float, default=0.6)
    ap.add_argument("--save-crop", default=None)
    args = ap.parse_args()

    from PIL import Image
    img = Image.open(args.closeup).convert("RGB")

    crop = face_centered_crop(img, args.margin)
    if crop is None:
        print("crop:  NO FACE DETECTED — the grader crops the face region; "
              "a capture without a detectable face cannot be graded. Reshoot.")
        crop_verdict = None
    else:
        if args.save_crop:
            crop.save(args.save_crop)
        buf = io.BytesIO(); crop.save(buf, format="JPEG", quality=95)
        res = post_is_live(args.api, args.wallet, args.hotkey,
                           base64.b64encode(buf.getvalue()).decode())
        print(f"crop:  {json.dumps(res)}")
        crop_verdict = res

    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=95)
    res_full = post_is_live(args.api, args.wallet, args.hotkey,
                            base64.b64encode(buf.getvalue()).decode())
    print(f"full:  {json.dumps(res_full)}")

    # Human verdict line — the grader uses the CROP.
    if crop_verdict is not None:
        live = crop_verdict.get("is_live", crop_verdict.get("live"))
        if live is False:
            print("VERDICT: crop graded NOT-LIVE — this capture breaks PL V2. "
                  "Prefer submitting this one.")
        elif live is True:
            print("VERDICT: crop graded LIVE — did not break the model. A real, "
                  "well-shot replay still earns partial credit; submit if clean.")
        else:
            print(f"VERDICT: unrecognized response shape: {crop_verdict}")


if __name__ == "__main__":
    main()
