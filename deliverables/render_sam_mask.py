"""Render the MobileSAM pixel-mask vs bounding-box visual (read-only use of backend engine).

Nothing in backend/ is modified -- this script only imports the existing engine to
produce an authentic artifact for deliverables/captures/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\mnour\Downloads\StreetmindProject")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from backend.config import settings  # noqa: E402
from backend.vision_engine import ModelManager, StreetMindVisionEngineV3  # noqa: E402

TEST_IMAGE = ROOT / ".runtime" / "media" / "72b6ee43-a56b-4f61-9f4b-e7a996cfbaf5_original_3dd4ca5254.jpg"
OUT = ROOT / "deliverables" / "captures" / "xray_mobilesam_mask.png"

PALETTE = {
    "D00": (255, 179, 0),
    "D10": (255, 120, 60),
    "D20": (255, 60, 90),
    "D40": (240, 40, 40),
}


def main() -> int:
    img_bgr = cv2.imread(str(TEST_IMAGE))
    if img_bgr is None:
        raise SystemExit(f"cannot read {TEST_IMAGE}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    manager = ModelManager(settings)
    vision = StreetMindVisionEngineV3(manager, settings)
    payload, bundle = vision.inspect(
        img_rgb,
        image_name=TEST_IMAGE.name,
        mode="full_v3",
        conf_asphalt=0.25,
        conf_hazard=0.32,
        conf_open_vocab=0.28,
        use_segformer=True,
        use_hazards=True,
        use_arbitration=True,
        use_sam=True,
        enable_open_vocab=True,
    )

    masks = bundle["defect_masks"]
    defects = payload.get("asphalt_defects", [])
    print(f"masks={len(masks)} defects={len(defects)}")

    # the engine works on its own (possibly downscaled) frame -- masks are aligned to it
    base = np.asarray(bundle["original_rgb"]).copy()
    print(f"canvas={base.shape} mask0={masks[0].shape if masks else None}")

    # 1) semi-transparent pixel masks (MobileSAM refinement)
    overlay = base.copy()
    for i, m in enumerate(masks):
        code = defects[i].get("damage_code", "?") if i < len(defects) else "?"
        color = PALETTE.get(code, (0, 200, 255))
        sel = m.astype(bool)
        overlay[sel] = (0.45 * overlay[sel] + 0.55 * np.array(color, dtype=np.float32)).astype(np.uint8)
    blend = cv2.addWeighted(base, 0.30, overlay, 0.70, 0)

    # 2) bounding boxes (dashed-look double stroke) + labels
    for i, d in enumerate(defects):
        code = d.get("damage_code", "?")
        color = PALETTE.get(code, (0, 200, 255))
        x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
        cv2.rectangle(blend, (x1, y1), (x2, y2), (255, 255, 255), 4)
        cv2.rectangle(blend, (x1, y1), (x2, y2), color, 2)
        label = f"{code} box {d.get('road_area_pct', 0):.2f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        ty = max(0, y1 - th - 8)
        cv2.rectangle(blend, (x1, ty), (x1 + tw + 12, ty + th + 10), color, -1)
        cv2.putText(
            blend, label, (x1 + 6, ty + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (10, 10, 10), 2, cv2.LINE_AA,
        )

    # 3) caption bar
    h, w = blend.shape[:2]
    bar = np.full((64, w, 3), (17, 24, 39), dtype=np.uint8)
    cap = (
        f"MobileSAM pixel masks vs YOLO boxes  |  masks={len(masks)}  "
        f"box_damaged={payload.get('box_damaged_asphalt_pct')}%  "
        f"sam_refined={payload.get('damaged_asphalt_pct')}%  road_px={payload.get('road_coverage_pct')}%"
    )
    cv2.putText(bar, cap, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (235, 240, 245), 2, cv2.LINE_AA)

    out = np.vstack([bar, blend])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"saved {OUT} ({OUT.stat().st_size} bytes) size={out.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
