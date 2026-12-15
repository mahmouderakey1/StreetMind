"""Phase 2A: live FastAPI Full-V3 inspection capture + X-Ray decode + grounded RAG outputs."""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8000"
OUT = Path(r"C:\Users\mnour\Downloads\StreetmindProject\deliverables\captures")
OUT.mkdir(parents=True, exist_ok=True)

TEST_IMAGE = Path(
    r"C:\Users\mnour\Downloads\StreetmindProject\.runtime\media"
    r"\72b6ee43-a56b-4f61-9f4b-e7a996cfbaf5_original_3dd4ca5254.jpg"
)


def post_multipart(url: str, fields: dict, files: dict | None = None, timeout: int = 600):
    import uuid

    boundary = uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    if files:
        for k, (fname, data) in files.items():
            body += (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                f"filename=\"{fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            ).encode()
            body += data
            body += b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url, data=bytes(body), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict, timeout: int = 300):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(url: str, timeout: int = 120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def save_b64(text: str, path: Path) -> None:
    raw = text.split(",", 1)[-1] if text.startswith("data:") else text
    path.write_bytes(base64.b64decode(raw))
    print(f"  saved {path.name} ({path.stat().st_size} bytes)")


def main() -> int:
    print(f"test image: {TEST_IMAGE} exists={TEST_IMAGE.exists()}")
    data = TEST_IMAGE.read_bytes()

    print("\n[1] POST /api/v1/inspect/image (mode=full_v3, extract_xray=true)")
    res = post_multipart(
        f"{API}/api/v1/inspect/image",
        fields={
            "mode": "full_v3",
            "extract_xray": "true",
            "xray_imgsz": "768",
            "use_segformer": "true",
            "use_hazards": "true",
            "use_arbitration": "true",
            "use_sam": "true",
            "enable_open_vocab": "true",
        },
        files={"file": (TEST_IMAGE.name, data)},
        timeout=1200,
    )
    (OUT / "live_inspection_result.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  inspection keys:", sorted(res.keys()))

    # ---- xray stages (base64) ----
    stage_map = {
        "letterbox": "xray_input_preprocessed.png",
        "grayscale": "xray_input_grayscale.png",
        "edges": "xray_input_edges.png",
        "best_conv_heatmap": "xray_activation_heatmap.png",
        "conv_feature_maps": "xray_conv_feature_maps.png",
        "preprocessing_sheet": "xray_preprocessing_sheet.png",
    }
    print("\n[2] decoding xray_stages")
    for st in res.get("xray_stages", []):
        name = stage_map.get(st.get("stage"))
        if name and st.get("image_b64"):
            save_b64(st["image_b64"], OUT / name)
        else:
            print(f"  (skip stage {st.get('stage')} kind={st.get('kind')})")

    # ---- overlays (http urls) ----
    overlay_map = {
        "final_look": "xray_final_look.png",
        "road_mask": "xray_segformer_mask.png",
        "three_panel": "xray_arbitration_diff.png",
        "original": "xray_original.png",
    }
    print("\n[3] downloading overlays")
    for key, name in overlay_map.items():
        url = res.get("overlays", {}).get(key)
        if not url:
            print(f"  (missing overlay {key})")
            continue
        raw = get(f"{API}{url}")
        (OUT / name).write_bytes(raw)
        print(f"  saved {name} ({len(raw)} bytes) <- {url}")

    if res.get("final_look_b64"):
        save_b64(res["final_look_b64"], OUT / "xray_final_look_hud_b64.jpg")

    # ---- payload summary ----
    insp = res.get("inspection", {})
    print("\n[4] inspection payload top keys:", sorted(insp.keys()))
    for k in ("engine_mode", "road_status", "road_health_index", "road_coverage_pct",
              "damaged_asphalt_pct", "segmentation_mode", "image_name", "total_detections"):
        if k in insp:
            print(f"   {k} = {insp[k]}")
    (OUT / "live_inspection_payload_summary.json").write_text(
        json.dumps({k: v for k, v in insp.items()
                    if k not in ("detections", "boxes", "annotations")},
                   indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    # ---- report EN / AR ----
    print("\n[5] POST /api/v1/report (en, ar)")
    for lang in ("en", "ar"):
        try:
            rep = post_json(f"{API}/api/v1/report", {"inspection": insp, "lang": lang, "top_k": 5})
            (OUT / f"live_report_{lang}.json").write_text(
                json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"  report[{lang}] keys={sorted(rep.keys())}")
        except Exception as exc:
            print(f"  report[{lang}] FAILED: {exc}")

    # ---- chat ----
    print("\n[6] POST /api/v1/chat")
    try:
        chat = post_json(
            f"{API}/api/v1/chat",
            {
                "message": "Which defect on this road needs the fastest repair, and which standard applies?",
                "lang": "en",
                "top_k": 5,
                "history": [],
            },
        )
        (OUT / "live_chat.json").write_text(
            json.dumps(chat, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("  chat keys:", sorted(chat.keys()))
    except Exception as exc:
        print(f"  chat FAILED: {exc}")

    print("\nDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
