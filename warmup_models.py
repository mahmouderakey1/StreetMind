from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from backend.config import settings  # noqa: E402
from backend.rag_engine import RagEngine  # noqa: E402
from backend.vision_engine import OPEN_VOCAB_PROMPTS, ModelManager  # noqa: E402


def _status(name: str, ok: bool, detail: str, elapsed: float) -> None:
    mark = "OK" if ok else "WARN"
    print(f"[{mark}] {name}: {detail} ({elapsed:.2f}s)", flush=True)


def warmup(device: str, include_retriever: bool, include_segformer: bool, include_sam: bool, include_yolo_world: bool) -> int:
    print("=" * 72, flush=True)
    print("StreetMind model warmup", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Models dir: {settings.models_dir}", flush=True)
    print("=" * 72, flush=True)

    manager = ModelManager(settings)
    if device:
        manager.device = device

    failures = 0

    t0 = time.time()
    try:
        manager.ensure_core()
        _status("Core YOLO", True, f"road={settings.road_weights} | hazards={settings.hazard_weights}", time.time() - t0)
    except Exception as exc:
        failures += 1
        _status("Core YOLO", False, str(exc), time.time() - t0)

    if include_segformer:
        t0 = time.time()
        ok = manager.ensure_segformer()
        detail = "cached/local SegFormer-B2 ready" if ok else manager.errors.get("segformer", "unavailable")
        if ok:
            local_dir = settings.models_dir / "segformer-b2-finetuned-cityscapes-1024-1024"
            try:
                if not (local_dir / "config.json").exists():
                    print(f"[INFO] Saving SegFormer-B2 to {local_dir} for offline use...", flush=True)
                    local_dir.mkdir(parents=True, exist_ok=True)
                    manager.seg_processor.save_pretrained(local_dir)
                    manager.seg_model.save_pretrained(local_dir)
                    detail = f"saved local copy to {local_dir}"
                else:
                    detail = f"local copy ready at {local_dir}"
            except Exception as exc:
                detail = f"loaded (local save skipped: {exc})"
        else:
            failures += 1
        _status("SegFormer-B2", ok, detail, time.time() - t0)

    if include_sam:
        t0 = time.time()
        ok = manager.ensure_sam()
        detail = str(settings.mobile_sam_path) if ok else manager.errors.get("mobile_sam", "unavailable")
        if not ok:
            failures += 1
        _status("MobileSAM", ok, detail, time.time() - t0)

    if include_yolo_world:
        t0 = time.time()
        ok = manager.ensure_open_vocab()
        detail = f"{settings.yolo_world_path} (prompts cached: {len(OPEN_VOCAB_PROMPTS)})" if ok else manager.errors.get("yolo_world", "unavailable")
        if not ok:
            failures += 1
        _status("YOLO-World", ok, detail, time.time() - t0)

    if include_retriever:
        t0 = time.time()
        try:
            rag = RagEngine(settings)
            status = rag.ensure_ready()
            ok = bool(status.get("loaded")) and not status.get("load_error")
            detail = (
                f"mode={status.get('retriever_mode')} backend={status.get('dense_backend')} "
                f"model={status.get('dense_model')} chunks={status.get('chunks')}"
            )
            if not ok:
                failures += 1
            _status("Retriever", ok, detail, time.time() - t0)
        except Exception as exc:
            failures += 1
            _status("Retriever", False, str(exc), time.time() - t0)

    print("=" * 72, flush=True)
    print(f"Warmup finished with {failures} issue(s).", flush=True)
    print("No model downloads should occur during live HTTP inspection requests after this.", flush=True)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download/cache StreetMind models for offline demos.")
    parser.add_argument("--device", default=str(settings.device), help="cpu, cuda, cuda:0, or auto-resolved device")
    parser.add_argument("--skip-retriever", action="store_true")
    parser.add_argument("--skip-segformer", action="store_true")
    parser.add_argument("--skip-sam", action="store_true")
    parser.add_argument("--skip-yolo-world", action="store_true")
    args = parser.parse_args()

    return warmup(
        device=args.device,
        include_retriever=not args.skip_retriever,
        include_segformer=not args.skip_segformer,
        include_sam=not args.skip_sam,
        include_yolo_world=not args.skip_yolo_world,
    )


if __name__ == "__main__":
    raise SystemExit(main())
