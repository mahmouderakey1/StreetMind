from __future__ import annotations

import os

os.environ["TQDM_DISABLE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import base64
import io
import shutil
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .benchmarks import ARBITRATION_RULES, CLASS_ENCYCLOPEDIA, MODEL_CATALOG
from .config import (
    install_safe_stdio,
    safe_log,
    sanitize_filename_stem,
    sanitize_filename_suffix,
    settings,
)

install_safe_stdio()

from .rag_engine import RagEngine
from .report_loader import EXPORTED_CHART_MAP, exported_chart_items, load_verified
from .schemas import ChatRequest, ReportRequest, RetrieveRequest
from .vision_engine import (
    ConvXRayExtractor,
    ModelManager,
    ModelUnavailableError,
    StreetMindVisionEngineV3,
    VideoProcessor,
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    install_safe_stdio()
    yield


app = FastAPI(
    title="StreetMind API",
    version=settings.version,
    description="Hybrid CV road inspection and domain-adapted hybrid RAG for StreetMind.",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for directory in (settings.assets_dir, settings.charts_dir, settings.gallery_dir, settings.reports_dir):
    directory.mkdir(parents=True, exist_ok=True)

VERIFIED = load_verified(reports_dir=settings.reports_dir, data_dir=settings.data_dir)

app.mount("/assets", StaticFiles(directory=str(settings.assets_dir)), name="assets")
app.mount("/media", StaticFiles(directory=str(settings.media_dir)), name="media")

manager = ModelManager(settings)
vision = StreetMindVisionEngineV3(manager, settings)
xray = ConvXRayExtractor(manager, settings)
video_processor = VideoProcessor(vision)
rag = RagEngine(settings)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _save_rgb(rgb: np.ndarray, stem: str, quality: int = 90) -> str:
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    safe_stem = sanitize_filename_stem(stem, fallback="image", max_len=64)
    settings.media_dir.mkdir(parents=True, exist_ok=True)
    name = f"{safe_stem}_{uuid.uuid4().hex[:10]}.jpg"
    img.save(settings.media_dir / name, format="JPEG", quality=quality)
    return name


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds the {settings.max_upload_mb} MB limit.",
        )
    return data


def _decode_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode the uploaded image: {exc}")


def _safe_stem(name: Optional[str], fallback: str = "image") -> str:
    return sanitize_filename_stem(name, fallback=fallback, max_len=48)


def _media_url(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    return f"/media/{name}"


def _record_inspection_error(prefix: str, exc: Exception) -> str:
    tb_text = traceback.format_exc()
    frames = traceback.extract_tb(exc.__traceback__)
    loc = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown:0"
    log_path = settings.runtime_dir / "last_error.log"
    try:
        settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"[{_now()}] {prefix} ({loc})\n{tb_text}\n", encoding="utf-8")
    except Exception:
        pass
    safe_log(f"[API] {prefix} ({loc}):\n{tb_text}")
    return f"{prefix} ({loc}): {exc}"


def _run_inspection(
    img_rgb: np.ndarray,
    image_name: str,
    mode: str,
    conf_asphalt: float,
    conf_hazard: float,
    conf_open_vocab: float,
    use_segformer: bool,
    use_hazards: bool,
    use_arbitration: bool,
    use_sam: bool,
    enable_open_vocab: bool,
) -> Dict[str, Any]:
    try:
        payload, vis_bundle = vision.inspect(
            img_rgb,
            image_name=image_name,
            conf_asphalt=conf_asphalt,
            conf_hazard=conf_hazard,
            conf_open_vocab=conf_open_vocab,
            mode=mode,
            use_segformer=use_segformer,
            use_hazards=use_hazards,
            use_arbitration=use_arbitration,
            use_sam=use_sam,
            enable_open_vocab=enable_open_vocab,
        )
        stem = _safe_stem(image_name, "inspection")
        original = vis_bundle["original_rgb"]
        final_look = vision.build_final_look_frame(payload, vis_bundle, min_width=min(max(original.shape[1], 768), 1280), add_hud=True)
        road_mask = vision.render_road_mask_overlay(vis_bundle)
        three_panel = vision.render_three_panel(payload, vis_bundle)

        overlays = {
            "original": _media_url(_save_rgb(original, f"{stem}_original")),
            "final_look": _media_url(_save_rgb(final_look, f"{stem}_final")),
            "road_mask": _media_url(_save_rgb(road_mask, f"{stem}_mask")),
            "three_panel": _media_url(_save_rgb(three_panel, f"{stem}_panel")),
        }
        return {"inspection": payload, "overlays": overlays, "final_look_rgb": final_look}
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        detail = _record_inspection_error("Inspection failed", exc)
        raise HTTPException(status_code=500, detail=detail)


def _array_to_b64(rgb: np.ndarray, quality: int = 88) -> str:
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _xray_metadata(result: Dict[str, Any]) -> Dict[str, Any]:
    preprocessing = result.get("preprocessing", {})
    return {
        "image_name": result["image_name"],
        "device": result["device"],
        "imgsz": result["imgsz"],
        "conv_layers_total": result["conv_layers_total"],
        "captured_layers": result["captured_layers"],
        "best_layer": result["best_layer"],
        "layers": result.get("layers", []),
        "preprocessing": {
            "original_shape": preprocessing.get("original_shape"),
            "letterbox_shape": preprocessing.get("letterbox_shape"),
        },
    }


def _xray_stages(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    stages: List[Dict[str, Any]] = []
    preprocessing = result.get("preprocessing", {}) or {}
    for key, label in (
        ("letterbox", "Letterbox input"),
        ("grayscale", "Grayscale"),
        ("edges", "Canny edges"),
    ):
        array = preprocessing.get(key)
        if array is not None:
            stages.append(
                {
                    "stage": key,
                    "label": label,
                    "kind": "preprocessing",
                    "image_b64": _array_to_b64(array),
                }
            )
    if result.get("heatmap") is not None:
        stages.append(
            {
                "stage": "best_conv_heatmap",
                "label": f"Best conv heatmap ({result.get('best_layer')})",
                "kind": "conv",
                "image_b64": _array_to_b64(result["heatmap"]),
            }
        )
    if result.get("contact_sheet") is not None:
        stages.append(
            {
                "stage": "conv_feature_maps",
                "label": "Captured conv feature maps",
                "kind": "conv",
                "image_b64": _array_to_b64(result["contact_sheet"]),
            }
        )
    if result.get("preprocessing_sheet") is not None:
        stages.append(
            {
                "stage": "preprocessing_sheet",
                "label": "Preprocessing and best conv sheet",
                "kind": "preprocessing",
                "image_b64": _array_to_b64(result["preprocessing_sheet"]),
            }
        )
    for layer in result.get("layers", []) or []:
        stages.append(
            {
                "stage": "conv_layer",
                "label": f"Conv layer {layer.get('layer')}",
                "kind": "conv",
                "layer": layer.get("layer"),
                "channels": layer.get("channels"),
                "spatial": layer.get("spatial"),
                "mean": layer.get("mean"),
                "std": layer.get("std"),
            }
        )
    return stages


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "StreetMind API",
        "version": settings.version,
        "docs": "/docs",
        "health": "/api/health",
        "status": "/api/status",
        "api_versions": ["/api", "/api/v1"],
        "endpoints": [
            "/api/inspect",
            "/api/inspect/xray",
            "/api/inspect/video",
            "/api/report",
            "/api/chat",
            "/api/retrieve",
            "/api/models",
            "/api/datasets",
            "/api/benchmarks",
            "/api/charts",
            "/api/gallery",
            "/api/v1/health",
            "/api/v1/benchmarks",
            "/api/v1/inspect/image",
            "/api/v1/report",
        ],
    }


@app.get("/api/health")
@app.get("/api/v1/health")
def health(warm: int = 0) -> Dict[str, Any]:
    if warm:
        try:
            rag.ensure_ready()
        except Exception:
            pass
        try:
            manager.ensure_core()
        except Exception:
            pass
    rag_status = rag.status()
    vision_status = manager.describe()
    fallback_reason = None
    if not settings.gemini_api_key:
        fallback_reason = "GEMINI_API_KEY is not set"
    elif not rag_status.get("gemini_available"):
        fallback_reason = rag_status.get("gemini_error") or "Gemini client initialization failed"
    elif rag_status.get("gemini_error"):
        fallback_reason = rag_status.get("gemini_error")
    return {
        "status": "ok",
        "service": "StreetMind API",
        "version": settings.version,
        "device": settings.device,
        "models_ready": manager.core_ready(),
        "models_loaded": manager.core_loaded,
        "simulation_allowed": settings.allow_simulation,
        "rag_ready": rag_status["loaded"],
        "knowledge_chunks": rag_status["chunks"],
        "retriever_backend": rag_status["backend"],
        "retriever_mode": rag_status.get("retriever_mode"),
        "retriever_fine_tuned": rag_status.get("retriever_mode") == "Fine-Tuned",
        "retriever_loaded": rag_status["dense_loaded"],
        "retriever_model": rag_status["dense_model"],
        "retriever_dir": str(settings.retriever_dir) if settings.retriever_dir else None,
        "weights": vision_status.get("weights"),
        "optional_models": vision_status.get("optional"),
        "errors": vision_status.get("errors"),
        "warm": bool(warm),
        "gemini_configured": bool(settings.gemini_api_key),
        "gemini_available": rag_status.get("gemini_available"),
        "gemini_model": rag_status.get("gemini_model"),
        "gemini_error": rag_status.get("gemini_error"),
        "fallback_reason": fallback_reason,
        "timestamp": _now(),
    }


@app.get("/api/status")
@app.get("/api/v1/status")
def status() -> Dict[str, Any]:
    return {
        "version": settings.version,
        "device": settings.device,
        "paths": settings.public_paths(),
        "vision": manager.describe(),
        "rag": rag.status(),
        "gemini_configured": bool(settings.gemini_api_key),
        "simulation_allowed": settings.allow_simulation,
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_video_frames": settings.max_video_frames,
        },
        "metrics_source": VERIFIED["source"],
        "timestamp": _now(),
    }


@app.get("/api/models")
@app.get("/api/v1/models")
def models() -> Dict[str, Any]:
    return {
        "catalog": MODEL_CATALOG,
        "class_encyclopedia": CLASS_ENCYCLOPEDIA,
        "arbitration_rules": ARBITRATION_RULES,
        "runtime": manager.describe(),
    }


@app.get("/api/datasets")
@app.get("/api/v1/datasets")
def datasets() -> Dict[str, Any]:
    return {
        "datasets": VERIFIED["cv"]["datasets"],
        "knowledge_base": VERIFIED["nlp"]["knowledge_base"],
        "class_encyclopedia": CLASS_ENCYCLOPEDIA,
    }


@app.get("/api/benchmarks")
@app.get("/api/v1/benchmarks")
def benchmarks() -> Dict[str, Any]:
    return {
        "source": VERIFIED["source"],
        "cv": VERIFIED["cv"],
        "nlp": VERIFIED["nlp"],
    }


@app.get("/api/benchmarks/cv")
@app.get("/api/v1/benchmarks/cv")
def benchmarks_cv() -> Dict[str, Any]:
    return {"source": VERIFIED["source"], "cv": VERIFIED["cv"]}


@app.get("/api/benchmarks/nlp")
@app.get("/api/v1/benchmarks/nlp")
def benchmarks_nlp() -> Dict[str, Any]:
    return {"source": VERIFIED["source"], "nlp": VERIFIED["nlp"]}


CHART_SPECS: Dict[str, Dict[str, Any]] = {
    "cv_map50": {
        "title": "CV mAP@50 by Model and Split",
        "labels": ["Asphalt VAL", "Asphalt TEST", "Hazards VAL", "Hazards TEST"],
        "values": [0.6683, 0.6590, 0.7191, 0.6558],
        "unit": "",
    },
    "cv_latency": {
        "title": "V3 Ablation Mean Latency (ms/img)",
        "labels": ["A: RDD Only", "B: Naive Merge", "C: +SegFormer", "D: Full V3"],
        "values": [34.4, 46.1, 117.2, 170.6],
        "unit": " ms",
    },
    "nlp_ndcg5": {
        "title": "NLP Retrieval NDCG@5 by System",
        "labels": ["A: BM25", "B: Dense", "C: Base Hybrid", "D: FT Dense", "E: FT Hybrid"],
        "values": [0.4941, 0.5473, 0.5890, 0.6457, 0.7044],
        "unit": "",
    },
    "sam_area": {
        "title": "SAM Damage-Area Refinement (percent of road)",
        "labels": ["Bounding Box", "MobileSAM"],
        "values": [34.06, 23.78],
        "unit": "%",
    },
    "rdd_annotations": {
        "title": "RDD 2022 Annotations by Class",
        "labels": ["D00", "D10", "D20", "D40"],
        "values": [18201, 8386, 7527, 7554],
        "unit": "",
    },
}

_CHART_PALETTE = [(0, 200, 230), (255, 160, 40), (255, 90, 120), (110, 220, 140), (170, 120, 255)]


def _chart_path(name: str) -> Path:
    return settings.charts_dir / f"{name}.png"


def _render_chart(name: str, spec: Dict[str, Any], force: bool = False) -> Path:
    path = _chart_path(name)
    if path.exists() and not force:
        return path
    width, height = 960, 540
    bg = (15, 20, 28)
    fg = (232, 238, 246)
    muted = (150, 168, 188)
    grid = (42, 52, 68)
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    title_font = _font(28)
    label_font = _font(17)
    value_font = _font(17)
    draw.text((32, 26), spec["title"], font=title_font, fill=fg)
    draw.line([(32, 78), (width - 32, 78)], fill=grid, width=2)
    labels = spec["labels"]
    values = [float(v) for v in spec["values"]]
    unit = spec.get("unit", "")
    max_value = max(values) if values else 1.0
    left, right = 300, width - 120
    top, bottom = 110, height - 50
    row_h = (bottom - top) / max(len(values), 1)
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * row_h
        draw.text((32, y + row_h / 2 - 10), str(label)[:30], font=label_font, fill=muted)
        bar_w = max(2.0, (value / max(max_value, 1e-6)) * (right - left))
        color = _CHART_PALETTE[i % len(_CHART_PALETTE)]
        draw.rounded_rectangle(
            [left, y + row_h * 0.20, left + bar_w, y + row_h * 0.80],
            radius=7,
            fill=color,
        )
        draw.text((left + bar_w + 10, y + row_h / 2 - 10), f"{value:,.2f}{unit}", font=value_font, fill=fg)
    draw.text((32, height - 30), "StreetMind V3 verified benchmarks", font=_font(14), fill=muted)
    image.save(path, format="PNG")
    return path


@app.get("/api/charts")
@app.get("/api/v1/charts")
def charts() -> Dict[str, Any]:
    items = []
    for name, spec in CHART_SPECS.items():
        items.append(
            {
                "name": name,
                "title": spec["title"],
                "labels": spec["labels"],
                "values": spec["values"],
                "unit": spec.get("unit", ""),
                "url": f"/api/charts/{name}.png",
                "source": "rendered",
            }
        )
    items.extend(exported_chart_items(settings.charts_dir))
    return {"charts": items}


@app.get("/api/charts/{name}.png")
@app.get("/api/v1/charts/{name}.png")
def chart_image(name: str):
    spec = CHART_SPECS.get(name)
    if spec:
        path = _render_chart(name, spec)
        return FileResponse(str(path), media_type="image/png")
    exported = EXPORTED_CHART_MAP.get(name)
    if exported:
        path = settings.charts_dir / exported["file"]
        if path.exists():
            return FileResponse(str(path), media_type="image/png")
    raise HTTPException(status_code=404, detail="Unknown chart.")


def _placeholder_card(item: Dict[str, Any], index: int) -> Path:
    path = settings.gallery_dir / f"card_{index:02d}.png"
    width, height = 420, 300
    bg = (16, 21, 29)
    fg = (235, 240, 247)
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    status = str(item.get("status", ""))
    colors = {
        "CLEAR_GOOD": (34, 160, 85),
        "MINOR_ADVISORY": (215, 155, 20),
        "MODERATE_WARNING": (230, 105, 25),
        "RED_FLAG_CRITICAL": (210, 35, 45),
    }
    accent = colors.get(status, (120, 130, 145))
    draw.rectangle([0, 0, width, 8], fill=accent)
    draw.text((20, 22), f"#{index:02d}", font=_font(30), fill=accent)
    draw.text((20, 66), str(item.get("category", "Gallery"))[:30], font=_font(20), fill=fg)
    draw.text((20, 102), str(item.get("image", ""))[:36], font=_font(15), fill=(165, 182, 200))
    draw.text((20, 160), status.replace("_", " "), font=_font(18), fill=accent)
    draw.text((20, 196), f"Health: {float(item.get('health', 0.0)):.1f}/100", font=_font(16), fill=fg)
    draw.text((20, 224), f"Damaged asphalt: {float(item.get('damaged_pct', 0.0)):.2f}%", font=_font(16), fill=fg)
    draw.text(
        (20, 252),
        f"Asphalt {item.get('asphalt', 0)} · Hazards {item.get('hazards', 0)} · {float(item.get('latency_ms', 0.0)):.0f} ms",
        font=_font(14),
        fill=(165, 182, 200),
    )
    draw.text((20, 274), "StreetMind V3 · illustrative tile", font=_font(12), fill=(110, 125, 145))
    image.save(path, format="PNG")
    return path


def _resolve_gallery_image(index: int, image_name: str) -> Optional[Path]:
    stem = Path(image_name).stem
    if not stem:
        return None
    if index:
        matches = sorted(settings.gallery_dir.glob(f"{index:02d}_*.png"))
        if matches:
            return matches[0]
    for extension in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = settings.gallery_dir / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    for candidate in settings.gallery_dir.glob("*.png"):
        if candidate.name == "contact_sheet.png" or candidate.name.startswith("card_"):
            continue
        if stem.lower() in candidate.stem.lower():
            return candidate
    for root in (settings.data_dir, settings.root):
        for extension in (".png", ".jpg", ".jpeg", ".webp"):
            candidate = root / f"{stem}{extension}"
            if candidate.exists():
                return candidate
    return None


def _gallery_items(force_cards: bool = False) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for index, item in enumerate(VERIFIED["cv"]["gallery_summary"], start=1):
        image_name = str(item.get("image", ""))
        resolved = None if force_cards else _resolve_gallery_image(index, image_name)
        if resolved is not None:
            if resolved.parent == settings.gallery_dir:
                url = f"/assets/gallery/{resolved.name}"
            else:
                try:
                    target = settings.gallery_dir / resolved.name
                    if not target.exists():
                        shutil.copy2(resolved, target)
                    url = f"/assets/gallery/{target.name}"
                except Exception:
                    url = None
        else:
            card = _placeholder_card(item, index)
            url = f"/assets/gallery/{card.name}"
        enriched = dict(item)
        enriched["url"] = url
        enriched["image_available"] = resolved is not None
        enriched["resolved_name"] = resolved.name if resolved is not None else None
        items.append(enriched)
    return items


@app.get("/api/gallery")
@app.get("/api/v1/gallery")
def gallery() -> Dict[str, Any]:
    items = _gallery_items()
    return {"count": len(items), "items": items}


@app.get("/api/gallery/contact-sheet")
@app.get("/api/v1/gallery/contact-sheet")
def gallery_contact_sheet(refresh: int = 0) -> Dict[str, Any]:
    items = _gallery_items()
    path = settings.gallery_dir / "contact_sheet.png"
    if refresh or not path.exists():
        cols, rows = 4, 4
        tile_w, tile_h = 420, 300
        pad = 14
        sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * tile_h + (rows + 1) * pad), (9, 13, 19))
        for i, item in enumerate(items[: cols * rows]):
            tile = None
            url = str(item.get("url") or "")
            candidate = settings.gallery_dir / Path(url).name if url else None
            if candidate is not None and candidate.exists():
                try:
                    tile = Image.open(candidate).convert("RGB").resize((tile_w, tile_h))
                except Exception:
                    tile = None
            if tile is None:
                card = _placeholder_card(item, i + 1)
                tile = Image.open(card).convert("RGB").resize((tile_w, tile_h))
            x = pad + (i % cols) * (tile_w + pad)
            y = pad + (i // cols) * (tile_h + pad)
            sheet.paste(tile, (x, y))
        sheet.save(path, format="PNG")
    return {"url": "/assets/gallery/contact_sheet.png", "count": len(items)}


@app.post("/api/inspect")
@app.post("/api/v1/inspect")
@app.post("/api/v1/inspect/image")
async def inspect_image(
    file: UploadFile = File(...),
    mode: str = Form("full"),
    conf_asphalt: float = Form(0.25),
    conf_hazard: float = Form(0.32),
    conf_open_vocab: float = Form(0.28),
    use_segformer: bool = Form(True),
    use_hazards: bool = Form(True),
    use_arbitration: bool = Form(True),
    use_sam: bool = Form(True),
    enable_open_vocab: bool = Form(True),
    extract_xray: bool = Form(False),
    xray_imgsz: int = Form(768),
) -> Dict[str, Any]:
    data = await _read_upload(file)
    img_rgb = _decode_image(data)
    image_name = file.filename or "uploaded_image.jpg"
    result = _run_inspection(
        img_rgb,
        image_name=image_name,
        mode=mode,
        conf_asphalt=conf_asphalt,
        conf_hazard=conf_hazard,
        conf_open_vocab=conf_open_vocab,
        use_segformer=use_segformer,
        use_hazards=use_hazards,
        use_arbitration=use_arbitration,
        use_sam=use_sam,
        enable_open_vocab=enable_open_vocab,
    )
    final_look_rgb = result.pop("final_look_rgb", None)
    if final_look_rgb is not None:
        result["final_look_b64"] = _array_to_b64(final_look_rgb)
    if extract_xray:
        try:
            xray_result = xray.extract(img_rgb, image_name=image_name, imgsz=int(xray_imgsz))
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            detail = _record_inspection_error("X-Ray extraction failed", exc)
            raise HTTPException(status_code=500, detail=detail)
        result["xray"] = _xray_metadata(xray_result)
        result["xray_stages"] = _xray_stages(xray_result)
    return result


@app.post("/api/inspect/xray")
@app.post("/api/v1/inspect/xray")
async def inspect_xray(
    file: UploadFile = File(...),
    imgsz: int = Form(768),
) -> Dict[str, Any]:
    data = await _read_upload(file)
    img_rgb = _decode_image(data)
    try:
        result = xray.extract(img_rgb, image_name=file.filename or "uploaded_image.jpg", imgsz=int(imgsz))
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        detail = _record_inspection_error("X-Ray extraction failed", exc)
        raise HTTPException(status_code=500, detail=detail)

    stem = _safe_stem(file.filename, "xray")
    overlays = {
        "original": _media_url(_save_rgb(result["original"], f"{stem}_xray_original")),
        "heatmap": _media_url(_save_rgb(result["heatmap"], f"{stem}_xray_heatmap")),
        "contact_sheet": _media_url(_save_rgb(result["contact_sheet"], f"{stem}_xray_layers")),
        "preprocessing_sheet": _media_url(_save_rgb(result["preprocessing_sheet"], f"{stem}_xray_prep")),
    }
    return {
        "xray": _xray_metadata(result),
        "overlays": overlays,
    }


@app.post("/api/inspect/video")
@app.post("/api/v1/inspect/video")
async def inspect_video(
    file: UploadFile = File(...),
    mode: str = Form("full"),
    sample_fps: float = Form(1.0),
    max_frames: int = Form(0),
    conf_asphalt: float = Form(0.25),
    conf_hazard: float = Form(0.32),
    conf_open_vocab: float = Form(0.28),
    use_segformer: bool = Form(True),
    use_hazards: bool = Form(True),
    use_arbitration: bool = Form(True),
    use_sam: bool = Form(True),
    enable_open_vocab: bool = Form(True),
    make_video: bool = Form(True),
) -> Dict[str, Any]:
    data = await _read_upload(file)
    suffix = sanitize_filename_suffix(file.filename, default=".mp4")
    upload_name = f"{_safe_stem(file.filename, 'video')}_{uuid.uuid4().hex[:8]}{suffix}"
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    upload_path = settings.uploads_dir / upload_name
    upload_path.write_bytes(data)
    try:
        result = video_processor.process(
            upload_path,
            max_frames=int(max_frames) if int(max_frames) > 0 else None,
            sample_fps=float(sample_fps),
            mode=mode,
            conf_asphalt=conf_asphalt,
            conf_hazard=conf_hazard,
            conf_open_vocab=conf_open_vocab,
            use_segformer=use_segformer,
            use_hazards=use_hazards,
            use_arbitration=use_arbitration,
            use_sam=use_sam,
            enable_open_vocab=enable_open_vocab,
            make_video=make_video,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        detail = _record_inspection_error("Video inspection failed", exc)
        raise HTTPException(status_code=500, detail=detail)

    stem = _safe_stem(file.filename, "video")
    summary = dict(result["summary"])
    overlays = {
        "contact_sheet": _media_url(_save_rgb(result["contact_sheet"], f"{stem}_video_contact")),
        "worst_final_look": _media_url(
            _save_rgb(result["worst_final_look"], f"{stem}_video_worst")
        ) if result.get("worst_final_look") is not None else None,
        "worst_original": _media_url(
            _save_rgb(result["worst_original"], f"{stem}_video_worst_original")
        ) if result.get("worst_original") is not None else None,
        "sampled_video": _media_url(summary.get("sampled_video")),
    }
    return {
        "summary": summary,
        "timeline": result["timeline"],
        "representative_payload": result.get("representative_payload"),
        "overlays": overlays,
    }


@app.post("/api/report")
@app.post("/api/v1/report")
def report(request: ReportRequest) -> Dict[str, Any]:
    if not isinstance(request.inspection, dict) or not request.inspection:
        raise HTTPException(status_code=400, detail="A non-empty inspection payload is required.")
    return rag.generate_report(request.inspection, lang=request.lang, top_k=request.top_k)


@app.post("/api/chat")
@app.post("/api/v1/chat")
def chat(request: ChatRequest) -> Dict[str, Any]:
    history = [{"role": turn.role, "content": turn.content} for turn in request.history]
    return rag.chat(request.message, lang=request.lang, history=history, top_k=request.top_k)


@app.post("/api/retrieve")
@app.post("/api/v1/retrieve")
def retrieve(request: RetrieveRequest) -> Dict[str, Any]:
    return rag.retrieve(request.query, top_k=request.top_k, lang=request.lang)


@app.get("/api/knowledge/classes")
@app.get("/api/v1/knowledge/classes")
def knowledge_classes() -> Dict[str, Any]:
    return {"classes": CLASS_ENCYCLOPEDIA, "arbitration_rules": ARBITRATION_RULES}
