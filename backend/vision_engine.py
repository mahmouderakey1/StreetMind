from __future__ import annotations

import hashlib
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import AppConfig, safe_log, sanitize_filename_stem, settings


class ModelUnavailableError(RuntimeError):
    pass


OPEN_VOCAB_PROMPTS = [
    "traffic cone",
    "road barrier",
    "car tire",
    "cardboard box",
    "large rock",
    "fallen tree branch",
    "sand pile",
    "stray animal",
]

SEGFORMER_MODEL_ID = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
SEGFORMER_LOCAL_DIRNAME = "segformer-b2-finetuned-cityscapes-1024-1024"
CPU_MAX_IMAGE_WIDTH = 960
CPU_SEGFORMER_SIZE = 512
CPU_OPEN_VOCAB_IMGSZ = 512
CPU_MAX_SAM_PROMPTS = 10

ASPHALT_META = {
    "D00": {"name": "Longitudinal Crack", "weight": 1.0, "color": (255, 215, 0)},
    "D10": {"name": "Transverse Crack", "weight": 1.2, "color": (255, 155, 0)},
    "D20": {"name": "Alligator Crack", "weight": 2.4, "color": (255, 85, 25)},
    "D40": {"name": "Pothole", "weight": 3.5, "color": (235, 35, 35)},
}

HAZARD_META = {
    "manhole": {"display": "Manhole", "weight": 2.4, "road_bound": True, "color": (175, 70, 255)},
    "speed_bump": {"display": "Speed Bump", "weight": 1.2, "road_bound": True, "color": (0, 215, 255)},
    "water_puddle": {"display": "Water Puddle", "weight": 2.0, "road_bound": True, "color": (45, 145, 255)},
    "road_obstacle": {"display": "Road Obstacle", "weight": 3.0, "road_bound": True, "color": (255, 35, 145)},
    "damaged_infrastructure": {"display": "Damaged Infra", "weight": 2.6, "road_bound": False, "color": (255, 110, 185)},
}

OPEN_VOCAB_COLOR = (55, 235, 115)

STATUS_BADGE_COLORS = {
    "CLEAR_GOOD": (34, 160, 85),
    "MINOR_ADVISORY": (215, 155, 20),
    "MODERATE_WARNING": (230, 105, 25),
    "RED_FLAG_CRITICAL": (210, 35, 45),
}


def read_rgb(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), dtype=np.uint8)
        if image.shape[2] == 3:
            return np.ascontiguousarray(image.copy(), dtype=np.uint8)
        if image.shape[2] == 4:
            return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGB), dtype=np.uint8)
        raise ValueError(f"Unsupported image shape: {image.shape}")
    path = Path(image)
    if not path.exists():
        raise FileNotFoundError(f"Could not read image: {image}")
    try:
        raw_bytes = path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except Exception:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def resize_max_width(image: np.ndarray, max_width: int = 1280) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / float(w)
    return cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


class ModelManager:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.device = cfg.device
        self.lock = threading.RLock()
        self.road_model = None
        self.hazard_model = None
        self.seg_processor = None
        self.seg_model = None
        self.sam_model = None
        self.ov_model = None
        self.ov_cached_prompts: Optional[Tuple[str, ...]] = None
        self.core_loaded = False
        self.optional_loaded: set[str] = set()
        self.errors: Dict[str, str] = {}

    def core_ready(self) -> bool:
        return bool(self.cfg.road_weights and self.cfg.hazard_weights)

    def ensure_core(self) -> None:
        if not self.core_ready():
            missing = []
            if not self.cfg.road_weights:
                missing.append("road_damage_best.pt")
            if not self.cfg.hazard_weights:
                missing.append("street_hazards_best.pt")
            raise ModelUnavailableError(
                "Missing required closed-set weights: " + ", ".join(missing) +
                f". Place them in {self.cfg.models_dir}."
            )
        with self.lock:
            if self.core_loaded:
                return
            try:
                t0 = time.time()
                from ultralytics import YOLO, settings as ultra_settings

                try:
                    ultra_settings.update({"wandb": False, "mlflow": False, "tensorboard": False})
                except Exception:
                    pass
                safe_log(f"[ModelManager] Loading core YOLO models on {self.device}...")
                self.road_model = YOLO(str(self.cfg.road_weights), verbose=False)
                self.hazard_model = YOLO(str(self.cfg.hazard_weights), verbose=False)
                self.core_loaded = True
                self.errors.pop("core", None)
                safe_log(f"[ModelManager] Core YOLO models ready in {time.time() - t0:.2f}s")
            except Exception as exc:
                self.core_loaded = False
                self.errors["core"] = str(exc)
                raise

    def ensure_segformer(self) -> bool:
        with self.lock:
            if self.seg_model is not None:
                return True
            try:
                t0 = time.time()
                from transformers.models.auto.image_processing_auto import AutoImageProcessor
                from transformers.models.auto.modeling_auto import AutoModelForSemanticSegmentation
                try:
                    from transformers.utils import logging as hf_logging

                    hf_logging.disable_progress_bar()
                except Exception:
                    pass

                local_dir = self.cfg.models_dir / SEGFORMER_LOCAL_DIRNAME
                has_local = (
                    (local_dir / "config.json").exists()
                    and (local_dir / "preprocessor_config.json").exists()
                    and (
                        (local_dir / "model.safetensors").exists()
                        or (local_dir / "pytorch_model.bin").exists()
                    )
                )
                if has_local:
                    source = str(local_dir)
                    processor = AutoImageProcessor.from_pretrained(source, local_files_only=True)
                    model = AutoModelForSemanticSegmentation.from_pretrained(source, local_files_only=True)
                else:
                    try:
                        source = f"{SEGFORMER_MODEL_ID} (local cache)"
                        processor = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL_ID, local_files_only=True)
                        model = AutoModelForSemanticSegmentation.from_pretrained(
                            SEGFORMER_MODEL_ID, local_files_only=True
                        )
                    except Exception:
                        source = f"{SEGFORMER_MODEL_ID} (download)"
                        safe_log(f"[ModelManager] Downloading SegFormer-B2 ({SEGFORMER_MODEL_ID})...")
                        processor = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
                        model = AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER_MODEL_ID)
                model = model.to(self.device).eval()
                self.seg_processor = processor
                self.seg_model = model
                self.optional_loaded.add("segformer")
                self.errors.pop("segformer", None)
                safe_log(f"[ModelManager] SegFormer-B2 ready in {time.time() - t0:.2f}s ({source})")
                return True
            except Exception as exc:
                self.errors["segformer"] = str(exc)
                safe_log(f"[ModelManager] SegFormer-B2 load failed: {exc}")
                return False

    def ensure_sam(self) -> bool:
        with self.lock:
            if self.sam_model is not None:
                return True
            try:
                t0 = time.time()
                from ultralytics import SAM

                candidate = Path(self.cfg.mobile_sam_path)
                if not candidate.is_absolute():
                    local = self.cfg.models_dir / candidate
                    if local.exists():
                        candidate = local
                safe_log(f"[ModelManager] Loading MobileSAM from {candidate}...")
                self.sam_model = SAM(str(candidate))
                self.optional_loaded.add("mobile_sam")
                self.errors.pop("mobile_sam", None)
                safe_log(f"[ModelManager] MobileSAM ready in {time.time() - t0:.2f}s")
                return True
            except Exception as exc:
                self.errors["mobile_sam"] = str(exc)
                safe_log(f"[ModelManager] MobileSAM load failed: {exc}")
                return False

    def ensure_open_vocab(self) -> bool:
        with self.lock:
            prompts = list(OPEN_VOCAB_PROMPTS)
            prompts_key = tuple(prompts)
            if self.ov_model is not None:
                if self.ov_cached_prompts != prompts_key:
                    self.ov_model.set_classes(prompts)
                    self.ov_cached_prompts = prompts_key
                return True
            try:
                t0 = time.time()
                import torch
                from ultralytics import YOLOWorld

                candidate = Path(self.cfg.yolo_world_path)
                if not candidate.is_absolute():
                    local = self.cfg.models_dir / candidate
                    if local.exists():
                        candidate = local
                model = YOLOWorld(str(candidate), verbose=False)
                cache_path = candidate.parent / f"{candidate.stem}_prompts_cache.pt"
                loaded_from_cache = False
                if cache_path.exists():
                    try:
                        try:
                            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
                        except TypeError:
                            cached = torch.load(cache_path, map_location="cpu")
                        if (
                            isinstance(cached, dict)
                            and list(cached.get("prompts", [])) == prompts
                            and cached.get("txt_feats") is not None
                        ):
                            model.model.txt_feats = cached["txt_feats"].to(self.device)
                            model.model.model[-1].nc = len(prompts)
                            model.model.names = list(prompts)
                            loaded_from_cache = True
                    except Exception:
                        loaded_from_cache = False

                if not loaded_from_cache:
                    model.set_classes(prompts)
                    txt_feats = getattr(getattr(model, "model", None), "txt_feats", None)
                    if txt_feats is not None and cache_path.parent.exists():
                        try:
                            torch.save({"prompts": prompts, "txt_feats": txt_feats.detach().cpu()}, cache_path)
                        except Exception:
                            pass

                self.ov_model = model
                self.ov_cached_prompts = prompts_key
                self.optional_loaded.add("yolo_world")
                self.errors.pop("yolo_world", None)
                cache_note = "cached prompt embeddings" if loaded_from_cache else "encoded CLIP embeddings"
                safe_log(f"[ModelManager] YOLO-World ready in {time.time() - t0:.2f}s ({cache_note})")
                return True
            except Exception as exc:
                self.errors["yolo_world"] = str(exc)
                safe_log(f"[ModelManager] YOLO-World load failed: {exc}")
                return False

    def describe(self) -> dict:
        return {
            "device": self.device,
            "core_ready": self.core_ready(),
            "core_loaded": self.core_loaded,
            "weights": {
                "road_damage": str(self.cfg.road_weights) if self.cfg.road_weights else None,
                "street_hazards": str(self.cfg.hazard_weights) if self.cfg.hazard_weights else None,
            },
            "optional": {
                "segformer": "segformer" in self.optional_loaded,
                "mobile_sam": "mobile_sam" in self.optional_loaded,
                "yolo_world": "yolo_world" in self.optional_loaded,
            },
            "optional_weights": {
                "mobile_sam": str(self.cfg.mobile_sam_path),
                "yolo_world": str(self.cfg.yolo_world_path),
            },
            "errors": dict(self.errors),
            "simulation_available": self.cfg.allow_simulation,
        }


class StreetMindVisionEngineV3:
    def __init__(self, manager: ModelManager, cfg: AppConfig = settings):
        self.manager = manager
        self.cfg = cfg
        self.device = cfg.device

    @property
    def road_model(self):
        return self.manager.road_model

    @property
    def hazard_model(self):
        return self.manager.hazard_model

    @property
    def seg_processor(self):
        return self.manager.seg_processor

    @property
    def seg_model(self):
        return self.manager.seg_model

    @property
    def sam_model(self):
        return self.manager.sam_model

    @property
    def ov_model(self):
        return self.manager.ov_model

    @staticmethod
    def _overlap_metrics(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        iou = inter / max(area_a + area_b - inter, 1e-6)
        iomin = inter / max(min(area_a, area_b), 1e-6)
        return iou, iomin

    @staticmethod
    def _mask_overlap_ratio(box_xyxy, mask_u8):
        h, w = mask_u8.shape
        x1 = max(0, min(w - 1, int(box_xyxy[0])))
        y1 = max(0, min(h - 1, int(box_xyxy[1])))
        x2 = max(x1 + 1, min(w, int(box_xyxy[2])))
        y2 = max(y1 + 1, min(h, int(box_xyxy[3])))
        roi = mask_u8[y1:y2, x1:x2]
        return float(roi.mean()) if roi.size > 0 else 0.0

    @staticmethod
    def _spatial_location(box_xyxy, img_w, img_h):
        xc = ((box_xyxy[0] + box_xyxy[2]) / 2.0) / max(img_w, 1)
        y2 = box_xyxy[3] / max(img_h, 1)
        lane = "Left Lane" if xc < 0.35 else ("Right Lane" if xc > 0.65 else "Center Lane")
        dist = "Near Vehicle" if y2 > 0.72 else ("Mid-Range" if y2 > 0.45 else "Far Ahead")
        return f"{lane} ({dist})"

    def _segment_asphalt(self, img_rgb):
        import torch
        import torch.nn.functional as F

        h, w = img_rgb.shape[:2]
        if self.device == "cpu":
            seg_rgb = (
                cv2.resize(img_rgb, (CPU_SEGFORMER_SIZE, CPU_SEGFORMER_SIZE), interpolation=cv2.INTER_AREA)
                if (h != CPU_SEGFORMER_SIZE or w != CPU_SEGFORMER_SIZE)
                else img_rgb
            )
            pil_img = Image.fromarray(seg_rgb)
            inputs = self.seg_processor(
                images=pil_img,
                size={"height": CPU_SEGFORMER_SIZE, "width": CPU_SEGFORMER_SIZE},
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.seg_model(**inputs).logits
                up_logits = F.interpolate(
                    logits,
                    size=(CPU_SEGFORMER_SIZE, CPU_SEGFORMER_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )
                pred_seg_small = up_logits.argmax(dim=1)[0].cpu().numpy()
            road_mask_small = (pred_seg_small == 0).astype(np.uint8)
            road_mask = (
                cv2.resize(road_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
                if (h != CPU_SEGFORMER_SIZE or w != CPU_SEGFORMER_SIZE)
                else road_mask_small
            )
        else:
            pil_img = Image.fromarray(img_rgb)
            inputs = self.seg_processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.seg_model(**inputs).logits
                up_logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                pred_seg = up_logits.argmax(dim=1)[0].cpu().numpy()
            road_mask = (pred_seg == 0).astype(np.uint8)
        coverage_pct = float(road_mask.mean() * 100.0)
        mode = "SegFormer_Asphalt" if coverage_pct >= 5.0 else "Fallback_CloseUp"
        kernel = np.ones((15, 15), np.uint8)
        dilated_mask = cv2.dilate(road_mask, kernel, iterations=1)
        return road_mask, dilated_mask, round(coverage_pct, 2), mode

    def _arbitrate_asphalt_vs_hazards(self, asphalt_raw, hazards_raw):
        suppressed_asphalt = set()
        suppressed_hazards = set()
        arbitration_events = []
        compound_links = []

        for ai, a in enumerate(asphalt_raw):
            if ai in suppressed_asphalt:
                continue
            for hi, hz in enumerate(hazards_raw):
                if hi in suppressed_hazards:
                    continue
                iou, iomin = self._overlap_metrics(a["xyxy"], hz["xyxy"])
                if iou < 0.15 and iomin < 0.45:
                    continue
                a_code, h_type = a["code"], hz["hazard_type"]

                if h_type == "manhole" and a_code in {"D40", "D20"} and (iou >= 0.35 or iomin >= 0.60):
                    if hz["conf"] >= 0.38 or hz["conf"] >= a["conf"] - 0.10:
                        suppressed_asphalt.add(ai)
                        arbitration_events.append({
                            "rule": "manhole_over_asphalt",
                            "kept": f"manhole ({hz['conf']:.2f})",
                            "suppressed": f"{a_code} ({a['conf']:.2f})",
                            "iou": round(iou, 3),
                            "iomin": round(iomin, 3),
                        })
                        break
                    suppressed_hazards.add(hi)
                    arbitration_events.append({
                        "rule": "high_conf_asphalt_over_manhole",
                        "kept": f"{a_code} ({a['conf']:.2f})",
                        "suppressed": f"manhole ({hz['conf']:.2f})",
                        "iou": round(iou, 3),
                        "iomin": round(iomin, 3),
                    })

                elif h_type == "speed_bump" and a_code in {"D10", "D00"} and (iou >= 0.30 or iomin >= 0.55):
                    if hz["conf"] >= 0.35 or hz["conf"] >= a["conf"] - 0.15:
                        suppressed_asphalt.add(ai)
                        arbitration_events.append({
                            "rule": "speed_bump_over_crack",
                            "kept": f"speed_bump ({hz['conf']:.2f})",
                            "suppressed": f"{a_code} ({a['conf']:.2f})",
                            "iou": round(iou, 3),
                            "iomin": round(iomin, 3),
                        })
                        break

                elif h_type == "road_obstacle" and (iou >= 0.40 or iomin >= 0.65):
                    if hz["conf"] >= a["conf"] - 0.05:
                        suppressed_asphalt.add(ai)
                        arbitration_events.append({
                            "rule": "obstacle_over_asphalt",
                            "kept": f"road_obstacle ({hz['conf']:.2f})",
                            "suppressed": f"{a_code} ({a['conf']:.2f})",
                            "iou": round(iou, 3),
                            "iomin": round(iomin, 3),
                        })
                        break
                    suppressed_hazards.add(hi)
                    arbitration_events.append({
                        "rule": "asphalt_over_obstacle",
                        "kept": f"{a_code} ({a['conf']:.2f})",
                        "suppressed": f"road_obstacle ({hz['conf']:.2f})",
                        "iou": round(iou, 3),
                        "iomin": round(iomin, 3),
                    })

                elif h_type == "water_puddle" and a_code in {"D40", "D20"} and (iou >= 0.25 or iomin >= 0.50):
                    compound_links.append({
                        "compound_type": "water_filled_pothole" if a_code == "D40" else "waterlogged_alligator_crack",
                        "asphalt_idx": ai,
                        "hazard_idx": hi,
                        "asphalt_code": a_code,
                        "hazard_type": h_type,
                        "iou": round(iou, 3),
                        "iomin": round(iomin, 3),
                    })

                elif iou >= 0.55:
                    if hz["conf"] >= a["conf"]:
                        suppressed_asphalt.add(ai)
                        arbitration_events.append({
                            "rule": "generic_iou_hazard_wins",
                            "kept": f"{h_type} ({hz['conf']:.2f})",
                            "suppressed": f"{a_code} ({a['conf']:.2f})",
                            "iou": round(iou, 3),
                            "iomin": round(iomin, 3),
                        })
                        break
                    suppressed_hazards.add(hi)
                    arbitration_events.append({
                        "rule": "generic_iou_asphalt_wins",
                        "kept": f"{a_code} ({a['conf']:.2f})",
                        "suppressed": f"{h_type} ({hz['conf']:.2f})",
                        "iou": round(iou, 3),
                        "iomin": round(iomin, 3),
                    })

        valid_compounds = [
            c for c in compound_links
            if c["asphalt_idx"] not in suppressed_asphalt and c["hazard_idx"] not in suppressed_hazards
        ]
        kept_asphalt = [a for i, a in enumerate(asphalt_raw) if i not in suppressed_asphalt]
        kept_hazards = [hz for i, hz in enumerate(hazards_raw) if i not in suppressed_hazards]

        a_old_to_new = {old_i: new_i for new_i, old_i in enumerate(i for i in range(len(asphalt_raw)) if i not in suppressed_asphalt)}
        h_old_to_new = {old_i: new_i for new_i, old_i in enumerate(i for i in range(len(hazards_raw)) if i not in suppressed_hazards)}
        for c in valid_compounds:
            c["asphalt_idx"] = a_old_to_new[c["asphalt_idx"]]
            c["hazard_idx"] = h_old_to_new[c["hazard_idx"]]

        return kept_asphalt, kept_hazards, arbitration_events, valid_compounds

    def _count_remaining_overlaps(self, asphalt_list, hazards_list, ov_list):
        collisions = 0
        for a in asphalt_list:
            for hz in hazards_list:
                if hz["hazard_type"] == "water_puddle" and a["damage_code"] in {"D40", "D20"}:
                    continue
                iou, iomin = self._overlap_metrics(a["bbox_xyxy"], hz["bbox_xyxy"])
                if iou >= 0.35 or iomin >= 0.60:
                    collisions += 1
        trained = [a["bbox_xyxy"] for a in asphalt_list] + [hz["bbox_xyxy"] for hz in hazards_list]
        for ov in ov_list:
            for tb in trained:
                iou, iomin = self._overlap_metrics(ov["bbox_xyxy"], tb)
                if iou >= 0.35 or iomin >= 0.50:
                    collisions += 1
                    break
        return collisions

    def inspect(
        self,
        image: Union[str, Path, np.ndarray],
        image_name: Optional[str] = None,
        conf_asphalt: float = 0.25,
        conf_hazard: float = 0.32,
        conf_open_vocab: float = 0.28,
        mode: str = "full",
        use_segformer: bool = True,
        use_hazards: bool = True,
        use_arbitration: bool = True,
        use_sam: bool = True,
        enable_open_vocab: bool = True,
    ):
        mode = (mode or "full").strip().lower()
        if mode == "fast":
            use_segformer = False
            use_sam = False
            enable_open_vocab = False

        t_start = time.time()
        img_rgb = read_rgb(image)
        if image_name is None:
            image_name = Path(image).name if isinstance(image, (str, Path)) else "uploaded_frame.jpg"
        if self.device == "cpu":
            img_rgb = resize_max_width(img_rgb, max_width=CPU_MAX_IMAGE_WIDTH)
        h, w = img_rgb.shape[:2]
        warnings: List[str] = []

        if not self.manager.core_ready():
            if self.cfg.allow_simulation:
                return self._simulate(img_rgb, image_name, mode, warnings, "Closed-set weights are not installed.")
            raise ModelUnavailableError(
                "Closed-set weights are missing. Install road_damage_best.pt and street_hazards_best.pt "
                f"in {self.cfg.models_dir} or enable STREETMIND_ALLOW_SIMULATION=1."
            )

        try:
            self.manager.ensure_core()
        except Exception:
            raise

        if use_segformer and not self.manager.ensure_segformer():
            use_segformer = False
            warnings.append("SegFormer-B2 unavailable; continuing with bounding-box masks.")
        if use_sam and not self.manager.ensure_sam():
            use_sam = False
            warnings.append("MobileSAM unavailable; continuing with bounding-box masks.")
        if enable_open_vocab and not self.manager.ensure_open_vocab():
            enable_open_vocab = False
            warnings.append("YOLO-World unavailable; continuing without the open-vocabulary layer.")

        try:
            payload, vis_bundle = self._inspect_real(
                img_rgb=img_rgb,
                image_name=image_name,
                conf_asphalt=conf_asphalt,
                conf_hazard=conf_hazard,
                conf_open_vocab=conf_open_vocab,
                use_segformer=use_segformer,
                use_hazards=use_hazards,
                use_arbitration=use_arbitration,
                use_sam=use_sam,
                enable_open_vocab=enable_open_vocab,
            )
            payload["engine_mode"] = (
                "FULL_V3" if (use_segformer or use_sam or enable_open_vocab) else "FAST"
            )
            payload["device"] = self.device
            payload["is_simulated"] = False
            payload["warnings"] = warnings
            payload["model_flags"] = {
                "segformer": bool(use_segformer),
                "mobile_sam": bool(use_sam),
                "yolo_world": bool(enable_open_vocab),
                "arbitration": bool(use_arbitration),
                "hazards": bool(use_hazards),
            }
            payload["arbitration_diagnostics"]["inference_latency_ms"] = round((time.time() - t_start) * 1000.0, 1)
            return payload, vis_bundle
        except Exception:
            raise

    def _inspect_real(
        self,
        img_rgb,
        image_name,
        conf_asphalt,
        conf_hazard,
        conf_open_vocab,
        use_segformer,
        use_hazards,
        use_arbitration,
        use_sam,
        enable_open_vocab,
    ):
        t_real_start = time.time()
        h, w = img_rgb.shape[:2]

        t_seg = 0.0
        if use_segformer:
            t0 = time.time()
            road_mask, dilated_road, road_coverage_pct, seg_mode = self._segment_asphalt(img_rgb)
            t_seg = time.time() - t0
            road_pixels = int(road_mask.sum()) if seg_mode == "SegFormer_Asphalt" else (h * w)
        else:
            road_mask = np.ones((h, w), dtype=np.uint8)
            dilated_road = road_mask
            road_coverage_pct = 100.0
            seg_mode = "SegFormer_Disabled"
            road_pixels = h * w

        t0 = time.time()
        asphalt_res = self.road_model.predict(
            img_rgb, imgsz=768, conf=conf_asphalt, device=self.device, verbose=False
        )[0]
        t_asphalt = time.time() - t0
        asphalt_raw = []
        bg_asphalt_filtered = 0
        for box in asphalt_res.boxes:
            cid = int(box.cls[0].item())
            code = self.road_model.names[cid]
            conf = float(box.conf[0].item())
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            if seg_mode == "SegFormer_Asphalt" and self._mask_overlap_ratio(xyxy, dilated_road) < 0.15:
                bg_asphalt_filtered += 1
                continue
            asphalt_raw.append({"code": code, "conf": conf, "xyxy": xyxy})

        hazards_raw = []
        bg_hazards_filtered = 0
        t_hazards = 0.0
        if use_hazards:
            t0 = time.time()
            hazard_res = self.hazard_model.predict(
                img_rgb, imgsz=640, conf=conf_hazard, device=self.device, verbose=False
            )[0]
            t_hazards = time.time() - t0
            for box in hazard_res.boxes:
                cid = int(box.cls[0].item())
                hname = self.hazard_model.names[cid]
                conf = float(box.conf[0].item())
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                meta = HAZARD_META.get(hname, {"display": hname, "weight": 2.0, "road_bound": True, "color": (200, 80, 255)})
                if seg_mode == "SegFormer_Asphalt" and meta["road_bound"]:
                    if self._mask_overlap_ratio(xyxy, dilated_road) < 0.15:
                        bg_hazards_filtered += 1
                        continue
                hazards_raw.append({"hazard_type": hname, "conf": conf, "xyxy": xyxy})

        if use_arbitration and use_hazards and asphalt_raw and hazards_raw:
            asphalt_kept, hazards_kept, arb_events, compound_links = self._arbitrate_asphalt_vs_hazards(
                asphalt_raw, hazards_raw
            )
        else:
            asphalt_kept, hazards_kept, arb_events, compound_links = asphalt_raw, hazards_raw, [], []

        union_defect_mask = np.zeros((h, w), dtype=np.uint8)
        union_box_mask = np.zeros((h, w), dtype=np.uint8)
        defect_masks_list = []

        for d in asphalt_kept:
            x1, y1, x2, y2 = map(int, d["xyxy"])
            union_box_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
        if seg_mode == "SegFormer_Asphalt":
            union_box_mask = union_box_mask & dilated_road

        t_sam = 0.0
        sam_indices: List[int] = []
        if use_sam and asphalt_kept:
            t0 = time.time()
            if self.device == "cpu" and len(asphalt_kept) > CPU_MAX_SAM_PROMPTS:
                sam_indices = sorted(
                    range(len(asphalt_kept)),
                    key=lambda i: asphalt_kept[i]["conf"],
                    reverse=True,
                )[:CPU_MAX_SAM_PROMPTS]
            else:
                sam_indices = list(range(len(asphalt_kept)))
            sam_boxes = [asphalt_kept[i]["xyxy"] for i in sam_indices]
            sam_res = self.sam_model.predict(img_rgb, bboxes=sam_boxes, device=self.device, verbose=False)[0]
            raw_masks = sam_res.masks.data.cpu().numpy() if sam_res.masks is not None else []
            mask_by_defect_idx: Dict[int, np.ndarray] = {}
            if len(raw_masks) > 0:
                if (
                    sam_res.boxes is not None
                    and sam_res.boxes.cls is not None
                    and len(sam_res.boxes.cls) == len(raw_masks)
                ):
                    for k, cls_idx in enumerate(sam_res.boxes.cls.tolist()):
                        prompt_pos = int(cls_idx)
                        if 0 <= prompt_pos < len(sam_indices):
                            mask_by_defect_idx[sam_indices[prompt_pos]] = raw_masks[k]
                else:
                    for k, m in enumerate(raw_masks):
                        if k < len(sam_indices):
                            mask_by_defect_idx[sam_indices[k]] = m
            t_sam = time.time() - t0

            for idx, d in enumerate(asphalt_kept):
                if idx in mask_by_defect_idx:
                    m = mask_by_defect_idx[idx]
                    if m.shape != (h, w):
                        m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                    m_bin = (m > 0.5).astype(np.uint8)
                else:
                    m_bin = np.zeros((h, w), dtype=np.uint8)
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    m_bin[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
                box_clip = np.zeros((h, w), dtype=np.uint8)
                x1, y1, x2, y2 = map(int, d["xyxy"])
                box_clip[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
                m_bin = m_bin & box_clip
                if seg_mode == "SegFormer_Asphalt":
                    m_bin = m_bin & dilated_road
                union_defect_mask = union_defect_mask | m_bin
                defect_masks_list.append(m_bin)
        else:
            for d in asphalt_kept:
                m_bin = np.zeros((h, w), dtype=np.uint8)
                x1, y1, x2, y2 = map(int, d["xyxy"])
                m_bin[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
                if seg_mode == "SegFormer_Asphalt":
                    m_bin = m_bin & dilated_road
                union_defect_mask = union_defect_mask | m_bin
                defect_masks_list.append(m_bin)

        asphalt_defects = []
        asphalt_summary = {}
        asphalt_item_sevs = []
        for d, m_bin in zip(asphalt_kept, defect_masks_list):
            code = d["code"]
            meta = ASPHALT_META.get(code, {"name": code, "weight": 1.5, "color": (255, 165, 0)})
            area_pct = round(float(m_bin.sum() / max(road_pixels, 1) * 100.0), 3)
            item_sev = meta["weight"] * (0.55 + 0.45 * d["conf"]) * (1.0 + min(area_pct, 20.0) / 10.0)
            asphalt_item_sevs.append(item_sev)
            asphalt_summary[code] = asphalt_summary.get(code, 0) + 1
            asphalt_defects.append({
                "damage_code": code,
                "damage_name": meta["name"],
                "confidence": round(d["conf"], 3),
                "location": self._spatial_location(d["xyxy"], w, h),
                "road_area_pct": area_pct,
                "bbox_xyxy": [round(v, 1) for v in d["xyxy"]],
            })

        damaged_asphalt_pct = round(float(union_defect_mask.sum() / max(road_pixels, 1) * 100.0), 3)
        box_damaged_asphalt_pct = round(float(union_box_mask.sum() / max(road_pixels, 1) * 100.0), 3)

        street_hazards = []
        hazard_summary = {}
        hazard_item_sevs = []
        for hz in hazards_kept:
            hname = hz["hazard_type"]
            meta = HAZARD_META.get(hname, {"display": hname, "weight": 2.0, "road_bound": True, "color": (200, 80, 255)})
            item_sev = meta["weight"] * (0.6 + 0.4 * hz["conf"])
            hazard_item_sevs.append(item_sev)
            hazard_summary[hname] = hazard_summary.get(hname, 0) + 1
            street_hazards.append({
                "hazard_type": hname,
                "display_name": meta["display"],
                "confidence": round(hz["conf"], 3),
                "location": self._spatial_location(hz["xyxy"], w, h),
                "context_rule": "asphalt_masked" if meta["road_bound"] else "curb_sidewalk_exempt",
                "bbox_xyxy": [round(v, 1) for v in hz["xyxy"]],
            })

        open_vocab_obstacles = []
        ov_suppressed = 0
        ov_bg_filtered = 0
        ov_severity = 0.0
        trained_boxes = [d["bbox_xyxy"] for d in asphalt_defects] + [hz["bbox_xyxy"] for hz in street_hazards]

        t_ov = 0.0
        if enable_open_vocab and self.ov_model is not None:
            t0 = time.time()
            ov_imgsz = CPU_OPEN_VOCAB_IMGSZ if self.device == "cpu" else 640
            ov_res = self.ov_model.predict(
                img_rgb, imgsz=ov_imgsz, conf=conf_open_vocab, device=self.device, verbose=False
            )[0]
            t_ov = time.time() - t0
            for box in ov_res.boxes:
                cid = int(box.cls[0].item())
                label = self.ov_model.names[cid]
                conf = float(box.conf[0].item())
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                if seg_mode == "SegFormer_Asphalt" and self._mask_overlap_ratio(xyxy, road_mask) < 0.25:
                    ov_bg_filtered += 1
                    continue
                if use_arbitration and any(
                    (lambda m: m[0] >= 0.35 or m[1] >= 0.50)(self._overlap_metrics(xyxy, tb))
                    for tb in trained_boxes
                ):
                    ov_suppressed += 1
                    continue
                ov_severity += 2.2 * (0.6 + 0.4 * conf)
                open_vocab_obstacles.append({
                    "obstacle_label": label,
                    "confidence": round(conf, 3),
                    "location": self._spatial_location(xyxy, w, h),
                    "source": "YOLO-World_OpenVocab",
                    "bbox_xyxy": [round(v, 1) for v in xyxy],
                })

        asphalt_severity = sum(asphalt_item_sevs)
        hazard_severity = sum(hazard_item_sevs)
        compound_discount = 0.0
        for c in compound_links:
            s_a = asphalt_item_sevs[c["asphalt_idx"]]
            s_h = hazard_item_sevs[c["hazard_idx"]]
            compound_discount += 0.70 * min(s_a, s_h)

        total_severity = round(max(0.0, asphalt_severity + hazard_severity + ov_severity - compound_discount), 2)
        road_health_index = round(max(0.0, 100.0 - min(100.0, total_severity * 8.5)), 1)

        if total_severity == 0:
            road_status = "CLEAR_GOOD"
        elif road_health_index >= 80.0:
            road_status = "MINOR_ADVISORY"
        elif road_health_index >= 60.0:
            road_status = "MODERATE_WARNING"
        else:
            road_status = "RED_FLAG_CRITICAL"

        remaining_overlaps = self._count_remaining_overlaps(asphalt_defects, street_hazards, open_vocab_obstacles)
        t_total = time.time() - t_real_start
        latency_ms = round(t_total * 1000.0, 1)

        mode_tag = "V3" if (use_segformer or use_sam or enable_open_vocab) else "FAST"
        hz_log = f"{t_hazards:.2f}s" if use_hazards else "off"
        seg_log = f"{t_seg:.2f}s" if use_segformer else "off"
        sam_log = f"{t_sam:.2f}s ({len(sam_indices)}/{len(asphalt_kept)})" if use_sam else "off"
        ov_log = f"{t_ov:.2f}s" if enable_open_vocab else "off"
        safe_log(
            f"[{mode_tag}][{self.device}] {image_name} ({w}x{h}) | "
            f"YOLO asphalt: {t_asphalt:.2f}s | hazards: {hz_log} | "
            f"SegFormer: {seg_log} | SAM: {sam_log} | YOLO-World: {ov_log} | "
            f"total: {t_total:.2f}s"
        )

        payload = {
            "image_name": image_name,
            "road_status": road_status,
            "road_health_index": road_health_index,
            "severity_breakdown": {
                "total_severity": total_severity,
                "asphalt_severity": round(asphalt_severity, 2),
                "hazard_severity": round(hazard_severity, 2),
                "open_vocab_severity": round(ov_severity, 2),
                "compound_discount": round(compound_discount, 2),
            },
            "road_coverage_pct": road_coverage_pct,
            "damaged_asphalt_pct": damaged_asphalt_pct,
            "box_damaged_asphalt_pct": box_damaged_asphalt_pct,
            "segmentation_mode": seg_mode,
            "counts": {
                "asphalt_defects": len(asphalt_defects),
                "street_hazards": len(street_hazards),
                "open_vocab_obstacles": len(open_vocab_obstacles),
                "compound_hazards": len(compound_links),
                "total_findings": len(asphalt_defects) + len(street_hazards) + len(open_vocab_obstacles),
            },
            "defect_summary": asphalt_summary,
            "hazard_summary": hazard_summary,
            "asphalt_defects": asphalt_defects,
            "street_hazards": street_hazards,
            "open_vocab_obstacles": open_vocab_obstacles,
            "compound_hazards": [
                {
                    "compound_type": c["compound_type"],
                    "asphalt_code": c["asphalt_code"],
                    "hazard_type": c["hazard_type"],
                    "iou": c["iou"],
                }
                for c in compound_links
            ],
            "arbitration_diagnostics": {
                "bg_asphalt_filtered": bg_asphalt_filtered,
                "bg_hazards_filtered": bg_hazards_filtered,
                "bg_open_vocab_filtered": ov_bg_filtered,
                "cross_model_conflicts_resolved": len(arb_events),
                "open_vocab_suppressed": ov_suppressed,
                "remaining_cross_model_overlaps": remaining_overlaps,
                "arbitration_events": arb_events,
                "inference_latency_ms": latency_ms,
            },
        }

        vis_bundle = {
            "original_rgb": img_rgb,
            "road_mask": road_mask,
            "defect_masks": defect_masks_list,
        }
        return payload, vis_bundle

    def _simulate(self, img_rgb, image_name, mode, warnings, reason):
        h, w = img_rgb.shape[:2]
        digest = hashlib.sha256(np.ascontiguousarray(img_rgb).tobytes()).hexdigest()
        seed = int(digest[:8], 16)
        rng = np.random.default_rng(seed)

        brightness = float(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).mean())
        edge_density = float((cv2.Canny(img_rgb, 80, 160) > 0).mean())
        activity = max(0.0, min(1.0, (edge_density * 8.0) + ((128.0 - abs(brightness - 128.0)) / 320.0)))

        asphalt_codes = [code for code in ["D00", "D10", "D20", "D40"] if rng.random() < (0.20 + 0.55 * activity)]
        if activity > 0.55 and rng.random() < 0.55 and "D40" not in asphalt_codes:
            asphalt_codes.append("D40")
        hazard_names = [name for name in HAZARD_META if rng.random() < (0.08 + 0.35 * activity)]
        if activity < 0.12:
            asphalt_codes = []
            hazard_names = []

        def bbox():
            bw = float(rng.uniform(0.10, 0.30)) * w
            bh = float(rng.uniform(0.06, 0.20)) * h
            x1 = float(rng.uniform(0.05, max(0.06, 0.95 - bw / max(w, 1)))) * w
            y1 = float(rng.uniform(0.35, max(0.36, 0.92 - bh / max(h, 1)))) * h
            return [round(x1, 1), round(y1, 1), round(min(w - 1, x1 + bw), 1), round(min(h - 1, y1 + bh), 1)]

        road_estimate = float(np.clip(rng.uniform(38.0, 78.0), 5.0, 100.0))
        road_pixels = max(int(h * w * road_estimate / 100.0), 1)
        union_mask = np.zeros((h, w), dtype=np.uint8)
        asphalt_defects = []
        asphalt_summary = {}
        asphalt_item_sevs = []
        defect_masks = []

        for code in asphalt_codes:
            meta = ASPHALT_META[code]
            conf = float(round(rng.uniform(0.36, 0.92), 3))
            xy = bbox()
            x1, y1, x2, y2 = map(int, xy)
            m = np.zeros((h, w), dtype=np.uint8)
            m[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
            union_mask = union_mask | m
            defect_masks.append(m)
            area_pct = round(float(m.sum() / road_pixels * 100.0), 3)
            item_sev = meta["weight"] * (0.55 + 0.45 * conf) * (1.0 + min(area_pct, 20.0) / 10.0)
            asphalt_item_sevs.append(item_sev)
            asphalt_summary[code] = asphalt_summary.get(code, 0) + 1
            asphalt_defects.append({
                "damage_code": code,
                "damage_name": meta["name"],
                "confidence": conf,
                "location": self._spatial_location(xy, w, h),
                "road_area_pct": area_pct,
                "bbox_xyxy": xy,
            })

        damaged_asphalt_pct = round(float(union_mask.sum() / road_pixels * 100.0), 3)
        street_hazards = []
        hazard_summary = {}
        hazard_item_sevs = []
        for hname in hazard_names:
            meta = HAZARD_META[hname]
            conf = float(round(rng.uniform(0.34, 0.90), 3))
            xy = bbox()
            hazard_item_sevs.append(meta["weight"] * (0.6 + 0.4 * conf))
            hazard_summary[hname] = hazard_summary.get(hname, 0) + 1
            street_hazards.append({
                "hazard_type": hname,
                "display_name": meta["display"],
                "confidence": conf,
                "location": self._spatial_location(xy, w, h),
                "context_rule": "asphalt_masked" if meta["road_bound"] else "curb_sidewalk_exempt",
                "bbox_xyxy": xy,
            })

        asphalt_severity = sum(asphalt_item_sevs)
        hazard_severity = sum(hazard_item_sevs)
        total_severity = round(asphalt_severity + hazard_severity, 2)
        road_health_index = round(max(0.0, 100.0 - min(100.0, total_severity * 8.5)), 1)
        if total_severity == 0:
            road_status = "CLEAR_GOOD"
        elif road_health_index >= 80.0:
            road_status = "MINOR_ADVISORY"
        elif road_health_index >= 60.0:
            road_status = "MODERATE_WARNING"
        else:
            road_status = "RED_FLAG_CRITICAL"

        warnings = list(warnings) + [
            "SIMULATION MODE: model weights are not loaded, so detections are synthetic and must not be used for engineering decisions.",
            f"Reason: {reason}",
        ]
        payload = {
            "image_name": image_name,
            "road_status": road_status,
            "road_health_index": road_health_index,
            "severity_breakdown": {
                "total_severity": total_severity,
                "asphalt_severity": round(asphalt_severity, 2),
                "hazard_severity": round(hazard_severity, 2),
                "open_vocab_severity": 0.0,
                "compound_discount": 0.0,
            },
            "road_coverage_pct": round(road_estimate, 2),
            "damaged_asphalt_pct": damaged_asphalt_pct,
            "box_damaged_asphalt_pct": damaged_asphalt_pct,
            "segmentation_mode": "Simulation_NoWeights",
            "counts": {
                "asphalt_defects": len(asphalt_defects),
                "street_hazards": len(street_hazards),
                "open_vocab_obstacles": 0,
                "compound_hazards": 0,
                "total_findings": len(asphalt_defects) + len(street_hazards),
            },
            "defect_summary": asphalt_summary,
            "hazard_summary": hazard_summary,
            "asphalt_defects": asphalt_defects,
            "street_hazards": street_hazards,
            "open_vocab_obstacles": [],
            "compound_hazards": [],
            "arbitration_diagnostics": {
                "bg_asphalt_filtered": 0,
                "bg_hazards_filtered": 0,
                "bg_open_vocab_filtered": 0,
                "cross_model_conflicts_resolved": 0,
                "open_vocab_suppressed": 0,
                "remaining_cross_model_overlaps": 0,
                "arbitration_events": [],
                "inference_latency_ms": 0.0,
            },
            "engine_mode": "SIMULATION",
            "device": self.device,
            "is_simulated": True,
            "warnings": warnings,
            "model_flags": {
                "segformer": False,
                "mobile_sam": False,
                "yolo_world": False,
                "arbitration": False,
                "hazards": False,
            },
        }
        vis_bundle = {
            "original_rgb": img_rgb,
            "road_mask": np.ones((h, w), dtype=np.uint8),
            "defect_masks": defect_masks,
        }
        return payload, vis_bundle

    @staticmethod
    def _rects_intersect(r1, r2, pad=3):
        return not (
            r1[2] + pad <= r2[0]
            or r2[2] + pad <= r1[0]
            or r1[3] + pad <= r2[1]
            or r2[3] + pad <= r1[1]
        )

    def _draw_deoverlapped_pill(self, canvas, text, x1, y1, bg_color, occupied_rects):
        h_img, w_img = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.50, min(0.65, w_img / 1350.0))
        thick = 2 if w_img >= 900 else 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pad_x, pad_y = 7, 5
        pill_w, pill_h = tw + 2 * pad_x, th + 2 * pad_y

        px1 = max(2, min(w_img - pill_w - 2, int(x1)))
        py1 = int(y1) - pill_h - 3
        if py1 < 2:
            py1 = min(h_img - pill_h - 2, int(y1) + 4)

        cand = [px1, py1, px1 + pill_w, py1 + pill_h]
        for step in range(8):
            if not any(self._rects_intersect(cand, occ) for occ in occupied_rects):
                break
            shift = (step + 1) * (pill_h + 4)
            up_y = py1 - shift
            dn_y = py1 + shift
            if up_y >= 2:
                cand = [px1, up_y, px1 + pill_w, up_y + pill_h]
            elif dn_y + pill_h <= h_img - 2:
                cand = [px1, dn_y, px1 + pill_w, dn_y + pill_h]

        occupied_rects.append(cand)
        cx1, cy1, cx2, cy2 = cand
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), bg_color, -1)
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (20, 20, 20), 1)
        lum = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
        txt_color = (15, 15, 15) if lum > 160 else (255, 255, 255)
        cv2.putText(canvas, text, (cx1 + pad_x, cy2 - pad_y), font, scale, txt_color, thick, cv2.LINE_AA)

    def build_final_look_frame(self, payload, vis_bundle, min_width=768, add_hud=True):
        orig = vis_bundle["original_rgb"]
        road_mask = vis_bundle["road_mask"]
        defect_masks = vis_bundle["defect_masks"]
        h0, w0 = orig.shape[:2]

        scale = max(1.0, min_width / max(w0, 1))
        w = int(round(w0 * scale))
        h = int(round(h0 * scale))
        canvas = cv2.resize(orig, (w, h), interpolation=cv2.INTER_CUBIC) if scale > 1.0 else orig.copy()
        rm = cv2.resize(road_mask, (w, h), interpolation=cv2.INTER_NEAREST) if scale > 1.0 else road_mask

        if payload["segmentation_mode"] == "SegFormer_Asphalt" and rm.sum() > 0:
            m_bool = rm.astype(bool)
            tint = np.array([35, 195, 225], dtype=np.float32)
            canvas[m_bool] = (canvas[m_bool].astype(np.float32) * 0.86 + tint * 0.14).astype(np.uint8)
            contours, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (0, 225, 255), 2)

        occupied_rects = []
        for d, m_bin in zip(payload["asphalt_defects"], defect_masks):
            code = d["damage_code"]
            color = ASPHALT_META.get(code, {}).get("color", (255, 150, 0))
            if m_bin.sum() > 0:
                mb = cv2.resize(m_bin, (w, h), interpolation=cv2.INTER_NEAREST) if scale > 1.0 else m_bin
                m_bool = mb.astype(bool)
                canvas[m_bool] = (
                    canvas[m_bool].astype(np.float32) * 0.52 + np.array(color, dtype=np.float32) * 0.48
                ).astype(np.uint8)
            x1, y1, x2, y2 = [int(round(v * scale)) for v in d["bbox_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            tag = f"{code} {d['confidence']:.2f} ({d['road_area_pct']:.1f}%)"
            self._draw_deoverlapped_pill(canvas, tag, x1, y1, color, occupied_rects)

        for hz in payload["street_hazards"]:
            htype = hz["hazard_type"]
            color = HAZARD_META.get(htype, {}).get("color", (180, 70, 255))
            x1, y1, x2, y2 = [int(round(v * scale)) for v in hz["bbox_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
            tag = f"HZ: {htype} {hz['confidence']:.2f}"
            self._draw_deoverlapped_pill(canvas, tag, x1, y1, color, occupied_rects)

        for ov in payload["open_vocab_obstacles"]:
            x1, y1, x2, y2 = [int(round(v * scale)) for v in ov["bbox_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), OPEN_VOCAB_COLOR, 2)
            tag = f"OV: {ov['obstacle_label']} {ov['confidence']:.2f}"
            self._draw_deoverlapped_pill(canvas, tag, x1, y1, OPEN_VOCAB_COLOR, occupied_rects)

        if not add_hud:
            return canvas

        hud_h = 62
        hud = np.full((hud_h, w, 3), (18, 22, 30), dtype=np.uint8)
        status = payload["road_status"]
        badge_col = STATUS_BADGE_COLORS.get(status, (100, 100, 100))

        cv2.rectangle(hud, (10, 10), (220, 50), badge_col, -1)
        cv2.putText(hud, status.replace("_", " "), (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        c = payload["counts"]
        arb = payload["arbitration_diagnostics"]
        line1 = (
            f"Health: {payload['road_health_index']:.1f}/100  |  "
            f"Damaged Asphalt: {payload['damaged_asphalt_pct']:.2f}%  |  "
            f"{arb['inference_latency_ms']:.0f} ms"
        )
        line2 = (
            f"Asphalt: {c['asphalt_defects']}  |  Hazards: {c['street_hazards']}  |  "
            f"OV: {c['open_vocab_obstacles']}  |  "
            f"Resolved Overlaps: {arb['cross_model_conflicts_resolved'] + arb['open_vocab_suppressed']}"
        )
        cv2.putText(hud, line1, (236, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (236, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 190, 210), 1, cv2.LINE_AA)
        return np.vstack([hud, canvas])

    def render_road_mask_overlay(self, vis_bundle):
        orig = vis_bundle["original_rgb"]
        road_mask = vis_bundle["road_mask"]
        panel = orig.copy()
        if road_mask.sum() > 0:
            cyan = np.zeros_like(orig)
            cyan[:, :] = (40, 210, 235)
            m = road_mask.astype(bool)
            panel[m] = (orig[m] * 0.58 + cyan[m] * 0.42).astype(np.uint8)
            contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(panel, contours, -1, (0, 230, 255), 2)
        return panel

    def render_three_panel(self, payload, vis_bundle):
        original = vis_bundle["original_rgb"]
        mask_panel = self.render_road_mask_overlay(vis_bundle)
        final_panel = self.build_final_look_frame(payload, vis_bundle, min_width=original.shape[1], add_hud=False)
        panels = [original, mask_panel, final_panel]
        target_h = max(p.shape[0] for p in panels)
        target_w = min(p.shape[1] for p in panels)
        resized = []
        for panel in panels:
            resized.append(cv2.resize(panel, (target_w, target_h), interpolation=cv2.INTER_AREA))
        return np.hstack(resized)


class ConvXRayExtractor:
    def __init__(self, manager: ModelManager, cfg: AppConfig = settings):
        self.manager = manager
        self.cfg = cfg

    @staticmethod
    def _letterbox_preview(img_rgb, imgsz):
        h, w = img_rgb.shape[:2]
        r = min(imgsz / max(h, 1), imgsz / max(w, 1))
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        dx, dy = (imgsz - nw) // 2, (imgsz - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas

    @staticmethod
    def _normalize_map(act_map):
        a = act_map.astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        if hi - lo < 1e-6:
            return np.zeros_like(a, dtype=np.float32)
        return (a - lo) / (hi - lo)

    @staticmethod
    def _colorize(norm, img_rgb):
        u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        heat = cv2.resize(heat, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(img_rgb, 0.55, heat, 0.45, 0)

    @staticmethod
    def _grid(items, cols=3, tile_w=300):
        if not items:
            return np.zeros((10, 10, 3), dtype=np.uint8)
        tiles = []
        for label, image in items:
            img = image
            h, w = img.shape[:2]
            tile_h = int(round(h * tile_w / max(w, 1)))
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            bar = np.full((30, tile_w, 3), (17, 24, 39), dtype=np.uint8)
            cv2.putText(bar, label[:44], (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, img]))
        max_h = max(t.shape[0] for t in tiles)
        padded = []
        for t in tiles:
            if t.shape[0] < max_h:
                pad = np.full((max_h - t.shape[0], t.shape[1], 3), (10, 15, 25), dtype=np.uint8)
                t = np.vstack([t, pad])
            padded.append(t)
        rows = []
        for i in range(0, len(padded), cols):
            row = padded[i:i + cols]
            while len(row) < cols:
                row.append(np.full((max_h, tile_w, 3), (10, 15, 25), dtype=np.uint8))
            rows.append(np.hstack(row))
        return np.vstack(rows)

    def extract(self, image: Union[str, Path, np.ndarray], image_name: Optional[str] = None, imgsz: int = 768):
        import torch

        if not self.manager.core_ready():
            raise ModelUnavailableError("Conv X-Ray requires road_damage_best.pt.")
        self.manager.ensure_core()
        img_rgb = read_rgb(image)
        net = getattr(self.manager.road_model, "model", None)
        if net is None:
            raise ModelUnavailableError("Loaded road model does not expose a PyTorch module.")

        conv_mods = [(name, mod) for name, mod in net.named_modules() if isinstance(mod, torch.nn.Conv2d)]
        if not conv_mods:
            raise ModelUnavailableError("No Conv2d layers found in the road model.")

        n = len(conv_mods)
        wanted = sorted(set([0, 1, 2, n // 4, n // 2, (3 * n) // 4, n - 3, n - 2, n - 1]))
        wanted = [i for i in wanted if 0 <= i < n][:10]
        selected = [conv_mods[i] for i in wanted]

        activations: Dict[str, dict] = {}
        handles = []

        def make_hook(layer_name):
            def hook(_module, _inp, out):
                tensor = out
                if isinstance(tensor, (list, tuple)) and tensor:
                    tensor = tensor[0]
                if not hasattr(tensor, "ndim") or tensor.ndim != 4:
                    return
                act = tensor.detach().float().mean(dim=1)[0].cpu().numpy()
                activations[layer_name] = {
                    "map": act,
                    "channels": int(tensor.shape[1]),
                    "spatial": [int(tensor.shape[2]), int(tensor.shape[3])],
                    "mean": float(tensor.mean().item()),
                    "std": float(tensor.std().item()),
                }
            return hook

        for name, module in selected:
            handles.append(module.register_forward_hook(make_hook(name)))

        try:
            self.manager.road_model.predict(
                img_rgb, imgsz=imgsz, conf=0.25, device=self.cfg.device, verbose=False
            )
        finally:
            for handle in handles:
                handle.remove()

        if not activations:
            raise RuntimeError("No convolution activations were captured for this image.")

        layers = []
        for name, info in activations.items():
            norm = self._normalize_map(info["map"])
            overlay = self._colorize(norm, img_rgb)
            layers.append({
                "layer": name,
                "channels": info["channels"],
                "spatial": info["spatial"],
                "mean": round(info["mean"], 5),
                "std": round(info["std"], 5),
                "activation_map": norm,
                "overlay": overlay,
            })

        best = max(layers, key=lambda x: x["std"])
        heat_map = self._colorize(best["activation_map"], img_rgb)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        letterbox = self._letterbox_preview(img_rgb, imgsz)

        small_layers = [(f"Layer {i + 1}: {ly['layer']}", ly["overlay"]) for i, ly in enumerate(layers[:6])]
        contact_sheet = self._grid(small_layers, cols=3, tile_w=300)
        prep_sheet = self._grid(
            [
                ("1. Letterbox input", letterbox),
                ("2. Grayscale", gray_rgb),
                ("3. Canny edges", edges_rgb),
                (f"4. Best conv: {best['layer']}", heat_map),
            ],
            cols=2,
            tile_w=360,
        )

        return {
            "image_name": image_name or (Path(image).name if isinstance(image, (str, Path)) else "frame.jpg"),
            "device": self.cfg.device,
            "imgsz": imgsz,
            "conv_layers_total": n,
            "captured_layers": len(layers),
            "best_layer": best["layer"],
            "original": img_rgb,
            "heatmap": heat_map,
            "contact_sheet": contact_sheet,
            "preprocessing_sheet": prep_sheet,
            "preprocessing": {
                "letterbox": letterbox,
                "grayscale": gray_rgb,
                "edges": edges_rgb,
                "original_shape": [int(img_rgb.shape[1]), int(img_rgb.shape[0])],
                "letterbox_shape": [imgsz, imgsz],
            },
            "layers": [
                {
                    "layer": ly["layer"],
                    "channels": ly["channels"],
                    "spatial": ly["spatial"],
                    "mean": ly["mean"],
                    "std": ly["std"],
                }
                for ly in layers
            ],
        }


class VideoProcessor:
    def __init__(self, engine: StreetMindVisionEngineV3):
        self.engine = engine

    def process(
        self,
        video_path: Union[str, Path],
        max_frames: Optional[int] = None,
        sample_fps: float = 1.0,
        mode: str = "full",
        conf_asphalt: float = 0.25,
        conf_hazard: float = 0.32,
        conf_open_vocab: float = 0.28,
        use_segformer: bool = True,
        use_hazards: bool = True,
        use_arbitration: bool = True,
        use_sam: bool = True,
        enable_open_vocab: bool = True,
        make_video: bool = True,
    ):
        cfg = self.engine.cfg
        max_frames = int(max_frames or cfg.max_video_frames)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_s = round(total_frames / max(fps, 1e-6), 2) if total_frames else None
        step = max(1, int(round(fps / max(sample_fps, 0.1))))

        sampled_frames = []
        timeline = []
        frames_analyzed = 0
        defect_totals: Dict[str, int] = {}
        hazard_totals: Dict[str, int] = {}
        status_counts: Dict[str, int] = {}
        health_values = []
        worst_payload = None
        worst_vis = None
        worst_score = -1.0

        frame_index = 0
        while frames_analyzed < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_index % step != 0:
                frame_index += 1
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            timestamp = round(frame_index / max(fps, 1e-6), 2)
            payload, vis = self.engine.inspect(
                frame_rgb,
                image_name=f"{Path(video_path).stem}_t{timestamp:.2f}s.jpg",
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
            final_frame = self.engine.build_final_look_frame(payload, vis, min_width=min(width or 960, 960), add_hud=True)
            final_small = resize_max_width(final_frame, 960)
            sampled_frames.append((timestamp, final_small))

            frames_analyzed += 1
            health_values.append(payload["road_health_index"])
            status = payload["road_status"]
            status_counts[status] = status_counts.get(status, 0) + 1
            for code, count in payload["defect_summary"].items():
                defect_totals[code] = defect_totals.get(code, 0) + int(count)
            for hz, count in payload["hazard_summary"].items():
                hazard_totals[hz] = hazard_totals.get(hz, 0) + int(count)
            score = payload["severity_breakdown"]["total_severity"]
            if score > worst_score:
                worst_score = score
                worst_payload = payload
                worst_vis = vis
            timeline.append({
                "timestamp_s": timestamp,
                "frame_index": frame_index,
                "road_status": status,
                "road_health_index": payload["road_health_index"],
                "asphalt_defects": payload["counts"]["asphalt_defects"],
                "street_hazards": payload["counts"]["street_hazards"],
                "open_vocab_obstacles": payload["counts"]["open_vocab_obstacles"],
                "latency_ms": payload["arbitration_diagnostics"]["inference_latency_ms"],
            })
            frame_index += 1

        cap.release()

        if frames_analyzed == 0:
            raise ValueError("No frames could be sampled from the video.")

        gallery_items = [(f"t={ts:.1f}s", frame) for ts, frame in sampled_frames[:16]]
        contact_sheet = ConvXRayExtractor._grid(gallery_items, cols=4, tile_w=300)

        worst_final = None
        worst_original = None
        if worst_payload is not None and worst_vis is not None:
            worst_final = self.engine.build_final_look_frame(worst_payload, worst_vis, min_width=960, add_hud=True)
            worst_original = worst_vis["original_rgb"]

        video_path_out = None
        video_url_name = None
        if make_video and sampled_frames:
            safe_video_stem = sanitize_filename_stem(Path(video_path).stem, "video", max_len=40)
            out_name = f"{safe_video_stem}_{int(time.time())}.mp4"
            out_path = cfg.media_dir / out_name
            sample_h, sample_w = sampled_frames[0][1].shape[:2]
            writer = None
            for fourcc in ["mp4v", "avc1", "XVID"]:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc), max(sample_fps, 1.0), (sample_w, sample_h))
                if writer.isOpened():
                    break
                writer.release()
                writer = None
            if writer is not None:
                for _, frame in sampled_frames:
                    fh, fw = frame.shape[:2]
                    if (fw, fh) != (sample_w, sample_h):
                        frame = cv2.resize(frame, (sample_w, sample_h), interpolation=cv2.INTER_AREA)
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                writer.release()
                video_path_out = str(out_path)
                video_url_name = out_name

        worst_status = worst_payload["road_status"] if worst_payload else "CLEAR_GOOD"
        summary = {
            "video_name": Path(video_path).name,
            "duration_s": duration_s,
            "source_fps": round(fps, 2),
            "source_frames": total_frames,
            "resolution": [width, height],
            "sample_fps": sample_fps,
            "frames_analyzed": frames_analyzed,
            "engine_mode": "FAST" if mode == "fast" else "FULL_V3",
            "mean_health_index": round(float(np.mean(health_values)), 1),
            "min_health_index": round(float(np.min(health_values)), 1),
            "worst_status": worst_status,
            "status_counts": status_counts,
            "aggregate_defect_summary": defect_totals,
            "aggregate_hazard_summary": hazard_totals,
            "total_asphalt_defects": int(sum(defect_totals.values())),
            "total_street_hazards": int(sum(hazard_totals.values())),
            "sampled_video": video_url_name,
        }
        return {
            "summary": summary,
            "timeline": timeline,
            "contact_sheet": contact_sheet,
            "worst_final_look": worst_final,
            "worst_original": worst_original,
            "representative_payload": worst_payload,
        }
