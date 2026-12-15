from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_WIN_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


class _SafeTextStream:
    """Guard stdout/stderr writes and flushes against Windows Errno 22 / encoding errors."""

    def __init__(self, stream: object) -> None:
        if stream is None:
            stream = open(os.devnull, "w", encoding="utf-8")
        self._stream = stream

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._stream, "errors", None) or "replace"

    def write(self, data: object) -> int:
        text = data if isinstance(data, str) else str(data)
        try:
            written = self._stream.write(text)
            return len(text) if written is None else written
        except UnicodeEncodeError:
            try:
                enc = self.encoding
                safe_text = text.encode(enc, errors="replace").decode(enc, errors="replace")
                written = self._stream.write(safe_text)
                return len(text) if written is None else written
            except Exception:
                return len(text)
        except Exception:
            return len(text)

    def writelines(self, lines: object) -> None:
        for line in lines:  # type: ignore[attr-defined]
            self.write(line)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._stream.fileno()  # type: ignore[attr-defined]

    def reconfigure(self, *args: object, **kwargs: object) -> None:
        try:
            if hasattr(self._stream, "reconfigure"):
                self._stream.reconfigure(*args, **kwargs)
        except Exception:
            pass

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


def install_safe_stdio() -> None:
    """Wrap sys.stdout, sys.stderr, and existing logging StreamHandlers safely."""
    for attr in ("stdout", "stderr"):
        stream = getattr(sys, attr, None)
        if isinstance(stream, _SafeTextStream):
            continue
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        setattr(sys, attr, _SafeTextStream(stream))

    loggers: list[logging.Logger] = [logging.getLogger()]
    for obj in logging.root.manager.loggerDict.values():
        if isinstance(obj, logging.Logger):
            loggers.append(obj)
    for logger in loggers:
        for handler in getattr(logger, "handlers", []):
            if isinstance(handler, logging.StreamHandler):
                stream = getattr(handler, "stream", None)
                if not isinstance(stream, _SafeTextStream):
                    handler.stream = _SafeTextStream(stream)


def safe_log(message: str) -> None:
    """Print console progress safely without failing on broken/non-UTF8 Windows handles."""
    try:
        print(message, flush=True)
    except Exception:
        try:
            text = str(message).encode("ascii", "replace").decode("ascii")
            sys.stdout.write(text + "\n")
        except Exception:
            pass


def sanitize_filename_stem(name: Optional[str], fallback: str = "image", max_len: int = 48) -> str:
    """Return a Windows-safe ASCII filename stem without illegal chars or reserved names."""
    raw_name = str(name or "").strip()
    base = re.split(r"[/\\]", raw_name)[-1] if raw_name else fallback
    stem = Path(base).stem if base else fallback
    ascii_stem = stem.encode("ascii", "ignore").decode("ascii")
    cleaned = _WIN_ILLEGAL_RE.sub("_", ascii_stem)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = cleaned.strip("._- ")[:max_len].rstrip("._- ")
    if not cleaned or cleaned.upper() in _WIN_RESERVED_NAMES:
        return fallback
    return cleaned


def sanitize_filename_suffix(name: Optional[str], default: str = ".mp4") -> str:
    """Return a safe ASCII file suffix starting with '.'."""
    raw_name = str(name or "").strip()
    base = re.split(r"[/\\]", raw_name)[-1] if raw_name else ""
    suffix = Path(base).suffix if base else ""
    cleaned = "." + re.sub(r"[^A-Za-z0-9]+", "", suffix.lstrip("."))[:10]
    return cleaned if len(cleaned) > 1 else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _first_existing(candidates: list[Path]) -> Optional[Path]:
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    return None


def _discover_weight(roots: list[Path], exact_names: list[str], patterns: list[str]) -> Optional[Path]:
    for root in roots:
        if not root or not root.exists():
            continue
        for name in exact_names:
            candidate = root / name
            if candidate.exists():
                return candidate
        for pattern in patterns:
            matches = sorted(root.glob(pattern))
            if matches:
                return matches[0]
    return None


def _resolve_optional(value: str, models_dir: Path, root: Path) -> str:
    candidate = Path(value)
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)
    for base in (models_dir, root):
        local = base / candidate
        if local.exists():
            return str(local)
    return str(candidate)


def _detect_device() -> str:
    forced = (os.getenv("STREETMIND_DEVICE") or "auto").strip().lower()
    if forced == "cpu":
        return "cpu"
    if forced.startswith("cuda"):
        return forced
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


@dataclass(frozen=True)
class AppConfig:
    root: Path
    models_dir: Path
    data_dir: Path
    assets_dir: Path
    charts_dir: Path
    reports_dir: Path
    gallery_dir: Path
    runtime_dir: Path
    uploads_dir: Path
    media_dir: Path
    device: str
    gemini_api_key: Optional[str]
    allow_simulation: bool
    preload: bool
    max_upload_mb: int
    max_video_frames: int
    mobile_sam_path: str
    yolo_world_path: str
    kb_path: Optional[Path]
    road_weights: Optional[Path]
    hazard_weights: Optional[Path]
    retriever_dir: Optional[Path]
    cv_report_path: Optional[Path]
    nlp_report_path: Optional[Path]
    version: str = "3.0.0"

    def ensure_runtime(self) -> None:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)

    @property
    def max_upload_bytes(self) -> int:
        return max(self.max_upload_mb, 1) * 1024 * 1024

    def public_paths(self) -> dict:
        return {
            "root": str(self.root),
            "models_dir": str(self.models_dir),
            "data_dir": str(self.data_dir),
            "assets_dir": str(self.assets_dir),
            "runtime_dir": str(self.runtime_dir),
            "kb_path": str(self.kb_path) if self.kb_path else None,
            "road_weights": str(self.road_weights) if self.road_weights else None,
            "hazard_weights": str(self.hazard_weights) if self.hazard_weights else None,
            "mobile_sam_path": str(self.mobile_sam_path),
            "yolo_world_path": str(self.yolo_world_path),
            "retriever_dir": str(self.retriever_dir) if self.retriever_dir else None,
        }


def load_config() -> AppConfig:
    models_dir = Path(os.getenv("STREETMIND_MODEL_DIR") or (ROOT / "models"))
    data_dir = ROOT / "data"
    assets_dir = ROOT / "assets"
    runtime_dir = Path(os.getenv("STREETMIND_RUNTIME_DIR") or (ROOT / ".runtime"))

    search_roots = [models_dir, ROOT]
    road_weights = _discover_weight(
        search_roots,
        ["road_damage_best.pt"],
        ["*road*best*.pt", "*damage*best*.pt"],
    )
    hazard_weights = _discover_weight(
        search_roots,
        ["street_hazards_best.pt"],
        ["*hazard*best*.pt", "*street*best*.pt"],
    )
    kb_path = _first_existing(
        [
            data_dir / "kb_chunks.json",
            ROOT / "kb_chunks.json",
        ]
    )
    retriever_dir = _first_existing(
        [
            models_dir / "streetmind_retriever_ft",
            ROOT / "streetmind_retriever_ft",
        ]
    )
    cv_report_path = _first_existing(
        [
            assets_dir / "reports" / "streetmind_cv_master_report.json",
            ROOT / "streetmind_cv_master_report.json",
        ]
    )
    nlp_report_path = _first_existing(
        [
            assets_dir / "reports" / "streetmind_nlp_master_report.json",
            ROOT / "streetmind_nlp_master_report.json",
        ]
    )

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip() or None
    mobile_sam_path = _resolve_optional(
        os.getenv("STREETMIND_MOBILE_SAM", "mobile_sam.pt"), models_dir, ROOT
    )
    yolo_world_path = _resolve_optional(
        os.getenv("STREETMIND_YOLO_WORLD", "yolov8s-worldv2.pt"), models_dir, ROOT
    )

    config = AppConfig(
        root=ROOT,
        models_dir=models_dir,
        data_dir=data_dir,
        assets_dir=assets_dir,
        charts_dir=assets_dir / "charts",
        reports_dir=assets_dir / "reports",
        gallery_dir=assets_dir / "gallery",
        runtime_dir=runtime_dir,
        uploads_dir=runtime_dir / "uploads",
        media_dir=runtime_dir / "media",
        device=_detect_device(),
        gemini_api_key=api_key,
        allow_simulation=_env_bool("STREETMIND_ALLOW_SIMULATION", True),
        preload=_env_bool("STREETMIND_PRELOAD", False),
        max_upload_mb=_env_int("STREETMIND_MAX_UPLOAD_MB", 80),
        max_video_frames=_env_int("STREETMIND_MAX_VIDEO_FRAMES", 60),
        mobile_sam_path=mobile_sam_path,
        yolo_world_path=yolo_world_path,
        kb_path=kb_path,
        road_weights=road_weights,
        hazard_weights=hazard_weights,
        retriever_dir=retriever_dir,
        cv_report_path=cv_report_path,
        nlp_report_path=nlp_report_path,
    )
    config.ensure_runtime()
    return config


settings = load_config()
