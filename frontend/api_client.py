from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import requests

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
except Exception:
    pass

API_URL = (os.getenv("STREETMIND_API_URL") or "http://127.0.0.1:8000").rstrip("/")
DEFAULT_TIMEOUT = 20


class ApiError(Exception):
    pass


def _extract_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = (response.text or "").strip()
        return text[:400] if text else response.reason or "Unknown error"
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("error") or payload
        if isinstance(detail, (dict, list)):
            return str(detail)
        return str(detail)
    return str(payload)


def _request(method: str, path: str, timeout: float = DEFAULT_TIMEOUT, **kwargs: Any) -> Any:
    url = f"{API_URL}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.ConnectionError as exc:
        raise ApiError(
            f"Cannot reach the StreetMind backend at {API_URL}. "
            "Start it with run_backend.bat and confirm the URL in .env. "
            f"({exc.__class__.__name__})"
        )
    except requests.Timeout as exc:
        raise ApiError(f"The backend at {API_URL} timed out after {timeout:.0f}s. ({exc.__class__.__name__})")
    except requests.RequestException as exc:
        raise ApiError(f"Request to {url} failed: {exc}")
    if response.status_code >= 400:
        raise ApiError(f"HTTP {response.status_code}: {_extract_detail(response)}")
    if not response.content:
        return {}
    try:
        return response.json()
    except ValueError:
        raise ApiError("The backend returned a non-JSON response.")


def media_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    if path.startswith("http://") or path.startswith("https://"):
        return path
    if path.startswith("/"):
        return f"{API_URL}{path}"
    return f"{API_URL}/{path}"


def health() -> Dict[str, Any]:
    return _request("GET", "/api/health", timeout=8)


def status() -> Dict[str, Any]:
    return _request("GET", "/api/status")


def models() -> Dict[str, Any]:
    return _request("GET", "/api/models")


def datasets() -> Dict[str, Any]:
    return _request("GET", "/api/datasets")


def benchmarks_cv() -> Dict[str, Any]:
    return _request("GET", "/api/benchmarks/cv")


def benchmarks_nlp() -> Dict[str, Any]:
    return _request("GET", "/api/benchmarks/nlp")


def benchmarks() -> Dict[str, Any]:
    return _request("GET", "/api/benchmarks")


def charts() -> Dict[str, Any]:
    return _request("GET", "/api/charts")


def gallery() -> Dict[str, Any]:
    return _request("GET", "/api/gallery")


def contact_sheet(refresh: bool = False) -> Dict[str, Any]:
    return _request("GET", f"/api/gallery/contact-sheet?refresh={1 if refresh else 0}")


def _inspect_form(
    mode: str,
    conf_asphalt: float,
    conf_hazard: float,
    conf_open_vocab: float,
    use_segformer: bool,
    use_hazards: bool,
    use_arbitration: bool,
    use_sam: bool,
    enable_open_vocab: bool,
) -> Dict[str, str]:
    return {
        "mode": mode,
        "conf_asphalt": str(conf_asphalt),
        "conf_hazard": str(conf_hazard),
        "conf_open_vocab": str(conf_open_vocab),
        "use_segformer": str(bool(use_segformer)).lower(),
        "use_hazards": str(bool(use_hazards)).lower(),
        "use_arbitration": str(bool(use_arbitration)).lower(),
        "use_sam": str(bool(use_sam)).lower(),
        "enable_open_vocab": str(bool(enable_open_vocab)).lower(),
    }


def inspect_image(
    file_bytes: bytes,
    filename: str,
    mode: str = "full",
    conf_asphalt: float = 0.25,
    conf_hazard: float = 0.32,
    conf_open_vocab: float = 0.28,
    use_segformer: bool = True,
    use_hazards: bool = True,
    use_arbitration: bool = True,
    use_sam: bool = True,
    enable_open_vocab: bool = True,
    timeout: float = 420,
) -> Dict[str, Any]:
    files = {"file": (filename, file_bytes, "application/octet-stream")}
    data = _inspect_form(
        mode, conf_asphalt, conf_hazard, conf_open_vocab,
        use_segformer, use_hazards, use_arbitration, use_sam, enable_open_vocab,
    )
    return _request("POST", "/api/inspect", files=files, data=data, timeout=timeout)


def inspect_xray(file_bytes: bytes, filename: str, imgsz: int = 768, timeout: float = 240) -> Dict[str, Any]:
    files = {"file": (filename, file_bytes, "application/octet-stream")}
    return _request("POST", "/api/inspect/xray", files=files, data={"imgsz": str(imgsz)}, timeout=timeout)


def inspect_video(
    file_bytes: bytes,
    filename: str,
    mode: str = "full",
    sample_fps: float = 1.0,
    max_frames: int = 0,
    conf_asphalt: float = 0.25,
    conf_hazard: float = 0.32,
    conf_open_vocab: float = 0.28,
    use_segformer: bool = True,
    use_hazards: bool = True,
    use_arbitration: bool = True,
    use_sam: bool = True,
    enable_open_vocab: bool = True,
    make_video: bool = True,
    timeout: float = 600,
) -> Dict[str, Any]:
    files = {"file": (filename, file_bytes, "application/octet-stream")}
    data = _inspect_form(
        mode, conf_asphalt, conf_hazard, conf_open_vocab,
        use_segformer, use_hazards, use_arbitration, use_sam, enable_open_vocab,
    )
    data["sample_fps"] = str(sample_fps)
    data["max_frames"] = str(max_frames)
    data["make_video"] = str(bool(make_video)).lower()
    return _request("POST", "/api/inspect/video", files=files, data=data, timeout=timeout)


def report(inspection: Dict[str, Any], lang: str = "en", top_k: int = 5, timeout: float = 120) -> Dict[str, Any]:
    payload = {"inspection": inspection, "lang": lang, "top_k": top_k}
    return _request("POST", "/api/report", json=payload, timeout=timeout)


def chat(
    message: str,
    lang: str = "en",
    history: Optional[Sequence[Dict[str, str]]] = None,
    top_k: int = 5,
    timeout: float = 120,
) -> Dict[str, Any]:
    payload = {
        "message": message,
        "lang": lang,
        "top_k": top_k,
        "history": [
            {"role": str(turn.get("role", "user")), "content": str(turn.get("content", ""))}
            for turn in (history or [])
        ],
    }
    return _request("POST", "/api/chat", json=payload, timeout=timeout)


def retrieve(query: str, lang: str = "en", top_k: int = 5, timeout: float = 60) -> Dict[str, Any]:
    payload = {"query": query, "lang": lang, "top_k": top_k}
    return _request("POST", "/api/retrieve", json=payload, timeout=timeout)


def knowledge_classes() -> Dict[str, Any]:
    return _request("GET", "/api/knowledge/classes")


def image_bytes(url: str) -> bytes:
    try:
        response = requests.get(url, timeout=30)
    except requests.RequestException as exc:
        raise ApiError(f"Could not download media from {url}: {exc}")
    if response.status_code >= 400:
        raise ApiError(f"Media request failed with HTTP {response.status_code}.")
    return response.content


def download_text(url: str) -> str:
    return image_bytes(url).decode("utf-8", errors="replace")
