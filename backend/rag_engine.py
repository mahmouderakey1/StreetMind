from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .benchmarks import CLASS_ENCYCLOPEDIA
from .config import AppConfig, safe_log, settings

BASE_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DENSE_WEIGHT = 0.60
BM25_WEIGHT = 0.40
RRF_K = 60
CANDIDATE_POOL = 40

STATUS_PRIORITY = {
    "CLEAR_GOOD": "P4",
    "MINOR_ADVISORY": "P3",
    "MODERATE_WARNING": "P2",
    "RED_FLAG_CRITICAL": "P1",
}

STATUS_LABEL_EN = {
    "CLEAR_GOOD": "Clear / Good",
    "MINOR_ADVISORY": "Minor Advisory",
    "MODERATE_WARNING": "Moderate Warning",
    "RED_FLAG_CRITICAL": "Red Flag / Critical",
}

STATUS_LABEL_AR = {
    "CLEAR_GOOD": "سليم / جيد",
    "MINOR_ADVISORY": "تنبيه بسيط",
    "MODERATE_WARNING": "تحذير متوسط",
    "RED_FLAG_CRITICAL": "خطر حرج",
}

ASPHALT_NAMES = {
    "D00": {"en": "Longitudinal Crack", "ar": "شق طولي"},
    "D10": {"en": "Transverse Crack", "ar": "شق عرضي"},
    "D20": {"en": "Alligator Crack", "ar": "تشقق تماسيح"},
    "D40": {"en": "Pothole", "ar": "حفرة"},
}

HAZARD_NAMES = {
    "manhole": {"en": "Manhole", "ar": "فتحة تفتيش"},
    "speed_bump": {"en": "Speed Bump", "ar": "مطب سرعة"},
    "water_puddle": {"en": "Water Puddle", "ar": "تجمع مياه"},
    "road_obstacle": {"en": "Road Obstacle", "ar": "عائق على الطريق"},
    "damaged_infrastructure": {"en": "Damaged Infrastructure", "ar": "بنية تحتية متضررة"},
}

ASPHALT_ACTION_EN = {
    "D00": "Seal D00 longitudinal cracks before water ingress widens them and record length and width.",
    "D10": "Seal D10 transverse cracks to limit thermal and moisture-driven deterioration.",
    "D20": "Investigate the base layer beneath D20 alligator cracking; surface patching alone is temporary.",
    "D40": "Make D40 potholes safe within 2-4 hours and place a semi-permanent hot-mix patch with squared edges and tack coat.",
}

ASPHALT_ACTION_AR = {
    "D00": "اعزل الشقوق الطولية D00 قبل تسرب المياه وسجل الطول والعرض.",
    "D10": "اعزل الشقوق العرضية D10 للحد من التدهور الحراري والرطوبي.",
    "D20": "افحص طبقة الأساس تحت تشققات التماسيح D20؛ الرقع السطحية حل مؤقت.",
    "D40": "أمّن الحفر D40 خلال 2-4 ساعات ونفذ رقعة إسفلتية دائمة نسبياً بحواف مستقيمة وطبقة لاصقة.",
}

HAZARD_ACTION_EN = {
    "manhole": "Secure the manhole cover and frame immediately and coordinate with the utility owner.",
    "speed_bump": "Restore speed-bump markings and geometry if the profile creates an unexpected impact.",
    "water_puddle": "Check drainage and treat any pothole hidden under the water puddle as a compound hazard.",
    "road_obstacle": "Clear or cone off the road obstacle immediately; risk depends on size, lane position and sight distance.",
    "damaged_infrastructure": "Make the damaged infrastructure safe and notify the asset owner.",
}

HAZARD_ACTION_AR = {
    "manhole": "أمّن غطاء وإطار فتحة التفتيش فوراً ونسّق مع الجهة المالكة للمرفق.",
    "speed_bump": "أعد علامات وهندسة مطب السرعة إذا كان يسبب ارتطاماً مفاجئاً.",
    "water_puddle": "افحص التصريف وعالج أي حفرة مخفية تحت تجمع المياه كخطر مركب.",
    "road_obstacle": "أزل العائق أو ضع مخاريط فوراً؛ الخطر يعتمد على الحجم والموقع ومسافة الرؤية.",
    "damaged_infrastructure": "أمّن البنية التحتية المتضررة وأبلغ الجهة المالكة.",
}

_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0600-\u06FF]+")
_CITATION_RE = re.compile(r"KB[_\-\s]?0*(\d{1,3})", re.IGNORECASE)
_AR_PREFIXES = ("وال", "بال", "كال", "فال", "ال", "لل", "و", "ف", "ب", "ك", "ل")
_AR_RANGE = re.compile(r"[\u0600-\u06FF]")


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _AR_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    normalized = normalize_text(text)
    base = _TOKEN_RE.findall(normalized)
    tokens: List[str] = []
    for token in base:
        tokens.append(token)
        if _AR_RANGE.search(token) and len(token) > 3:
            for prefix in _AR_PREFIXES:
                if token.startswith(prefix) and len(token) - len(prefix) >= 3:
                    stem = token[len(prefix):]
                    if stem not in tokens:
                        tokens.append(stem)
                    break
    return tokens


def _chunk_to_tokens(chunk: Dict[str, Any]) -> List[str]:
    parts = [
        str(chunk.get("title", "")),
        str(chunk.get("content", "")),
        " ".join(chunk.get("keywords_en", []) or []),
        " ".join(chunk.get("keywords_ar", []) or []),
        str(chunk.get("category", "")),
        " ".join(chunk.get("related_classes", []) or []),
        str(chunk.get("source_standard", "")),
    ]
    return tokenize(" ".join(parts))


class BM25Index:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = [list(doc) for doc in documents]
        self.doc_count = len(self.documents)
        self.doc_lengths = [len(doc) for doc in self.documents]
        self.avgdl = sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        self.term_freqs = [Counter(doc) for doc in self.documents]
        self.doc_freqs: Counter = Counter()
        for tf in self.term_freqs:
            self.doc_freqs.update(tf.keys())
        self.idf = {
            term: math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in self.doc_freqs.items()
        }

    def search(self, query_tokens: Sequence[str], limit: int) -> List[Tuple[int, float]]:
        if not self.doc_count or not query_tokens:
            return []
        scores: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.term_freqs):
            length = self.doc_lengths[idx] or 1
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * length / max(self.avgdl, 1e-6))
                score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-6)
            if score > 0.0:
                scores.append((idx, score))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores[:limit]


class DenseIndex:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.model = None
        self.transformer = None
        self.tokenizer = None
        self.embeddings = None
        self.faiss_index = None
        self.model_name = BASE_EMBEDDING_MODEL
        self.backend = "unavailable"
        self.encoder = "unavailable"
        self.error: Optional[str] = None
        self._loaded = False

    def _resolve_model(self) -> str:
        if self.cfg.retriever_dir and Path(self.cfg.retriever_dir).exists():
            return str(self.cfg.retriever_dir)
        return BASE_EMBEDDING_MODEL

    def _load_model(self) -> bool:
        if self._loaded:
            return self.model is not None or self.transformer is not None
        self._loaded = True
        self.model_name = self._resolve_model()
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
            self.transformer = None
            self.tokenizer = None
            self.encoder = "sentence-transformers"
            self.backend = "sentence-transformers"
            self.error = None
            return True
        except Exception as sentence_exc:
            try:
                from transformers import AutoModel, AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.transformer = AutoModel.from_pretrained(self.model_name)
                self.transformer.to(self.cfg.device).eval()
                self.model = None
                self.encoder = "transformers"
                self.backend = "transformers"
                self.error = f"sentence-transformers unavailable; using transformers ({sentence_exc})"
                return True
            except Exception as transformer_exc:
                self.model = None
                self.transformer = None
                self.tokenizer = None
                self.encoder = "unavailable"
                self.backend = "unavailable"
                self.error = (
                    f"sentence-transformers: {sentence_exc}; "
                    f"transformers: {transformer_exc}"
                )
                return False

    def _encode(self, texts: Sequence[str]):
        import numpy as np

        if self.model is not None:
            embeddings = self.model.encode(
                list(texts),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(embeddings, dtype="float32")
        import torch

        inputs = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        device = next(self.transformer.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self.transformer(**inputs)
        token_embeddings = outputs.last_hidden_state
        attention = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
        summed = (token_embeddings * attention).sum(dim=1)
        counts = attention.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
        return pooled.cpu().numpy().astype("float32")

    def build(self, texts: Sequence[str]) -> bool:
        with self.lock:
            if not self._load_model():
                return False
            try:
                import numpy as np

                embeddings = self._encode([f"passage: {text}" for text in texts])
                self.embeddings = np.asarray(embeddings, dtype="float32")
                try:
                    import faiss

                    index = faiss.IndexFlatIP(self.embeddings.shape[1])
                    index.add(self.embeddings)
                    self.faiss_index = index
                    self.backend = f"faiss+{self.encoder}"
                except Exception:
                    self.faiss_index = None
                    self.backend = f"numpy+{self.encoder}"
                self.error = None
                return True
            except Exception as exc:
                self.error = str(exc)
                self.embeddings = None
                self.faiss_index = None
                self.backend = "unavailable"
                return False

    @property
    def available(self) -> bool:
        return (self.model is not None or self.transformer is not None) and self.embeddings is not None

    def search(self, query: str, limit: int) -> List[Tuple[int, float]]:
        if not self.available:
            return []
        try:
            import numpy as np

            vector = self._encode([f"query: {query}"])
            vector = np.asarray(vector, dtype="float32")
            if self.faiss_index is not None:
                scores, indices = self.faiss_index.search(vector, limit)
                return [
                    (int(idx), float(score))
                    for idx, score in zip(indices[0], scores[0])
                    if int(idx) >= 0
                ]
            sims = (self.embeddings @ vector[0]).tolist()
            ranked = sorted(enumerate(sims), key=lambda pair: pair[1], reverse=True)
            return ranked[:limit]
        except Exception as exc:
            self.error = str(exc)
            return []


class GeminiClient:
    STATIC_FLASH_FALLBACKS = (
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-flash-latest",
    )

    def __init__(self, api_key: Optional[str]):
        self.api_key = api_key
        self.lock = threading.RLock()
        self.client = None
        self.types = None
        self.model: Optional[str] = None
        self.models: List[str] = []
        self.working_model: Optional[str] = None
        self.discovered = False
        self.error: Optional[str] = None
        self.last_fallback_reason: Optional[str] = None
        self._deprioritized: set[str] = set()
        self._init()

    def _init(self) -> None:
        if not self.api_key:
            self.error = "GEMINI_API_KEY is not set"
            safe_log(f"[Gemini] Disabled: {self.error}")
            return
        try:
            from google import genai
            from google.genai import types

            self.client = genai.Client(api_key=self.api_key)
            self.types = types
        except Exception as exc:
            self.client = None
            self.error = f"Client init failed: {exc}"
            safe_log(f"[Gemini] {self.error}")

    @property
    def available(self) -> bool:
        return self.client is not None

    @staticmethod
    def _version_key(name: str) -> Tuple[float, float, int, int, int]:
        lowered = (name or "").lower()
        match = re.search(r"(\d+)(?:\.(\d+))?", lowered)
        major = float(match.group(1)) if match else 0.0
        minor = float(match.group(2) or 0.0) if match else 0.0
        is_full = 0 if "lite" in lowered else 1
        is_stable = 0 if any(tag in lowered for tag in ("preview", "exp", "latest")) else 1
        is_versioned = 1 if match else 0
        return (major, minor, is_full, is_stable, is_versioned)

    @staticmethod
    def _summarize_error(exc: Exception, model: Optional[str] = None) -> str:
        raw = str(exc or "").strip()
        lowered = raw.lower()
        prefix = f"{model}: " if model else ""
        if "api_key_invalid" in lowered or "api key not valid" in lowered or "401" in lowered:
            return f"{prefix}Invalid or unauthorized GEMINI_API_KEY"
        if "403" in lowered or "permission_denied" in lowered:
            return f"{prefix}403 PERMISSION_DENIED (check API key permissions)"
        if "429" in lowered or "resource_exhausted" in lowered or "quota" in lowered:
            return f"{prefix}429 RESOURCE_EXHAUSTED (quota/rate limit exceeded)"
        if "503" in lowered or "unavailable" in lowered or "overloaded" in lowered:
            return f"{prefix}503 UNAVAILABLE (transient demand spike)"
        if "404" in lowered or "not_found" in lowered:
            return f"{prefix}404 NOT_FOUND (model unavailable)"
        if "400" in lowered or "invalid_argument" in lowered:
            return f"{prefix}400 INVALID_ARGUMENT"
        first_line = raw.splitlines()[0] if raw else exc.__class__.__name__
        return f"{prefix}{first_line[:160]}"

    def discover(self) -> Optional[str]:
        with self.lock:
            if not self.available:
                return None
            if self.discovered and self.models:
                return self.working_model or self.model
            self.discovered = True
            candidates: List[str] = []
            try:
                for model in self.client.models.list():
                    raw = getattr(model, "name", "") or ""
                    name = raw.split("/")[-1]
                    lowered = name.lower()
                    if "flash" not in lowered:
                        continue
                    if any(
                        token in lowered
                        for token in ("thinking", "image", "tts", "live", "embedding", "vision", "audio", "omni")
                    ):
                        continue
                    methods = getattr(model, "supported_generation_methods", None) or []
                    if methods and "generateContent" not in methods:
                        actions = getattr(model, "supported_actions", None)
                        if not actions or "generateContent" not in actions:
                            continue
                    if name not in candidates:
                        candidates.append(name)
            except Exception as exc:
                self.error = self._summarize_error(exc)
                safe_log(f"[Gemini] Model discovery failed: {exc}")
            if candidates:
                candidates.sort(key=self._version_key, reverse=True)
                self.models = candidates
                self.model = candidates[0]
                safe_log(f"[Gemini] Discovered Flash candidates: {self.models}")
            else:
                self.models = list(self.STATIC_FLASH_FALLBACKS)
                self.model = self.models[0]
                safe_log(f"[Gemini] Using static Flash fallback candidates: {self.models}")
            return self.model

    def _fallback_models(self) -> List[str]:
        self.discover()
        ordered: List[str] = []
        for name in [self.working_model, *self.models, *self.STATIC_FLASH_FALLBACKS]:
            if name and name not in ordered:
                ordered.append(name)
        preferred = [m for m in ordered if m not in self._deprioritized]
        deprioritized = [m for m in ordered if m in self._deprioritized]
        return preferred + deprioritized

    def _generate_once(self, model: str, system: str, prompt: str, json_mode: bool) -> str:
        base_kwargs: Dict[str, Any] = {
            "system_instruction": system,
            "temperature": 0.2,
            "max_output_tokens": 1600,
        }
        if json_mode:
            base_kwargs["response_mime_type"] = "application/json"

        attempts: List[Dict[str, Any]] = []
        try:
            with_think = dict(base_kwargs)
            with_think["thinking_config"] = self.types.ThinkingConfig(thinking_budget=0)
            attempts.append(with_think)
        except Exception:
            pass
        attempts.append(base_kwargs)

        last_exc: Optional[Exception] = None
        for idx, cfg_kwargs in enumerate(attempts):
            try:
                config = self.types.GenerateContentConfig(**cfg_kwargs)
                response = self.client.models.generate_content(model=model, contents=prompt, config=config)
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError("Gemini returned an empty response")
                return text.strip()
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                # Some Flash/Lite models (e.g. gemini-3.5-flash-lite) reject thinking_budget=0 with 400.
                if idx == 0 and len(attempts) > 1 and ("400" in msg or "invalid_argument" in msg or "thinking" in msg):
                    continue
                raise
        raise last_exc or RuntimeError("Gemini generation failed")

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> Optional[str]:
        if not self.available:
            self.last_fallback_reason = self.error or "GEMINI_API_KEY is not configured"
            return None
        summaries: List[str] = []
        for model in self._fallback_models():
            for attempt in range(2):
                try:
                    text = self._generate_once(model, system, prompt, json_mode)
                    self.model = model
                    self.working_model = model
                    self.error = None
                    self.last_fallback_reason = None
                    safe_log(f"[Gemini] Generated response using {model}")
                    return text
                except Exception as exc:
                    message = str(exc).lower()
                    summary = self._summarize_error(exc, model=model)
                    safe_log(f"[Gemini] {model} attempt {attempt + 1} failed -> {exc}")
                    retryable_5xx = any(
                        token in message for token in ("503", "unavailable", "overloaded")
                    )
                    if retryable_5xx and attempt == 0:
                        time.sleep(0.6)
                        continue
                    if any(
                        token in message
                        for token in ("404", "not_found", "403", "permission_denied", "429", "resource_exhausted", "quota")
                    ):
                        self._deprioritized.add(model)
                    summaries.append(summary)
                    break
        non_404 = [s for s in summaries if "404 NOT_FOUND" not in s]
        chosen = non_404[0] if non_404 else (summaries[0] if summaries else "Gemini generation failed")
        self.error = chosen
        self.last_fallback_reason = chosen
        safe_log(f"[Gemini] All Flash candidates exhausted; falling back to Deterministic Template ({chosen})")
        return None


class RagEngine:
    def __init__(self, cfg: AppConfig = settings):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.chunks: List[Dict[str, Any]] = []
        self.chunk_lookup: Dict[str, Dict[str, Any]] = {}
        self.bm25: Optional[BM25Index] = None
        self.dense = DenseIndex(cfg)
        self.gemini = GeminiClient(cfg.gemini_api_key)
        self.load_error: Optional[str] = None
        self._loaded = False
        self._dense_built = False

    def _load(self) -> None:
        if self._loaded:
            return
        with self.lock:
            if self._loaded:
                return
            self._loaded = True
            path = self.cfg.kb_path or (self.cfg.root / "kb_chunks.json")
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    raw = json.load(handle)
                self.chunks = [chunk for chunk in raw if chunk.get("chunk_id")]
                self.chunk_lookup = {chunk["chunk_id"]: chunk for chunk in self.chunks}
                self.bm25 = BM25Index([_chunk_to_tokens(chunk) for chunk in self.chunks])
                self.load_error = None
            except Exception as exc:
                self.chunks = []
                self.chunk_lookup = {}
                self.bm25 = None
                self.load_error = str(exc)

    def _ensure_dense(self) -> None:
        if self._dense_built:
            return
        with self.lock:
            if self._dense_built:
                return
            self._dense_built = True
            if not self.chunks:
                return
            texts = [
                f"{chunk.get('title', '')}. {chunk.get('content', '')}"
                for chunk in self.chunks
            ]
            self.dense.build(texts)

    @property
    def retriever_mode(self) -> str:
        if self.cfg.retriever_dir and Path(self.cfg.retriever_dir).exists():
            return "Fine-Tuned"
        return "Base"

    @property
    def backend_name(self) -> str:
        if self.dense.available:
            model_short = Path(self.dense.model_name).name if "/" not in self.dense.model_name else self.dense.model_name.split("/")[-1]
            if self.cfg.retriever_dir and str(self.dense.model_name) == str(self.cfg.retriever_dir):
                return "Fine-Tuned Hybrid RAG (BM25 + FT Dense RRF)"
            return f"Hybrid RAG (BM25 + Dense RRF · {model_short})"
        return "BM25 Retrieval (Dense unavailable)"

    def ensure_ready(self) -> Dict[str, Any]:
        self._load()
        self._ensure_dense()
        return self.status()

    def status(self) -> Dict[str, Any]:
        self._load()
        if self.cfg.preload:
            self._ensure_dense()
        return {
            "loaded": self._loaded,
            "chunks": len(self.chunks),
            "kb_path": str(self.cfg.kb_path) if self.cfg.kb_path else None,
            "backend": self.backend_name,
            "retriever_mode": self.retriever_mode,
            "bm25_available": self.bm25 is not None,
            "dense_requested": True,
            "dense_loaded": self.dense.available,
            "dense_model": self.dense.model_name,
            "dense_backend": self.dense.backend,
            "dense_encoder": self.dense.encoder,
            "dense_error": self.dense.error,
            "gemini_available": self.gemini.available,
            "gemini_model": self.gemini.model,
            "gemini_discovered": self.gemini.discovered,
            "gemini_error": self.gemini.error,
            "rrf": {"dense": DENSE_WEIGHT, "bm25": BM25_WEIGHT, "k": RRF_K},
            "load_error": self.load_error,
        }

    def _rrf_combine(
        self,
        bm25_ranked: Sequence[Tuple[int, float]],
        dense_ranked: Sequence[Tuple[int, float]],
    ) -> List[Tuple[int, float, Optional[int], Optional[int]]]:
        scores: Dict[int, float] = {}
        bm25_rank: Dict[int, int] = {}
        dense_rank: Dict[int, int] = {}
        available: Dict[str, float] = {}

        if bm25_ranked:
            available["bm25"] = BM25_WEIGHT
        if dense_ranked:
            available["dense"] = DENSE_WEIGHT
        total_weight = sum(available.values()) or 1.0

        for rank, (idx, _score) in enumerate(bm25_ranked, start=1):
            bm25_rank[idx] = rank
            scores[idx] = scores.get(idx, 0.0) + (BM25_WEIGHT / total_weight) / (RRF_K + rank)
        for rank, (idx, _score) in enumerate(dense_ranked, start=1):
            dense_rank[idx] = rank
            scores[idx] = scores.get(idx, 0.0) + (DENSE_WEIGHT / total_weight) / (RRF_K + rank)

        combined = [
            (idx, score, bm25_rank.get(idx), dense_rank.get(idx))
            for idx, score in scores.items()
        ]
        combined.sort(key=lambda item: item[1], reverse=True)
        return combined

    def _serialize_result(
        self,
        idx: int,
        score: float,
        bm25_rank: Optional[int],
        dense_rank: Optional[int],
    ) -> Dict[str, Any]:
        chunk = self.chunks[idx]
        content = str(chunk.get("content", ""))
        return {
            "chunk_id": chunk.get("chunk_id"),
            "title": chunk.get("title"),
            "category": chunk.get("category"),
            "source_standard": chunk.get("source_standard"),
            "related_classes": chunk.get("related_classes", []),
            "severity_tier": chunk.get("severity_tier"),
            "rrf_score": round(float(score), 6),
            "bm25_rank": bm25_rank,
            "dense_rank": dense_rank,
            "content": content,
            "content_preview": content[:320] + ("..." if len(content) > 320 else ""),
        }

    def retrieve(self, query: str, top_k: int = 5, lang: str = "en") -> Dict[str, Any]:
        self._load()
        top_k = max(1, min(int(top_k or 5), 12))
        if not self.chunks:
            return {
                "query": query,
                "lang": lang,
                "backend": self.backend_name,
                "results": [],
                "error": self.load_error or "Knowledge base is empty",
            }
        self._ensure_dense()
        query_tokens = tokenize(query)
        pool = max(top_k * 4, CANDIDATE_POOL)
        bm25_ranked = self.bm25.search(query_tokens, pool) if self.bm25 else []
        dense_ranked = self.dense.search(query, pool) if self.dense.available else []
        combined = self._rrf_combine(bm25_ranked, dense_ranked)
        results = [
            self._serialize_result(idx, score, bm25_rank, dense_rank)
            for idx, score, bm25_rank, dense_rank in combined[:top_k]
        ]
        return {
            "query": query,
            "lang": lang,
            "backend": self.backend_name,
            "dense_available": self.dense.available,
            "results": results,
        }

    def _inspection_aspects(self, inspection: Dict[str, Any], lang: str) -> List[str]:
        aspects: List[str] = []
        status = str(inspection.get("road_status", "")).upper()
        if status in STATUS_LABEL_EN:
            aspects.append(status.replace("_", " ").lower() + " road inspection triage")
        counts = inspection.get("counts", {}) or {}
        for defect in inspection.get("asphalt_defects", []) or []:
            code = str(defect.get("damage_code", ""))
            if code:
                name = ASPHALT_NAMES.get(code, {}).get("en", defect.get("damage_name", code))
                aspects.append(f"{code} {name} repair standard severity")
        for hazard in inspection.get("street_hazards", []) or []:
            htype = str(hazard.get("hazard_type", ""))
            if htype:
                name = HAZARD_NAMES.get(htype, {}).get("en", hazard.get("display_name", htype))
                aspects.append(f"{name} street hazard response protocol")
        damaged = _as_float(inspection.get("damaged_asphalt_pct"), 0.0)
        if damaged >= 10.0:
            aspects.append("severe damaged asphalt area emergency prioritisation")
        if counts.get("compound_hazards"):
            aspects.append("water filled pothole compound hazard procedure")
        if not aspects:
            aspects.append("road inspection triage and maintenance prioritisation")
        unique: List[str] = []
        for aspect in aspects:
            if aspect not in unique:
                unique.append(aspect)
        return unique[:8]

    def retrieve_for_inspection(
        self,
        inspection: Dict[str, Any],
        top_k: int = 5,
        lang: str = "en",
    ) -> Dict[str, Any]:
        aspects = self._inspection_aspects(inspection, lang)
        merged: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for aspect in aspects:
            bundle = self.retrieve(aspect, top_k=top_k, lang=lang)
            for rank, item in enumerate(bundle.get("results", []), start=1):
                chunk_id = item["chunk_id"]
                weighted = float(item["rrf_score"]) / (rank + 1.0)
                if chunk_id not in merged:
                    merged[chunk_id] = dict(item)
                    merged[chunk_id]["aspect_score"] = weighted
                    merged[chunk_id]["matched_aspects"] = [aspect]
                    order.append(chunk_id)
                else:
                    merged[chunk_id]["aspect_score"] += weighted
                    merged[chunk_id]["matched_aspects"].append(aspect)
        ranked = sorted(merged.values(), key=lambda item: item["aspect_score"], reverse=True)[:top_k]
        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank
            item["aspect_score"] = round(float(item["aspect_score"]), 6)
        return {
            "aspects": aspects,
            "backend": self.backend_name,
            "results": ranked,
        }

    @staticmethod
    def _context_block(results: Sequence[Dict[str, Any]]) -> str:
        lines: List[str] = []
        for item in results:
            lines.append(
                f"[{item['chunk_id']}] {item.get('title', '')}\n"
                f"Source: {item.get('source_standard', '')}\n"
                f"{item.get('content', '')}"
            )
        return "\n\n".join(lines)

    def _grounding(
        self,
        text: str,
        results: Sequence[Dict[str, Any]],
        inspection: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        retrieved_ids = {item["chunk_id"] for item in results}
        cited: List[str] = []
        for match in _CITATION_RE.finditer(text or ""):
            number = int(match.group(1))
            chunk_id = f"KB_{number:03d}"
            if chunk_id not in cited:
                cited.append(chunk_id)
        valid = [chunk_id for chunk_id in cited if chunk_id in retrieved_ids]
        hallucinated = [chunk_id for chunk_id in cited if chunk_id not in retrieved_ids]
        if cited:
            groundedness = round(len(valid) / len(cited) * 100.0, 1)
        else:
            groundedness = 100.0 if not text else 0.0
        entity_total = 0
        entity_hit = 0
        if inspection:
            entities: List[str] = []
            for defect in inspection.get("asphalt_defects", []) or []:
                entities.append(str(defect.get("damage_code", "")))
            for hazard in inspection.get("street_hazards", []) or []:
                entities.append(str(hazard.get("hazard_type", "")))
            lowered = (text or "").lower()
            for entity in entities:
                if not entity:
                    continue
                entity_total += 1
                token = entity.lower().replace("_", " ")
                if entity.lower() in lowered or token in lowered:
                    entity_hit += 1
        coverage = round(entity_hit / entity_total, 3) if entity_total else 1.0
        return {
            "citations": cited,
            "valid_citations": valid,
            "hallucinated_citations": hallucinated,
            "hallucinated_count": len(hallucinated),
            "groundedness_pct": groundedness,
            "entity_coverage": coverage,
        }

    def _system_prompt(self, lang: str) -> str:
        language = "Arabic" if lang == "ar" else "English"
        return (
            "You are StreetMind, a senior road-inspection and maintenance-planning engineer. "
            "Answer strictly from the provided knowledge-base context and the supplied inspection facts. "
            "Never invent facts, standards, chunk identifiers, or citations. "
            f"Write the entire answer in {language}. "
            "Cite every technical claim with the chunk identifier in square brackets, for example [KB_016]. "
            "Only cite chunk identifiers that appear in the context. "
            "When the evidence is insufficient, state that explicitly instead of guessing. "
            "Prioritise safety, quantify severity, and give concrete field actions."
        )

    def _chat_fallback(
        self,
        message: str,
        results: Sequence[Dict[str, Any]],
        lang: str,
    ) -> str:
        if not results:
            if lang == "ar":
                return "لا توجد مصادر معرفية كافية للإجابة على هذا السؤال. يرجى إعادة صياغته أو تزويدنا بصور الفحص."
            return "No knowledge-base sources are available for this question. Rephrase it or attach an inspection image."
        if lang == "ar":
            lines = [f"الإجابة مستندة إلى قاعدة المعرفة ({self.backend_name}) دون نموذج لغوي متاح:"]
            for item in results[:4]:
                lines.append(f"- [{item['chunk_id']}] {item.get('title', '')}: {item.get('content_preview', '')}")
            lines.append("يرجى التحقق من المرجع الكامل في المصدر المذكور قبل الاعتماد الهندسي.")
            return "\n".join(lines)
        lines = [f"Answer grounded in the knowledge base ({self.backend_name}); the language model is not available:"]
        for item in results[:4]:
            lines.append(f"- [{item['chunk_id']}] {item.get('title', '')}: {item.get('content_preview', '')}")
        lines.append("Verify the full reference in the cited source before relying on it for engineering decisions.")
        return "\n".join(lines)

    def chat(
        self,
        message: str,
        lang: str = "en",
        history: Optional[Sequence[Dict[str, str]]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        started = time.time()
        lang = "ar" if str(lang).lower().startswith("ar") else "en"
        retrieval = self.retrieve(message, top_k=top_k, lang=lang)
        results = retrieval.get("results", [])
        context = self._context_block(results)
        history_block = ""
        if history:
            turns = []
            for turn in history[-6:]:
                role = str(turn.get("role", "user")).capitalize()
                content = str(turn.get("content", ""))
                turns.append(f"{role}: {content}")
            history_block = "Conversation so far:\n" + "\n".join(turns) + "\n\n"
        prompt = (
            f"{history_block}"
            f"Knowledge-base context:\n{context}\n\n"
            f"User question: {message}\n\n"
            "Answer with a concise engineering assessment, then numbered recommended actions, "
            "then a references line listing the cited chunk identifiers."
        )
        answer = self.gemini.generate(self._system_prompt(lang), prompt,
                                      json_mode=False) if self.gemini.available else None
        backend = "Deterministic Template"
        fallback_reason: Optional[str] = None
        if answer:
            backend = f"Gemini ({self.gemini.model})"
        else:
            fallback_reason = self.gemini.last_fallback_reason or self.gemini.error or "GEMINI_API_KEY is not set"
            answer = self._chat_fallback(message, results, lang)
        grounding = self._grounding(answer, results)
        return {
            "answer": answer,
            "lang": lang,
            "backend": backend,
            "is_llm": bool(self.gemini.available and backend.startswith("Gemini")),
            "fallback_reason": fallback_reason,
            "retrieved_chunks": results,
            "retrieval_backend": retrieval.get("backend"),
            "citations": grounding["valid_citations"],
            "groundedness": grounding,
            "generation_time_s": round(time.time() - started, 2),
        }

    def _report_template(self, inspection: Dict[str, Any], results: Sequence[Dict[str, Any]], lang: str) -> Dict[str, Any]:
        status = str(inspection.get("road_status", "CLEAR_GOOD")).upper()
        health = _as_float(inspection.get("road_health_index"), 100.0)
        damaged = _as_float(inspection.get("damaged_asphalt_pct"), 0.0)
        defects = inspection.get("asphalt_defects", []) or []
        hazards = inspection.get("street_hazards", []) or []
        open_vocab = inspection.get("open_vocab_obstacles", []) or []
        priority = STATUS_PRIORITY.get(status, "P3")
        citations = [item["chunk_id"] for item in results[:5]]
        cite_suffix = " ".join(f"[{c}]" for c in citations)

        if lang == "ar":
            label = STATUS_LABEL_AR.get(status, status)
            actions: List[str] = []
            for code in dict.fromkeys(str(d.get("damage_code")) for d in defects):
                if code in ASPHALT_ACTION_AR:
                    actions.append(ASPHALT_ACTION_AR[code])
            for htype in dict.fromkeys(str(h.get("hazard_type")) for h in hazards):
                if htype in HAZARD_ACTION_AR:
                    actions.append(HAZARD_ACTION_AR[htype])
            for obstacle in open_vocab:
                actions.append(
                    f"أزل أو أمّن العائق مفتوح التصنيف ({obstacle.get('obstacle_label')}) وأعد تقييم الممر."
                )
            if not actions:
                actions.append("استمر في المراقبة الدورية وسجل حالة سطح الطريق في الجولة القادمة.")
            actions.append(f"راجع معايير المعالجة في المراجع {cite_suffix} قبل إغلاق أمر العمل.")
            summary = (
                f"أظهر الفحص حالة {label} بمؤشر صحة {health:.1f}/100، "
                f"ونسبة مساحة إسفلت متضررة {damaged:.2f}%، "
                f"مع {len(defects)} عيب إسفلتي و{len(hazards)} خطر طريق و{len(open_vocab)} عائق مفتوح التصنيف. "
                f"الأولوية المقترحة {priority}. " + cite_suffix
            )
            return {
                "headline": f"{label} - أولوية {priority}",
                "summary": summary,
                "priority": priority,
                "actions": actions,
                "citations": citations,
            }

        label = STATUS_LABEL_EN.get(status, status)
        actions_en: List[str] = []
        for code in dict.fromkeys(str(d.get("damage_code")) for d in defects):
            if code in ASPHALT_ACTION_EN:
                actions_en.append(ASPHALT_ACTION_EN[code])
        for htype in dict.fromkeys(str(h.get("hazard_type")) for h in hazards):
            if htype in HAZARD_ACTION_EN:
                actions_en.append(HAZARD_ACTION_EN[htype])
        for obstacle in open_vocab:
            actions_en.append(
                f"Clear or secure the open-vocabulary obstacle ({obstacle.get('obstacle_label')}) and re-check the travel lane."
            )
        if not actions_en:
            actions_en.append("Continue routine monitoring and record the surface condition in the next survey round.")
        actions_en.append(f"Confirm the repair standard against references {cite_suffix} before closing the work order.")
        summary_en = (
            f"Inspection returned {label} with a road health index of {health:.1f}/100 and "
            f"{damaged:.2f}% damaged asphalt area, containing {len(defects)} asphalt defects, "
            f"{len(hazards)} street hazards and {len(open_vocab)} open-vocabulary obstacles. "
            f"Suggested dispatch priority {priority}. " + cite_suffix
        )
        return {
            "headline": f"{label} - Priority {priority}",
            "summary": summary_en,
            "priority": priority,
            "actions": actions_en,
            "citations": citations,
        }

    def _presentation_script(
        self,
        inspection: Dict[str, Any],
        report: Dict[str, Any],
        lang: str,
    ) -> str:
        name = inspection.get("image_name") or "inspection"
        status = inspection.get("road_status") or "UNKNOWN"
        health = inspection.get("road_health_index")
        damaged = inspection.get("damaged_asphalt_pct")
        counts = inspection.get("counts") or {}
        asphalt = counts.get("asphalt_defects", 0)
        hazards = counts.get("street_hazards", 0)
        obstacles = counts.get("open_vocab_obstacles", 0)
        priority = report.get("priority") or "P3"
        actions = report.get("actions") or []
        citations = report.get("citations") or []
        cite_text = ", ".join(f"[{item}]" for item in citations[:5]) or "n/a"
        health_text = "n/a" if health is None else str(health)
        damaged_text = "n/a" if damaged is None else f"{damaged}%"
        action_text = "; ".join(str(item) for item in actions[:4]) or "inspect and schedule repair"
        if lang == "ar":
            lines = [
                f"سكربت العرض للصورة {name}.",
                f"1. الحالة: الطريق بحالة {status} ومؤشر الصحة {health_text} من 100، ونسبة الأسفلت المتضرر {damaged_text}.",
                f"2. الأدلة: تم رصد {asphalt} عيب أسفلت و {hazards} خطر طريق و {obstacles} عائق مفتوح المفردات.",
                f"3. الأولوية: تنفيذ أمر العمل بالأولوية {priority} وفق الإجراءات أدناه.",
                f"4. الإجراءات: {action_text}.",
                f"5. المصادر: {cite_text}. جميع التوصيات مستندة إلى مقاطع قاعدة المعرفة المذكورة.",
            ]
            return "\n".join(lines)
        lines = [
            f"Presentation script for {name}.",
            f"1. Condition: the road is {status} with a health index of {health_text}/100 and {damaged_text} damaged asphalt.",
            f"2. Evidence: {asphalt} asphalt defects, {hazards} street hazards and {obstacles} open-vocabulary obstacles were detected.",
            f"3. Priority: dispatch this work order as {priority} using the actions below.",
            f"4. Actions: {action_text}.",
            f"5. Sources: {cite_text}. All recommendations are grounded in the cited knowledge-base chunks.",
        ]
        return "\n".join(lines)

    def generate_report(
        self,
        inspection: Dict[str, Any],
        lang: str = "en",
        top_k: int = 5,
    ) -> Dict[str, Any]:
        started = time.time()
        lang = "ar" if str(lang).lower().startswith("ar") else "en"
        bundle = self.retrieve_for_inspection(inspection, top_k=top_k, lang=lang)
        results = bundle.get("results", [])
        template = self._report_template(inspection, results, lang)
        context = self._context_block(results)
        facts = {
            "image_name": inspection.get("image_name"),
            "road_status": inspection.get("road_status"),
            "road_health_index": inspection.get("road_health_index"),
            "damaged_asphalt_pct": inspection.get("damaged_asphalt_pct"),
            "road_coverage_pct": inspection.get("road_coverage_pct"),
            "counts": inspection.get("counts"),
            "defect_summary": inspection.get("defect_summary"),
            "hazard_summary": inspection.get("hazard_summary"),
            "asphalt_defects": [
                {k: d.get(k) for k in ("damage_code", "damage_name", "confidence", "location", "road_area_pct")}
                for d in inspection.get("asphalt_defects", []) or []
            ],
            "street_hazards": [
                {k: h.get(k) for k in ("hazard_type", "display_name", "confidence", "location")}
                for h in inspection.get("street_hazards", []) or []
            ],
            "open_vocab_obstacles": [
                {k: o.get(k) for k in ("obstacle_label", "confidence", "location")}
                for o in inspection.get("open_vocab_obstacles", []) or []
            ],
        }
        prompt = (
            f"Knowledge-base context:\n{context}\n\n"
            f"Inspection facts (JSON):\n{json.dumps(facts, ensure_ascii=False)}\n\n"
            "Produce a JSON object with keys: headline (string), summary (string), "
            "priority (one of P1, P2, P3, P4), actions (array of 3-6 strings), "
            "citations (array of chunk ids actually used). "
            "Include the exact road_health_index (formatted as X/100, e.g. 0.0/100) and damaged_asphalt_pct from the facts. "
            "Every action must be grounded in the context and facts. "
            f"Write headline, summary and actions in {'Arabic' if lang == 'ar' else 'English'}."
        )
        raw = self.gemini.generate(self._system_prompt(lang), prompt, json_mode=True) if self.gemini.available else None
        report = dict(template)
        backend = "Deterministic Template"
        fallback_reason: Optional[str] = None
        if raw:
            parsed = None
            parse_error: Optional[str] = None
            try:
                parsed = json.loads(raw)
            except Exception as exc:
                parse_error = str(exc)
                start = raw.find("{")
                end = raw.rfind("}")
                if start >= 0 and end > start:
                    try:
                        parsed = json.loads(raw[start:end + 1])
                        parse_error = None
                    except Exception as inner_exc:
                        parse_error = str(inner_exc)
                        parsed = None
            if isinstance(parsed, dict):
                if parsed.get("headline"):
                    report["headline"] = str(parsed["headline"])
                if parsed.get("summary"):
                    report["summary"] = str(parsed["summary"])
                if str(parsed.get("priority", "")).upper() in {"P1", "P2", "P3", "P4"}:
                    report["priority"] = str(parsed["priority"]).upper()
                if isinstance(parsed.get("actions"), list) and parsed["actions"]:
                    report["actions"] = [str(item) for item in parsed["actions"]][:8]
                if isinstance(parsed.get("citations"), list) and parsed["citations"]:
                    report["citations"] = [str(item) for item in parsed["citations"]]
                backend = f"Gemini ({self.gemini.model})"
                report["narrative"] = raw
            else:
                fallback_reason = f"Gemini ({self.gemini.model}) returned non-JSON output: {parse_error or 'invalid structure'}"
                safe_log(f"[Gemini] Report JSON parse fallback -> {fallback_reason}")
        else:
            fallback_reason = self.gemini.last_fallback_reason or self.gemini.error or "GEMINI_API_KEY is not set"
        citation_text = " ".join(f"[{str(c)}]" for c in (report.get("citations") or []))
        combined_text = " ".join(
            [report.get("headline", ""), report.get("summary", "")] + list(report.get("actions", [])) + [citation_text]
        )
        grounding = self._grounding(combined_text, results, inspection)
        report["citations"] = grounding["valid_citations"] or report.get("citations", [])
        script = self._presentation_script(inspection, report, lang)
        report["presentation_script"] = script
        return {
            "report": report,
            "lang": lang,
            "backend": backend,
            "is_llm": backend.startswith("Gemini"),
            "fallback_reason": fallback_reason,
            "retrieved_chunks": results,
            "retrieval_backend": bundle.get("backend"),
            "aspects": bundle.get("aspects", []),
            "groundedness": grounding,
            "presentation_script": script,
            "generation_time_s": round(time.time() - started, 2),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def class_reference(self) -> List[Dict[str, Any]]:
        return CLASS_ENCYCLOPEDIA
