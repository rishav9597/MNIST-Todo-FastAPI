from __future__ import annotations

import base64
from collections import OrderedDict
import importlib.util
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("vision_ocr")

ALLOWED_MODES: frozenset[str] = frozenset({"general", "handwriting", "digit"})
ALLOWED_THRESHOLDS: frozenset[str] = frozenset({"adaptive", "otsu"})
ALLOWED_INKS: frozenset[str] = frozenset({"dark", "light"})

DEFAULT_ALLOWED_LANGUAGES: frozenset[str] = frozenset(
    {
        "en",
        "es",
        "fr",
        "de",
        "it",
        "pt",
        "nl",
        "pl",
        "ru",
        "ar",
        "hi",
        "ja",
        "ko",
        "ch_sim",
        "ch_tra",
    }
)
MAX_LANGUAGES_PER_REQUEST = 3
MAX_EASYOCR_CACHE_SIZE = 2
MAX_HANDWRITING_LINES = 32
DEFAULT_INFERENCE_TIMEOUT_S = 30.0
MAX_ANNOTATED_DIM = 1280
MAX_TAGS_PER_TASK = 20
MAX_TAG_LENGTH = 32


class OCRInputError(ValueError):
    """Raised when caller-supplied OCR inputs or parameters are invalid."""


class OCRBackendUnavailableError(RuntimeError):
    """Raised when an OCR backend dependency or model artifact is unavailable."""


class OCRTimeoutError(TimeoutError):
    """Raised when an OCR inference operation exceeds its wall-clock budget."""


@runtime_checkable
class OCREngineProtocol(Protocol):
    """Structural contract for OCR engine implementations."""

    def status(self) -> dict[str, Any]:
        """Return availability and loaded-state metadata for configured backends."""

    def recognize(
        self,
        bgr: np.ndarray,
        mode: str = "general",
        languages: list[str] | None = None,
        threshold: str = "adaptive",
        ink: str = "dark",
    ) -> dict[str, Any]:
        """Run OCR in the requested mode and return structured results."""


def _validate_bgr(bgr: np.ndarray) -> None:
    """Validate that input is a non-empty 3-channel uint8 BGR image."""
    if not isinstance(bgr, np.ndarray):
        raise OCRInputError("Image input must be a numpy.ndarray.")
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise OCRInputError("Image must have shape (H, W, 3) in BGR channel order.")
    if bgr.shape[0] <= 0 or bgr.shape[1] <= 0:
        raise OCRInputError("Image dimensions must be non-empty.")
    if bgr.dtype != np.uint8:
        raise OCRInputError("Image array must have dtype uint8.")


def encode_bgr_to_base64(bgr: np.ndarray, max_dim: int = MAX_ANNOTATED_DIM) -> str:
    """Encode a BGR image as a bounded-size PNG data URI for frontend display."""
    _validate_bgr(bgr)
    h, w = bgr.shape[:2]
    preview = bgr
    if max_dim > 0 and max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        preview = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".png", preview)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _sort_regions_reading_order(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort OCR bounding boxes top-to-bottom into lines, then left-to-right."""
    if not regions:
        return []
    heights = [r["bbox"][3] for r in regions]
    line_tol = max(12.0, float(np.median(heights)) * 0.6)

    sorted_by_y = sorted(regions, key=lambda r: r["bbox"][1] + r["bbox"][3] / 2.0)
    lines: list[list[dict[str, Any]]] = []
    for reg in sorted_by_y:
        cy = reg["bbox"][1] + reg["bbox"][3] / 2.0
        if not lines:
            lines.append([reg])
            continue
        prev_cy = float(np.mean([r["bbox"][1] + r["bbox"][3] / 2.0 for r in lines[-1]]))
        if abs(cy - prev_cy) <= line_tol:
            lines[-1].append(reg)
        else:
            lines.append([reg])

    ordered: list[dict[str, Any]] = []
    for line_idx, line in enumerate(lines):
        line.sort(key=lambda r: r["bbox"][0])
        for item in line:
            ordered.append({**item, "line_index": line_idx})
    return ordered


def _annotate_regions(bgr: np.ndarray, regions: list[dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes and recognized labels on a copy of the input image."""
    annotated = bgr.copy()
    for reg in regions:
        x, y, w, h = reg["bbox"]
        label = f"{reg['text']} ({reg['confidence'] * 100:.0f}%)"
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 90), 2)
        cv2.putText(
            annotated,
            label[:48],
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 40, 40),
            2,
            cv2.LINE_AA,
        )
    return annotated


def _segment_handwritten_lines(
    bgr: np.ndarray,
    *,
    max_lines: int = MAX_HANDWRITING_LINES,
) -> list[tuple[int, int, int, int]]:
    """Detect horizontal text line bounding boxes for TrOCR using morphological dilation."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    light_bg = float(np.median(border)) > 127.0

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh_type = cv2.THRESH_BINARY_INV if light_bg else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, thresh_type | cv2.THRESH_OTSU)

    ink_ratio = float(np.count_nonzero(binary)) / float(h * w)
    if ink_ratio < 0.0005 or ink_ratio > 0.85:
        return []

    kx = max(25, w // 10)
    ky = max(3, h // 90)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    merged = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    pad_x, pad_y = 10, 8
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bh < 12 or bw < 12:
            continue
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        boxes.append((x0, y0, x1 - x0, y1 - y0))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes[:max_lines]


class UnifiedOCREngine:
    """Lazy-loading multi-backend recognizer supporting text, sentences, and MNIST digits."""

    def __init__(
        self,
        mnist_model_path: Path = Path("high_acc_mnist.keras"),
        mnist_backend: str = "keras",
        trocr_model_id: str = "microsoft/trocr-base-handwritten",
        *,
        allowed_languages: frozenset[str] = DEFAULT_ALLOWED_LANGUAGES,
        max_languages_per_request: int = MAX_LANGUAGES_PER_REQUEST,
        max_easyocr_cache_size: int = MAX_EASYOCR_CACHE_SIZE,
        max_handwriting_lines: int = MAX_HANDWRITING_LINES,
        inference_timeout_s: float = DEFAULT_INFERENCE_TIMEOUT_S,
        easyocr_factory: Callable[[tuple[str, ...]], Any] | None = None,
        trocr_factory: Callable[[str], tuple[Any, Any, str]] | None = None,
        mnist_factory: Callable[[Path, str], Callable[[np.ndarray], np.ndarray]] | None = None,
    ) -> None:
        if max_languages_per_request < 1:
            raise ValueError("max_languages_per_request must be >= 1.")
        if max_easyocr_cache_size < 1:
            raise ValueError("max_easyocr_cache_size must be >= 1.")
        if max_handwriting_lines < 1:
            raise ValueError("max_handwriting_lines must be >= 1.")
        if inference_timeout_s <= 0.0:
            raise ValueError("inference_timeout_s must be > 0.")

        self.mnist_model_path = mnist_model_path
        self.mnist_backend = mnist_backend
        self.trocr_model_id = trocr_model_id
        self.allowed_languages = frozenset(lang.strip().lower() for lang in allowed_languages)
        self.max_languages_per_request = max_languages_per_request
        self.max_easyocr_cache_size = max_easyocr_cache_size
        self.max_handwriting_lines = max_handwriting_lines
        self.inference_timeout_s = inference_timeout_s

        self._easyocr_factory = easyocr_factory
        self._trocr_factory = trocr_factory
        self._mnist_factory = mnist_factory

        self._easyocr_lock = threading.Lock()
        self._trocr_lock = threading.Lock()
        self._mnist_lock = threading.Lock()

        self._easyocr_readers: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._trocr_processor: Any = None
        self._trocr_model: Any = None
        self._trocr_device: str = "cpu"
        self._mnist_predictor: Callable[[np.ndarray], np.ndarray] | None = None

    @staticmethod
    def _has_package(name: str) -> bool:
        """Check package availability without importing heavy modules."""
        return importlib.util.find_spec(name) is not None

    def status(self) -> dict[str, Any]:
        """Report installed and currently loaded backends without triggering imports."""
        with self._easyocr_lock:
            loaded_langs = [list(k) for k in self._easyocr_readers]
        return {
            "easyocr_installed": self._has_package("easyocr"),
            "trocr_installed": self._has_package("transformers") and self._has_package("torch"),
            "mnist_model_exists": self.mnist_model_path.exists(),
            "loaded_easyocr_langs": loaded_langs,
            "trocr_loaded": self._trocr_model is not None,
            "mnist_loaded": self._mnist_predictor is not None,
        }

    def _normalize_languages(self, languages: list[str] | None) -> tuple[str, ...]:
        """Validate and canonicalize EasyOCR language codes against the allowlist."""
        cleaned = [lang.strip().lower() for lang in (languages or ["en"]) if lang.strip()]
        unique_sorted = tuple(sorted(set(cleaned))) or ("en",)
        if len(unique_sorted) > self.max_languages_per_request:
            raise OCRInputError(
                f"At most {self.max_languages_per_request} languages may be requested at once."
            )
        disallowed = [lang for lang in unique_sorted if lang not in self.allowed_languages]
        if disallowed:
            raise OCRInputError(
                f"Unsupported language code(s): {', '.join(disallowed)}. "
                f"Allowed: {', '.join(sorted(self.allowed_languages))}."
            )
        return unique_sorted

    # --- Backend 1: EasyOCR ---
    def _get_easyocr(self, key: tuple[str, ...]) -> Any:
        """Return a cached EasyOCR reader using bounded LRU eviction (caller holds lock)."""
        if key in self._easyocr_readers:
            self._easyocr_readers.move_to_end(key)
            return self._easyocr_readers[key]

        if self._easyocr_factory is not None:
            reader = self._easyocr_factory(key)
        else:
            try:
                import easyocr
                import torch
            except ImportError as exc:
                raise OCRBackendUnavailableError(
                    "EasyOCR backend unavailable. Install with: pip install easyocr torch"
                ) from exc
            use_gpu = bool(torch.cuda.is_available())
            logger.info("Loading EasyOCR reader langs=%s gpu=%s", key, use_gpu)
            reader = easyocr.Reader(list(key), gpu=use_gpu)

        while len(self._easyocr_readers) >= self.max_easyocr_cache_size:
            evicted_key, _ = self._easyocr_readers.popitem(last=False)
            logger.info("Evicted EasyOCR reader from cache: langs=%s", evicted_key)

        self._easyocr_readers[key] = reader
        return reader

    def recognize_general(self, bgr: np.ndarray, languages: list[str]) -> dict[str, Any]:
        """Run general printed/scene OCR using EasyOCR."""
        _validate_bgr(bgr)
        lang_key = self._normalize_languages(languages)
        started = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        with self._easyocr_lock:
            reader = self._get_easyocr(lang_key)
            raw_results = reader.readtext(rgb, detail=1, paragraph=False)

        regions: list[dict[str, Any]] = []
        for pts, text, conf in raw_results:
            cleaned = str(text).strip()
            if not cleaned:
                continue
            xs = [int(round(p[0])) for p in pts]
            ys = [int(round(p[1])) for p in pts]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            regions.append(
                {
                    "text": cleaned,
                    "confidence": round(float(np.clip(conf, 0.0, 1.0)), 4),
                    "bbox": [x0, y0, max(1, x1 - x0), max(1, y1 - y0)],
                }
            )

        ordered = _sort_regions_reading_order(regions)
        lines_map: dict[int, list[str]] = {}
        for region in ordered:
            lines_map.setdefault(region["line_index"], []).append(region["text"])
        lines = [" ".join(words) for _, words in sorted(lines_map.items())]
        full_text = "\n".join(lines)
        avg_conf = float(np.mean([r["confidence"] for r in ordered])) if ordered else 0.0
        annotated = _annotate_regions(bgr, ordered)

        return {
            "mode": "general",
            "detected": bool(ordered),
            "text": full_text,
            "lines": lines,
            "regions": ordered,
            "avg_confidence": round(avg_conf, 4),
            "infer_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "annotated_image": encode_bgr_to_base64(annotated),
        }

    # --- Backend 2: TrOCR ---
    def _get_trocr(self) -> tuple[Any, Any, str]:
        """Lazy-load TrOCR processor and model (caller holds lock)."""
        if self._trocr_model is None:
            if self._trocr_factory is not None:
                self._trocr_processor, self._trocr_model, self._trocr_device = (
                    self._trocr_factory(self.trocr_model_id)
                )
            else:
                try:
                    import torch
                    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                except ImportError as exc:
                    raise OCRBackendUnavailableError(
                        "TrOCR backend unavailable. Install with: pip install transformers torch pillow"
                    ) from exc
                self._trocr_device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Loading TrOCR '%s' on %s", self.trocr_model_id, self._trocr_device)
                self._trocr_processor = TrOCRProcessor.from_pretrained(self.trocr_model_id)
                self._trocr_model = VisionEncoderDecoderModel.from_pretrained(self.trocr_model_id)
                self._trocr_model.to(self._trocr_device)
                self._trocr_model.eval()
        return self._trocr_processor, self._trocr_model, self._trocr_device

    @staticmethod
    def _estimate_generation_confidence(scores: Any) -> float:
        """Estimate token confidence from decoder step logits."""
        if not scores:
            return 0.0
        step_confs: list[float] = []
        for step_logits in scores:
            if hasattr(step_logits, "detach"):
                logits_np = step_logits.detach().cpu().numpy().astype(np.float64)
            else:
                logits_np = np.asarray(step_logits, dtype=np.float64)
            shifted = logits_np - np.max(logits_np, axis=-1, keepdims=True)
            exp_vals = np.exp(shifted)
            probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
            step_confs.append(float(np.max(probs)))
        return float(np.mean(step_confs)) if step_confs else 0.0

    def recognize_handwriting(self, bgr: np.ndarray) -> dict[str, Any]:
        """Run line-segmented handwriting OCR with bounded line count and time budget."""
        _validate_bgr(bgr)
        started = time.perf_counter()
        deadline = started + self.inference_timeout_s

        boxes = _segment_handwritten_lines(bgr, max_lines=self.max_handwriting_lines)
        if not boxes:
            return {
                "mode": "handwriting",
                "detected": False,
                "text": "",
                "lines": [],
                "regions": [],
                "avg_confidence": 0.0,
                "infer_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "annotated_image": encode_bgr_to_base64(bgr),
            }

        rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        regions: list[dict[str, Any]] = []
        lines: list[str] = []

        with self._trocr_lock:
            processor, model, device = self._get_trocr()
            torch_mod: Any = None
            if self._trocr_factory is None:
                import torch as torch_mod  # Guaranteed importable after _get_trocr()

            for idx, (x, y, w, h) in enumerate(boxes):
                if time.perf_counter() > deadline:
                    raise OCRTimeoutError(
                        f"Handwriting OCR exceeded time budget of {self.inference_timeout_s:.1f}s "
                        f"after processing {idx}/{len(boxes)} lines."
                    )
                crop = Image.fromarray(rgb_full[y : y + h, x : x + w])
                encoded = processor(images=crop, return_tensors="pt")
                pixel_values = encoded.pixel_values
                if hasattr(pixel_values, "to"):
                    pixel_values = pixel_values.to(device)

                if torch_mod is not None:
                    with torch_mod.no_grad():
                        out = model.generate(
                            pixel_values,
                            max_new_tokens=64,
                            return_dict_in_generate=True,
                            output_scores=True,
                        )
                else:
                    out = model.generate(
                        pixel_values,
                        max_new_tokens=64,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )

                text = str(
                    processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
                ).strip()
                conf = self._estimate_generation_confidence(getattr(out, "scores", None))

                if text:
                    lines.append(text)
                    regions.append(
                        {
                            "text": text,
                            "confidence": round(float(np.clip(conf, 0.0, 1.0)), 4),
                            "bbox": [x, y, w, h],
                            "line_index": idx,
                        }
                    )

        avg_conf = float(np.mean([r["confidence"] for r in regions])) if regions else 0.0
        annotated = _annotate_regions(bgr, regions)
        return {
            "mode": "handwriting",
            "detected": bool(regions),
            "text": "\n".join(lines),
            "lines": lines,
            "regions": regions,
            "avg_confidence": round(avg_conf, 4),
            "infer_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "annotated_image": encode_bgr_to_base64(annotated),
        }

    # --- Backend 3: Custom MNIST CNN ---
    def recognize_single_digit(
        self,
        bgr: np.ndarray,
        threshold: str = "adaptive",
        ink: str = "dark",
    ) -> dict[str, Any]:
        """Run single-digit recognition using the trained MNIST model."""
        _validate_bgr(bgr)
        if threshold not in ALLOWED_THRESHOLDS:
            raise OCRInputError("threshold must be 'adaptive' or 'otsu'.")
        if ink not in ALLOWED_INKS:
            raise OCRInputError("ink must be 'dark' or 'light'.")

        started = time.perf_counter()
        if self._mnist_factory is None and not self.mnist_model_path.exists():
            raise OCRBackendUnavailableError(
                f"MNIST model '{self.mnist_model_path}' not found. "
                "Train it via `python mnist_vision.py train` or use 'general'/'handwriting' mode."
            )

        try:
            from mnist_vision import IMG_SIZE, DigitPreprocessor, PreprocessConfig, build_predictor
        except ImportError as exc:
            raise OCRBackendUnavailableError(
                f"MNIST backend dependencies unavailable: {exc}"
            ) from exc

        preprocessor = DigitPreprocessor(PreprocessConfig(threshold=threshold, ink=ink))
        prep = preprocessor(bgr)
        if prep.model_input is None:
            return {
                "mode": "digit",
                "detected": False,
                "text": "",
                "lines": [],
                "regions": [],
                "probabilities": [0.0] * 10,
                "avg_confidence": 0.0,
                "infer_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "annotated_image": encode_bgr_to_base64(bgr),
            }

        model_batch = prep.model_input.reshape(1, IMG_SIZE, IMG_SIZE, 1)
        with self._mnist_lock:
            if self._mnist_predictor is None:
                if self._mnist_factory is not None:
                    self._mnist_predictor = self._mnist_factory(
                        self.mnist_model_path, self.mnist_backend
                    )
                else:
                    self._mnist_predictor = build_predictor(
                        self.mnist_model_path, self.mnist_backend
                    )
            probs = self._mnist_predictor(model_batch)

        probs_arr = np.asarray(probs, dtype=np.float64).reshape(-1)
        digit = int(np.argmax(probs_arr))
        conf = float(np.clip(probs_arr[digit], 0.0, 1.0))
        bbox = list(prep.bbox) if prep.bbox is not None else [0, 0, bgr.shape[1], bgr.shape[0]]
        regions = [
            {
                "text": str(digit),
                "confidence": round(conf, 4),
                "bbox": bbox,
                "line_index": 0,
            }
        ]
        annotated = _annotate_regions(bgr, regions)

        return {
            "mode": "digit",
            "detected": True,
            "text": str(digit),
            "lines": [str(digit)],
            "regions": regions,
            "probabilities": [round(float(np.clip(p, 0.0, 1.0)), 4) for p in probs_arr],
            "avg_confidence": round(conf, 4),
            "infer_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "annotated_image": encode_bgr_to_base64(annotated),
        }

    def recognize(
        self,
        bgr: np.ndarray,
        mode: str = "general",
        languages: list[str] | None = None,
        threshold: str = "adaptive",
        ink: str = "dark",
    ) -> dict[str, Any]:
        """Dispatch OCR to the requested backend."""
        if mode == "general":
            return self.recognize_general(bgr, languages or ["en"])
        if mode == "handwriting":
            return self.recognize_handwriting(bgr)
        if mode == "digit":
            return self.recognize_single_digit(bgr, threshold=threshold, ink=ink)
        raise OCRInputError("mode must be one of: 'general', 'handwriting', 'digit'")


# --------------------------------------------------------------------------- #
# Smart To-Do parser (extracts tasks, priorities P0-P9, and #tags from text)
# --------------------------------------------------------------------------- #
_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")
_PRIORITY_RE = re.compile(
    r"(?:\bP([0-9])\b|\bpriority\s*[:=]?\s*([0-9])\b|\[([0-9])\])",
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"#([A-Za-z0-9_-]+)")


def parse_todo_items(
    text: str,
    split_lines: bool = True,
    default_priority: int = 0,
) -> list[dict[str, Any]]:
    """Turn recognized handwritten/printed text into structured to-do items."""
    bounded_default = max(0, min(9, int(default_priority)))
    if split_lines:
        raw_chunks = text.splitlines()
    else:
        cleaned_lines = [_BULLET_RE.sub("", ln).strip() for ln in text.splitlines() if ln.strip()]
        raw_chunks = [" ".join(cleaned_lines)] if cleaned_lines else []

    tasks: list[dict[str, Any]] = []
    for chunk in raw_chunks:
        line = _BULLET_RE.sub("", chunk).strip()
        if not line:
            continue

        priority = bounded_default
        match = _PRIORITY_RE.search(line)
        if match:
            digit_str = next(g for g in match.groups() if g is not None)
            priority = int(digit_str)
            line = (line[: match.start()] + " " + line[match.end() :]).strip()

        raw_tags = _TAG_RE.findall(line)
        normalized_tags = list(
            dict.fromkeys(t.lower()[:MAX_TAG_LENGTH] for t in raw_tags if t)
        )[:MAX_TAGS_PER_TASK]

        clean_title = re.sub(r"\s{2,}", " ", _TAG_RE.sub("", line)).strip(" -:,;")
        if not clean_title:
            clean_title = chunk.strip()

        tasks.append(
            {
                "title": clean_title[:200],
                "priority": priority,
                "tags": ",".join(normalized_tags),
            }
        )
    return tasks