from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app import create_app, decode_upload_to_bgr
from ocr_engine import (
    OCRBackendUnavailableError,
    OCRInputError,
    OCRTimeoutError,
    UnifiedOCREngine,
    parse_todo_items,
)


def _png_bytes(width: int = 120, height: int = 80, color: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeOCREngine:
    """Deterministic test double implementing OCREngineProtocol."""

    def __init__(self, response: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self._response = response or {
            "mode": "general",
            "detected": True,
            "text": "- P3 Buy groceries #home\n- Call dentist #health",
            "lines": ["- P3 Buy groceries #home", "- Call dentist #health"],
            "regions": [
                {"text": "- P3 Buy groceries #home", "confidence": 0.95, "bbox": [1, 2, 50, 15], "line_index": 0},
                {"text": "- Call dentist #health", "confidence": 0.91, "bbox": [1, 25, 50, 15], "line_index": 1},
            ],
            "avg_confidence": 0.93,
            "infer_ms": 4.2,
            "annotated_image": "data:image/png;base64,AA==",
        }
        self._error = error

    def status(self) -> dict[str, Any]:
        return {
            "easyocr_installed": False,
            "trocr_installed": False,
            "mnist_model_exists": False,
            "loaded_easyocr_langs": [],
            "trocr_loaded": False,
            "mnist_loaded": False,
        }

    def recognize(
        self,
        bgr: np.ndarray,
        mode: str = "general",
        languages: list[str] | None = None,
        threshold: str = "adaptive",
        ink: str = "dark",
    ) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        return {**self._response, "mode": mode}


@pytest.fixture
def make_client(tmp_path: Path):
    def _factory(
        *,
        engine: Any = None,
        max_upload_bytes: int = 1024 * 1024,
        max_image_dimension: int = 1024,
        max_image_pixels: int = 1024 * 1024,
    ) -> TestClient:
        static_dir = tmp_path / "static"
        static_dir.mkdir(exist_ok=True)
        (static_dir / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
        app = create_app(
            ocr_engine=engine or FakeOCREngine(),
            db_path=tmp_path / "test_todos.db",
            static_dir=static_dir,
            max_upload_bytes=max_upload_bytes,
            max_image_dimension=max_image_dimension,
            max_image_pixels=max_image_pixels,
        )
        return TestClient(app)

    return _factory


def test_health_does_not_import_heavy_ocr_packages(tmp_path: Path) -> None:
    sentinel_modules = ("easyocr", "transformers")
    before = {m: (m in sys.modules) for m in sentinel_modules}
    engine = UnifiedOCREngine(mnist_model_path=tmp_path / "missing.keras")
    status = engine.status()
    after = {m: (m in sys.modules) for m in sentinel_modules}

    assert before == after
    assert status["mnist_model_exists"] is False
    assert status["loaded_easyocr_langs"] == []


def test_todo_crud_pagination_and_validation(make_client) -> None:
    with make_client() as client:
        # Reject whitespace-only title and out-of-range priority.
        assert client.post("/todos", json={"title": "   ", "priority": 1}).status_code == 422
        assert client.post("/todos", json={"title": "Task", "priority": 10}).status_code == 422
        assert client.post("/todos", json={"title": "Task", "source_mode": "invalid"}).status_code == 422

        r1 = client.post(
            "/todos",
            json={"title": "  Ship release  ", "priority": 2, "tags": ["#Ops", "ops", " P1 "]},
        )
        assert r1.status_code == 201
        t1 = r1.json()
        assert t1["title"] == "Ship release"
        assert t1["tags"] == ["ops", "p1"]

        r2 = client.post("/todos", json={"title": "High prio", "priority": 9})
        assert r2.status_code == 201
        t2 = r2.json()

        # Verify priority ordering and pagination.
        listed = client.get("/todos?limit=1&offset=0").json()
        assert len(listed) == 1
        assert listed[0]["id"] == t2["id"]

        # Patch completion and verify 404 on unknown ID.
        patched = client.patch(f"/todos/{t2['id']}", json={"completed": True})
        assert patched.status_code == 200
        assert patched.json()["completed"] is True
        assert client.patch("/todos/99999", json={"completed": True}).status_code == 404

        # Completed items sort after incomplete items.
        ordered = client.get("/todos").json()
        assert [t["id"] for t in ordered] == [t1["id"], t2["id"]]

        assert client.delete(f"/todos/{t1['id']}").status_code == 200
        assert client.delete(f"/todos/{t1['id']}").status_code == 404


def test_upload_size_and_decompression_bomb_limits(make_client) -> None:
    with make_client(max_upload_bytes=200, max_image_dimension=256, max_image_pixels=65_536) as client:
        # Empty file -> 400
        res_empty = client.post("/ocr", files={"file": ("empty.png", b"", "image/png")})
        assert res_empty.status_code == 400

        # Invalid image bytes -> 400
        res_bad = client.post("/ocr", files={"file": ("bad.png", b"not-an-image", "image/png")})
        assert res_bad.status_code == 400

        # Payload larger than byte cap -> 413
        res_big = client.post("/ocr", files={"file": ("big.png", b"x" * 201, "image/png")})
        assert res_big.status_code == 413

    # Tiny compressed PNG with huge pixel dimensions -> 413 before full decode.
    bomb_png = _png_bytes(width=1500, height=1500)
    assert len(bomb_png) < 50_000
    with make_client(max_upload_bytes=100_000, max_image_dimension=1024, max_image_pixels=1_048_576) as client:
        res_bomb = client.post("/ocr", files={"file": ("bomb.png", bomb_png, "image/png")})
        assert res_bomb.status_code == 413


def test_decode_upload_rgba_alpha_compositing() -> None:
    rgba = Image.new("RGBA", (16, 16), (0, 0, 0, 0))  # fully transparent -> composites to white
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    bgr = decode_upload_to_bgr(buf.getvalue())
    assert bgr.shape == (16, 16, 3)
    assert np.all(bgr == 255)


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (OCRInputError("bad mode"), 400),
        (OCRBackendUnavailableError("missing torch"), 503),
        (OCRTimeoutError("timed out"), 504),
    ],
)
def test_ocr_and_from_image_error_status_mapping(
    make_client,
    error: Exception,
    expected_status: int,
) -> None:
    png = _png_bytes()
    with make_client(engine=FakeOCREngine(error=error)) as client:
        r_ocr = client.post("/ocr", files={"file": ("a.png", png, "image/png")})
        assert r_ocr.status_code == expected_status

        r_todo = client.post("/todos/from-image", files={"file": ("a.png", png, "image/png")})
        assert r_todo.status_code == expected_status


def test_create_todos_from_image_happy_and_empty_detection(make_client) -> None:
    png = _png_bytes()
    with make_client() as client:
        res = client.post(
            "/todos/from-image",
            files={"file": ("note.png", png, "image/png")},
            data={"mode": "general", "default_priority": "1"},
        )
        assert res.status_code == 201
        body = res.json()
        assert len(body["created_todos"]) == 2
        assert body["created_todos"][0]["title"] == "Buy groceries"
        assert body["created_todos"][0]["priority"] == 3
        assert body["created_todos"][0]["tags"] == ["home"]
        assert body["created_todos"][1]["priority"] == 1

    empty_ocr = FakeOCREngine(
        response={
            "mode": "general",
            "detected": False,
            "text": "",
            "lines": [],
            "regions": [],
            "avg_confidence": 0.0,
            "infer_ms": 1.0,
            "annotated_image": "",
        }
    )
    with make_client(engine=empty_ocr) as client:
        res = client.post("/todos/from-image", files={"file": ("blank.png", png, "image/png")})
        assert res.status_code == 422


def test_easyocr_language_allowlist_and_lru_eviction() -> None:
    created_keys: list[tuple[str, ...]] = []

    class FakeReader:
        def __init__(self, key: tuple[str, ...]) -> None:
            self.key = key

        def readtext(self, rgb: np.ndarray, detail: int = 1, paragraph: bool = False):
            return [([[0, 0], [20, 0], [20, 10], [0, 10]], "hello", 0.99)]

    def factory(key: tuple[str, ...]) -> FakeReader:
        created_keys.append(key)
        return FakeReader(key)

    engine = UnifiedOCREngine(
        allowed_languages=frozenset({"en", "de", "fr"}),
        max_languages_per_request=2,
        max_easyocr_cache_size=2,
        easyocr_factory=factory,
    )
    img = np.full((64, 64, 3), 255, dtype=np.uint8)

    with pytest.raises(OCRInputError):
        engine.recognize(img, mode="general", languages=["xx"])

    with pytest.raises(OCRInputError):
        engine.recognize(img, mode="general", languages=["en", "de", "fr"])

    engine.recognize(img, mode="general", languages=["en"])
    engine.recognize(img, mode="general", languages=["de"])
    engine.recognize(img, mode="general", languages=["en"])  # refreshes 'en'
    engine.recognize(img, mode="general", languages=["fr"])  # evicts 'de'

    assert engine.status()["loaded_easyocr_langs"] == [["en"], ["fr"]]
    assert created_keys == [("en",), ("de",), ("fr",)]


def test_handwriting_line_cap_and_timeout_budget() -> None:
    # Draw 6 distinct dark horizontal bands on a white canvas.
    img = np.full((360, 240, 3), 255, dtype=np.uint8)
    for idx in range(6):
        y = 20 + idx * 55
        cv2.rectangle(img, (20, y), (200, y + 16), (0, 0, 0), thickness=-1)

    class SlowProcessor:
        def __call__(self, images: Any, return_tensors: str = "pt") -> Any:
            return SimpleNamespace(pixel_values=np.zeros((1, 3, 16, 16), dtype=np.float32))

        def batch_decode(self, sequences: Any, skip_special_tokens: bool = True) -> list[str]:
            return ["sample line"]

    class SlowModel:
        def __init__(self, delay_s: float) -> None:
            self.calls = 0
            self._delay_s = delay_s

        def generate(self, pixel_values: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self._delay_s > 0:
                time.sleep(self._delay_s)
            return SimpleNamespace(sequences=[[1, 2]], scores=[np.array([[0.1, 4.0]])])

    # 1) Line cap enforced.
    fast_model = SlowModel(delay_s=0.0)
    capped_engine = UnifiedOCREngine(
        max_handwriting_lines=3,
        inference_timeout_s=5.0,
        trocr_factory=lambda _mid: (SlowProcessor(), fast_model, "cpu"),
    )
    res = capped_engine.recognize_handwriting(img)
    assert res["detected"] is True
    assert len(res["lines"]) == 3
    assert fast_model.calls == 3

    # 2) Timeout budget enforced mid-batch.
    slow_model = SlowModel(delay_s=0.08)
    timeout_engine = UnifiedOCREngine(
        max_handwriting_lines=6,
        inference_timeout_s=0.10,
        trocr_factory=lambda _mid: (SlowProcessor(), slow_model, "cpu"),
    )
    with pytest.raises(OCRTimeoutError):
        timeout_engine.recognize_handwriting(img)


def test_parse_todo_items_edge_cases() -> None:
    text = "- [5] Fix issue [9] #Backend #backend\n2) priority: 2 Write tests #QA\n   \n#onlytag"
    items = parse_todo_items(text, split_lines=True, default_priority=1)
    assert len(items) == 3
    # Only the first priority marker is stripped; subsequent bracketed numbers stay intact.
    assert items[0] == {"title": "Fix issue [9]", "priority": 5, "tags": "backend"}
    assert items[1] == {"title": "Write tests", "priority": 2, "tags": "qa"}
    assert items[2] == {"title": "#onlytag", "priority": 1, "tags": "onlytag"}

    joined = parse_todo_items("- First line\n- Second line", split_lines=False, default_priority=4)
    assert joined == [{"title": "First line Second line", "priority": 4, "tags": ""}]


def test_sqlite_concurrent_writes_without_lock_errors(make_client) -> None:
    with make_client() as client:
        def _create(idx: int) -> int:
            res = client.post("/todos", json={"title": f"Concurrent task {idx}", "priority": idx % 10})
            return res.status_code

        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(_create, range(32)))

        assert all(code == 201 for code in statuses)
        listed = client.get("/todos?limit=100").json()
        assert len(listed) == 32


def test_digit_preprocessor_and_config_validation() -> None:
    mnist_vision = pytest.importorskip("mnist_vision")

    with pytest.raises(ValueError):
        mnist_vision.PreprocessConfig(blur_kernel=-1)
    with pytest.raises(ValueError):
        mnist_vision.PreprocessConfig(morph_kernel=4)
    with pytest.raises(ValueError):
        mnist_vision.PreprocessConfig(min_area_ratio=0.7, max_area_ratio=0.5)

    # Blank white image -> no digit detected.
    prep = mnist_vision.DigitPreprocessor(mnist_vision.PreprocessConfig(threshold="otsu", ink="dark"))
    blank = np.full((120, 120, 3), 255, dtype=np.uint8)
    assert prep(blank).model_input is None

    # Synthetic dark '1' stroke on white background -> 28x28 normalized tensor.
    drawn = np.full((120, 120, 3), 255, dtype=np.uint8)
    cv2.line(drawn, (60, 20), (60, 100), (0, 0, 0), thickness=10)
    res = prep(drawn)
    assert res.model_input is not None
    assert res.model_input.shape == (28, 28)
    assert res.model_input.dtype == np.float32
    assert 0.0 <= float(res.model_input.min()) <= float(res.model_input.max()) <= 1.0

    # Tiny crop does not crash border clearing.
    tiny = np.full((6, 6, 3), 255, dtype=np.uint8)
    assert prep(tiny).model_input is None

    # Empty classification report does not divide by zero.
    report = mnist_vision.format_classification_report(np.zeros((10, 10), dtype=np.int64))
    assert "nan" not in report.lower()