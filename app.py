from __future__ import annotations

from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
import io
import os
from pathlib import Path
import sqlite3
from typing import Any, Literal, Protocol

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator

from ocr_engine import (
    DEFAULT_ALLOWED_LANGUAGES,
    DEFAULT_INFERENCE_TIMEOUT_S,
    MAX_TAG_LENGTH,
    MAX_TAGS_PER_TASK,
    OCRBackendUnavailableError,
    OCREngineProtocol,
    OCRInputError,
    OCRTimeoutError,
    UnifiedOCREngine,
    parse_todo_items,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = BASE_DIR / "todos.db"

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_DIMENSION = int(os.getenv("MAX_IMAGE_DIMENSION", "4096"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(16_000_000)))
UPLOAD_CHUNK_BYTES = 64 * 1024
SQLITE_TIMEOUT_S = 5.0

SourceMode = Literal["manual", "general", "handwriting", "digit"]


# --------------------------------------------------------------------------- #
# SQLite helpers & repository
# --------------------------------------------------------------------------- #
def get_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a configured SQLite connection. Prefer `db_session` for automatic closing."""
    conn = sqlite3.connect(db_path, timeout=SQLITE_TIMEOUT_S)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA busy_timeout={int(SQLITE_TIMEOUT_S * 1000)}")
    return conn


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a transactional SQLite connection and always close it on exit."""
    conn = get_db(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize schema, run idempotent column migrations, and ensure sort index."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_session(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 0,
                tags TEXT NOT NULL DEFAULT '',
                completed INTEGER NOT NULL DEFAULT 0,
                source_mode TEXT NOT NULL DEFAULT 'manual',
                confidence REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(todos)").fetchall()
        }
        if "tags" not in existing_cols:
            conn.execute("ALTER TABLE todos ADD COLUMN tags TEXT NOT NULL DEFAULT ''")
        if "source_mode" not in existing_cols:
            conn.execute(
                "ALTER TABLE todos ADD COLUMN source_mode TEXT NOT NULL DEFAULT 'manual'"
            )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_todos_sort
            ON todos (completed ASC, priority DESC, id DESC)
            """
        )


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite todo row into an API-ready dictionary."""
    tags_raw = row["tags"] or ""
    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "priority": int(row["priority"]),
        "tags": [t for t in tags_raw.split(",") if t],
        "completed": bool(row["completed"]),
        "source_mode": str(row["source_mode"]),
        "confidence": float(row["confidence"]) if row["confidence"] is not None else None,
        "created_at": str(row["created_at"]),
    }


class TodoRepositoryProtocol(Protocol):
    """Persistence contract for to-do items."""

    def init_db(self) -> None: ...
    def list_todos(self, *, limit: int, offset: int) -> list[dict[str, Any]]: ...
    def create_todo(
        self,
        *,
        title: str,
        priority: int,
        tags_csv: str,
        source_mode: str,
        confidence: float | None,
    ) -> dict[str, Any]: ...
    def create_many(
        self,
        items: list[dict[str, Any]],
        *,
        source_mode: str,
        confidence: float | None,
    ) -> list[dict[str, Any]]: ...
    def update_todo(
        self,
        todo_id: int,
        *,
        title: str | None,
        priority: int | None,
        tags_csv: str | None,
        completed: bool | None,
    ) -> dict[str, Any] | None: ...
    def delete_todo(self, todo_id: int) -> bool: ...


class SQLiteTodoRepository:
    """SQLite-backed to-do repository with per-operation transactional sessions."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._db_path = db_path

    def init_db(self) -> None:
        init_db(self._db_path)

    def list_todos(self, *, limit: int, offset: int) -> list[dict[str, Any]]:
        with db_session(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, title, priority, tags, completed, source_mode, confidence, created_at
                FROM todos
                ORDER BY completed ASC, priority DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [row_to_dict(r) for r in rows]

    def create_todo(
        self,
        *,
        title: str,
        priority: int,
        tags_csv: str,
        source_mode: str,
        confidence: float | None,
    ) -> dict[str, Any]:
        with db_session(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO todos (title, priority, tags, source_mode, confidence)
                VALUES (?, ?, ?, ?, ?)
                """,
                (title, priority, tags_csv, source_mode, confidence),
            )
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (cur.lastrowid,)).fetchone()
        return row_to_dict(row)

    def create_many(
        self,
        items: list[dict[str, Any]],
        *,
        source_mode: str,
        confidence: float | None,
    ) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []
        with db_session(self._db_path) as conn:
            for item in items:
                cur = conn.execute(
                    """
                    INSERT INTO todos (title, priority, tags, source_mode, confidence)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (item["title"], item["priority"], item["tags"], source_mode, confidence),
                )
                row = conn.execute(
                    "SELECT * FROM todos WHERE id = ?", (cur.lastrowid,)
                ).fetchone()
                created.append(row_to_dict(row))
        return created

    def update_todo(
        self,
        todo_id: int,
        *,
        title: str | None,
        priority: int | None,
        tags_csv: str | None,
        completed: bool | None,
    ) -> dict[str, Any] | None:
        with db_session(self._db_path) as conn:
            existing = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
            if existing is None:
                return None

            new_title = title if title is not None else existing["title"]
            new_priority = priority if priority is not None else existing["priority"]
            new_completed = int(completed) if completed is not None else existing["completed"]
            new_tags = tags_csv if tags_csv is not None else existing["tags"]
            conn.execute(
                """
                UPDATE todos
                SET title = ?, priority = ?, tags = ?, completed = ?
                WHERE id = ?
                """,
                (new_title, new_priority, new_tags, new_completed, todo_id),
            )
            updated = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
        return row_to_dict(updated)

    def delete_todo(self, todo_id: int) -> bool:
        with db_session(self._db_path) as conn:
            cur = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
            return cur.rowcount > 0


# --------------------------------------------------------------------------- #
# Bounded upload reading & safe image decoding
# --------------------------------------------------------------------------- #
def read_upload_bounded(
    upload: UploadFile,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> bytes:
    """Read an uploaded file in chunks, rejecting empty or oversized payloads."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return b"".join(chunks)


def decode_upload_to_bgr(
    raw_bytes: bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_dimension: int = MAX_IMAGE_DIMENSION,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> np.ndarray:
    """Validate image headers against decompression bombs and decode to uint8 BGR."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
        )

    # Inspect dimensions from file headers before allocating full pixel buffers.
    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            width, height = pil_img.size
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413,
            detail="Image pixel count exceeds safety limits.",
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels

    if width <= 0 or height <= 0:
        raise HTTPException(status_code=400, detail="Invalid image dimensions.")
    if width > max_dimension or height > max_dimension or (width * height) > max_pixels:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image dimensions ({width}x{height}) exceed limits "
                f"(max {max_dimension}px per side, {max_pixels} total pixels)."
            ),
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        bgr = img[..., :3].astype(np.float32)
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        composited = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    return img[..., :3].copy()


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
def _normalize_tags(tags: list[str]) -> list[str]:
    """Strip, lowercase, deduplicate, and bound task tags."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        tag = raw.strip().lower().lstrip("#")
        if not tag:
            continue
        if len(tag) > MAX_TAG_LENGTH:
            raise ValueError(f"Tag '{tag[:16]}...' exceeds max length of {MAX_TAG_LENGTH}.")
        if tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    if len(cleaned) > MAX_TAGS_PER_TASK:
        raise ValueError(f"At most {MAX_TAGS_PER_TASK} tags are allowed per task.")
    return cleaned


class TodoCreate(BaseModel):
    """Payload for creating a new to-do item."""

    title: str = Field(..., min_length=1, max_length=200)
    priority: int = Field(0, ge=0, le=9)
    tags: list[str] = Field(default_factory=list)
    source_mode: SourceMode = "manual"
    confidence: float | None = Field(None, ge=0.0, le=1.0)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must not be empty or whitespace only.")
        return stripped

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: list[str]) -> list[str]:
        return _normalize_tags(value)


class TodoUpdate(BaseModel):
    """Payload for partially updating an existing to-do item."""

    title: str | None = Field(None, min_length=1, max_length=200)
    priority: int | None = Field(None, ge=0, le=9)
    tags: list[str] | None = None
    completed: bool | None = None

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must not be empty or whitespace only.")
        return stripped

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _normalize_tags(value)


class TodoResponse(BaseModel):
    """Serialized to-do item."""

    id: int
    title: str
    priority: int
    tags: list[str]
    completed: bool
    source_mode: str
    confidence: float | None
    created_at: str


class OCRRegion(BaseModel):
    """Single detected OCR region."""

    text: str
    confidence: float
    bbox: list[int]
    line_index: int


class OCRResponse(BaseModel):
    """Unified OCR response payload."""

    mode: str
    detected: bool
    text: str
    lines: list[str]
    regions: list[OCRRegion]
    avg_confidence: float
    infer_ms: float
    annotated_image: str
    probabilities: list[float] | None = None


class TodosFromImageResponse(BaseModel):
    """Response for image-based to-do creation."""

    created_todos: list[TodoResponse]
    ocr: OCRResponse


class DeleteTodoResponse(BaseModel):
    """Response for deleting a to-do item."""

    deleted_id: int


class HealthResponse(BaseModel):
    """Response for service health checks."""

    status: Literal["ok"]
    engines: dict[str, Any]


# --------------------------------------------------------------------------- #
# Application factory & dependency injection
# --------------------------------------------------------------------------- #
def _build_default_engine() -> UnifiedOCREngine:
    raw_allowed = os.getenv("OCR_ALLOWED_LANGUAGES", "")
    allowed_langs = (
        frozenset(s.strip().lower() for s in raw_allowed.split(",") if s.strip())
        if raw_allowed.strip()
        else DEFAULT_ALLOWED_LANGUAGES
    )
    timeout_s = float(os.getenv("OCR_INFERENCE_TIMEOUT_S", str(DEFAULT_INFERENCE_TIMEOUT_S)))
    return UnifiedOCREngine(
        mnist_model_path=Path(os.getenv("MNIST_MODEL_PATH", "high_acc_mnist.keras")),
        mnist_backend=os.getenv("MNIST_BACKEND", "keras"),
        trocr_model_id=os.getenv("TROCR_MODEL_ID", "microsoft/trocr-base-handwritten"),
        allowed_languages=allowed_langs,
        inference_timeout_s=timeout_s,
    )


def _get_repo(request: Request) -> TodoRepositoryProtocol:
    return request.app.state.repo


def _get_ocr_engine(request: Request) -> OCREngineProtocol:
    return request.app.state.ocr_engine


def _run_ocr_checked(
    ocr_engine: OCREngineProtocol,
    bgr: np.ndarray,
    *,
    mode: str,
    languages: list[str],
    threshold: str = "adaptive",
    ink: str = "dark",
) -> dict[str, Any]:
    """Invoke OCR engine and map domain exceptions to consistent HTTP status codes."""
    try:
        return ocr_engine.recognize(
            bgr,
            mode=mode,
            languages=languages,
            threshold=threshold,
            ink=ink,
        )
    except (OCRInputError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OCRTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except (OCRBackendUnavailableError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def create_app(
    *,
    ocr_engine: OCREngineProtocol | None = None,
    repo: TodoRepositoryProtocol | None = None,
    db_path: Path | None = None,
    static_dir: Path | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_image_dimension: int = MAX_IMAGE_DIMENSION,
    max_image_pixels: int = MAX_IMAGE_PIXELS,
) -> FastAPI:
    """Construct the FastAPI application with explicit dependency injection."""
    resolved_static = static_dir or STATIC_DIR
    resolved_static.mkdir(parents=True, exist_ok=True)
    resolved_repo: TodoRepositoryProtocol = repo or SQLiteTodoRepository(db_path or DB_PATH)
    resolved_engine: OCREngineProtocol = ocr_engine or _build_default_engine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        resolved_repo.init_db()
        yield

    application = FastAPI(
        title="Vision OCR To-Do API",
        description="Recognize digits, alphabets, sentences, and handwritten notes in a FastAPI To-Do app.",
        version="2.0.0",
        lifespan=lifespan,
    )
    application.state.repo = resolved_repo
    application.state.ocr_engine = resolved_engine
    application.mount("/static", StaticFiles(directory=resolved_static), name="static")

    @application.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = resolved_static / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @application.get("/health", response_model=HealthResponse)
    def health(
        engine: OCREngineProtocol = Depends(_get_ocr_engine),
    ) -> dict[str, Any]:
        return {"status": "ok", "engines": engine.status()}

    @application.post("/ocr", response_model=OCRResponse)
    def run_ocr(
        file: UploadFile = File(...),
        mode: str = Form("general"),
        languages: str = Form("en"),
        threshold: str = Form("adaptive"),
        ink: str = Form("dark"),
        engine: OCREngineProtocol = Depends(_get_ocr_engine),
    ) -> dict[str, Any]:
        raw = read_upload_bounded(file, max_bytes=max_upload_bytes)
        bgr = decode_upload_to_bgr(
            raw,
            max_bytes=max_upload_bytes,
            max_dimension=max_image_dimension,
            max_pixels=max_image_pixels,
        )
        lang_list = [s.strip() for s in languages.split(",") if s.strip()] or ["en"]
        return _run_ocr_checked(
            engine,
            bgr,
            mode=mode,
            languages=lang_list,
            threshold=threshold,
            ink=ink,
        )

    @application.get("/todos", response_model=list[TodoResponse])
    def list_todos(
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
        repository: TodoRepositoryProtocol = Depends(_get_repo),
    ) -> list[dict[str, Any]]:
        return repository.list_todos(limit=limit, offset=offset)

    @application.post("/todos", status_code=201, response_model=TodoResponse)
    def create_todo(
        payload: TodoCreate,
        repository: TodoRepositoryProtocol = Depends(_get_repo),
    ) -> dict[str, Any]:
        return repository.create_todo(
            title=payload.title,
            priority=payload.priority,
            tags_csv=",".join(payload.tags),
            source_mode=payload.source_mode,
            confidence=payload.confidence,
        )

    @application.post(
        "/todos/from-image",
        status_code=201,
        response_model=TodosFromImageResponse,
    )
    def create_todos_from_image(
        file: UploadFile = File(...),
        mode: str = Form("general"),
        languages: str = Form("en"),
        split_lines: bool = Form(True),
        default_priority: int = Form(0, ge=0, le=9),
        threshold: str = Form("adaptive"),
        ink: str = Form("dark"),
        engine: OCREngineProtocol = Depends(_get_ocr_engine),
        repository: TodoRepositoryProtocol = Depends(_get_repo),
    ) -> dict[str, Any]:
        """Read handwritten or printed notes from an image and create To-Do task(s)."""
        raw = read_upload_bounded(file, max_bytes=max_upload_bytes)
        bgr = decode_upload_to_bgr(
            raw,
            max_bytes=max_upload_bytes,
            max_dimension=max_image_dimension,
            max_pixels=max_image_pixels,
        )
        lang_list = [s.strip() for s in languages.split(",") if s.strip()] or ["en"]
        ocr = _run_ocr_checked(
            engine,
            bgr,
            mode=mode,
            languages=lang_list,
            threshold=threshold,
            ink=ink,
        )

        if not ocr["detected"] or not ocr["text"].strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text or digits detected in the image.",
            )

        parsed = parse_todo_items(
            ocr["text"],
            split_lines=split_lines,
            default_priority=default_priority,
        )
        if not parsed:
            raise HTTPException(
                status_code=422,
                detail="No valid to-do items could be parsed from the recognized text.",
            )

        created = repository.create_many(
            parsed,
            source_mode=mode,
            confidence=ocr["avg_confidence"],
        )
        return {"created_todos": created, "ocr": ocr}

    @application.patch("/todos/{todo_id}", response_model=TodoResponse)
    def update_todo(
        todo_id: int,
        payload: TodoUpdate,
        repository: TodoRepositoryProtocol = Depends(_get_repo),
    ) -> dict[str, Any]:
        updated = repository.update_todo(
            todo_id,
            title=payload.title,
            priority=payload.priority,
            tags_csv=",".join(payload.tags) if payload.tags is not None else None,
            completed=payload.completed,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Todo not found.")
        return updated

    @application.delete("/todos/{todo_id}", response_model=DeleteTodoResponse)
    def delete_todo(
        todo_id: int,
        repository: TodoRepositoryProtocol = Depends(_get_repo),
    ) -> dict[str, int]:
        if not repository.delete_todo(todo_id):
            raise HTTPException(status_code=404, detail="Todo not found.")
        return {"deleted_id": todo_id}

    return application


app = create_app()