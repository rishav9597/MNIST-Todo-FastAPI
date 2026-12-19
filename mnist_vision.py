from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
IMG_SIZE = 28
DIGIT_BOX = 20
NUM_CLASSES = 10
COM_TARGET = (IMG_SIZE - 1) / 2.0
DEFAULT_MODEL_PATH = Path("high_acc_mnist.keras")
DEFAULT_REPORT_DIR = Path("reports")

WINDOW_NAME = "MNIST Live Digit Recognition"
DEBUG_WINDOW_NAME = "Debug: ROI mask"
PANEL_WIDTH = 260
MIN_PANEL_HEIGHT = 500

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 200, 0)
RED = (0, 0, 255)
ORANGE = (0, 165, 255)
BLUE = (255, 128, 0)
GRAY = (150, 150, 150)
WHITE = (255, 255, 255)
PANEL_BG = (32, 32, 32)

logger = logging.getLogger("mnist_vision")

Predictor = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------- #
# Logging and reproducibility
# --------------------------------------------------------------------------- #
def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Configure root logging to stdout and, optionally, to a file."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and TensorFlow for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    logger.info("seed=%d deterministic_ops=%s", seed, deterministic)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class DataSplits:
    """Train / validation / test arrays. Images are uint8 with shape (N, 28, 28, 1)."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def stratified_split(
    x: np.ndarray,
    y: np.ndarray,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split (x, y) into train and validation parts while preserving class balance."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if len(y) == 0:
        raise ValueError("Cannot split an empty dataset.")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    val_idx: list[np.ndarray] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_cls = len(idx)
        if n_cls == 1:
            continue
        n_val = max(1, min(n_cls - 1, int(round(n_cls * val_fraction))))
        val_idx.append(idx[:n_val])

    if not val_idx:
        raise ValueError("Dataset does not have enough samples per class for a stratified split.")

    val_indices = np.concatenate(val_idx)
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[val_indices] = False
    train_indices = np.flatnonzero(train_mask)
    return x[train_indices], y[train_indices], x[val_indices], y[val_indices]


def load_mnist_splits(val_fraction: float, seed: int) -> DataSplits:
    """Load MNIST and carve a stratified validation split out of the training data."""
    (x_full, y_full), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_full = x_full[..., np.newaxis].astype(np.uint8)
    x_test = x_test[..., np.newaxis].astype(np.uint8)
    y_full, y_test = y_full.astype(np.int64), y_test.astype(np.int64)
    x_train, y_train, x_val, y_val = stratified_split(x_full, y_full, val_fraction, seed)
    logger.info("data train=%d val=%d test=%d", len(x_train), len(x_val), len(x_test))
    return DataSplits(x_train, y_train, x_val, y_val, x_test, y_test)


def build_augmenter(seed: int) -> keras.Sequential:
    """Build the training-only augmentation stack with black constant padding."""
    common: dict[str, Any] = {"fill_mode": "constant", "fill_value": 0.0, "seed": seed}
    return keras.Sequential(
        [
            keras.layers.RandomRotation(factor=0.05, **common),
            keras.layers.RandomZoom(height_factor=0.1, width_factor=0.1, **common),
            keras.layers.RandomTranslation(height_factor=0.1, width_factor=0.1, **common),
        ],
        name="augmentation",
    )


def make_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    *,
    training: bool,
    seed: int,
    augmenter: keras.Sequential | None = None,
) -> tf.data.Dataset:
    """Create a prefetched tf.data pipeline keeping shuffle buffers in uint8."""
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(buffer_size=len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=training)

    def prepare(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.cast(images, tf.float32) / 255.0
        if training and augmenter is not None:
            images = tf.clip_by_value(augmenter(images, training=True), 0.0, 1.0)
        return images, tf.one_hot(labels, NUM_CLASSES)

    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model() -> keras.Model:
    """Build a VGG-style CNN with two double-conv blocks and a dense head."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    x = inputs
    for block, filters in enumerate((32, 64), start=1):
        for conv in (1, 2):
            x = keras.layers.Conv2D(
                filters,
                (3, 3),
                activation="relu",
                padding="same",
                name=f"block{block}_conv{conv}",
            )(x)
            x = keras.layers.BatchNormalization(name=f"block{block}_bn{conv}")(x)
        x = keras.layers.MaxPooling2D((2, 2), name=f"block{block}_pool")(x)
        x = keras.layers.Dropout(0.25, name=f"block{block}_drop")(x)

    x = keras.layers.Flatten(name="flatten")(x)
    x = keras.layers.Dense(256, activation="relu", name="fc")(x)
    x = keras.layers.BatchNormalization(name="fc_bn")(x)
    x = keras.layers.Dropout(0.5, name="fc_drop")(x)
    outputs = keras.layers.Dense(NUM_CLASSES, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="mnist_vgg_style")


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters and artifact paths for training."""

    model_path: Path = DEFAULT_MODEL_PATH
    report_dir: Path = DEFAULT_REPORT_DIR
    epochs: int = 50
    batch_size: int = 128
    val_fraction: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 5e-3
    label_smoothing: float = 0.1
    patience: int = 7
    augment: bool = True
    seed: int = 42
    deterministic: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> TrainConfig:
        """Build a TrainConfig from parsed CLI arguments."""
        return cls(
            model_path=args.model_path,
            report_dir=args.report_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            val_fraction=args.val_split,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            patience=args.patience,
            augment=not args.no_augment,
            seed=args.seed,
            deterministic=args.deterministic,
        )


def compile_model(
    model: keras.Model,
    cfg: TrainConfig,
    steps_per_epoch: int,
) -> keras.optimizers.schedules.LearningRateSchedule:
    """Compile with AdamW, cosine decay, and label smoothing."""
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=cfg.learning_rate,
        decay_steps=max(1, steps_per_epoch * cfg.epochs),
        alpha=0.01,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=schedule, weight_decay=cfg.weight_decay),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return schedule


class EpochLogger(keras.callbacks.Callback):
    """Log one structured line per epoch."""

    def __init__(
        self,
        schedule: keras.optimizers.schedules.LearningRateSchedule,
        steps_per_epoch: int,
    ) -> None:
        super().__init__()
        self._schedule = schedule
        self._steps = steps_per_epoch
        self._epoch_start = 0.0

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs or {}
        lr = float(self._schedule((epoch + 1) * self._steps))
        logger.info(
            "epoch=%03d loss=%.4f acc=%.4f val_loss=%.4f val_acc=%.4f lr=%.2e time=%.1fs",
            epoch + 1,
            logs.get("loss", float("nan")),
            logs.get("accuracy", float("nan")),
            logs.get("val_loss", float("nan")),
            logs.get("val_accuracy", float("nan")),
            lr,
            time.perf_counter() - self._epoch_start,
        )


# --------------------------------------------------------------------------- #
# Evaluation and reporting
# --------------------------------------------------------------------------- #
@dataclass
class EvalResult:
    """Outcome of evaluating a model on a labelled set."""

    accuracy: float
    nll: float
    confusion: np.ndarray


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n: int = NUM_CLASSES,
) -> np.ndarray:
    """Return an n x n confusion matrix (rows = true, columns = predicted)."""
    flat = y_true.astype(np.int64) * n + y_pred.astype(np.int64)
    return np.bincount(flat, minlength=n * n).reshape(n, n)


def format_confusion_matrix(cm: np.ndarray) -> str:
    """Render a confusion matrix as aligned text."""
    n = cm.shape[0]
    lines = ["true\\pred " + " ".join(f"{j:>5d}" for j in range(n))]
    lines += [f"{i:>9d} " + " ".join(f"{v:>5d}" for v in cm[i]) for i in range(n)]
    return "\n".join(lines)


def format_classification_report(cm: np.ndarray) -> str:
    """Render per-class precision, recall, and F1 from a confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    header = f"{'class':>12} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>9}"
    lines = [header]
    for i in range(cm.shape[0]):
        lines.append(
            f"{i:>12d} {precision[i]:>10.4f} {recall[i]:>10.4f} "
            f"{f1[i]:>10.4f} {int(support[i]):>9d}"
        )

    total = float(support.sum())
    acc = float(tp.sum() / total) if total > 0 else 0.0
    weights = (support / total) if total > 0 else np.zeros_like(support)
    lines.append("")
    lines.append(f"{'accuracy':>12} {'':>10} {'':>10} {acc:>10.4f} {int(total):>9d}")
    lines.append(
        f"{'macro avg':>12} {precision.mean():>10.4f} {recall.mean():>10.4f} "
        f"{f1.mean():>10.4f} {int(total):>9d}"
    )
    lines.append(
        f"{'weighted avg':>12} {(precision * weights).sum():>10.4f} "
        f"{(recall * weights).sum():>10.4f} {(f1 * weights).sum():>10.4f} {int(total):>9d}"
    )
    return "\n".join(lines)


def save_confusion_matrix_png(cm: np.ndarray, path: Path) -> bool:
    """Save a confusion-matrix heat-map if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.info("matplotlib not installed; skipping confusion-matrix image")
        return False

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(cm.shape[0]))
    ax.set_yticks(range(cm.shape[0]))
    ax.set_title("MNIST test confusion matrix")
    threshold = float(cm.max()) / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def evaluate_model(
    model: keras.Model,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    report_dir: Path,
) -> EvalResult:
    """Evaluate model on (x, y), log a full report, and write artifacts."""
    if len(y) == 0:
        raise ValueError("Cannot evaluate on an empty dataset.")
    ds = make_dataset(x, y, batch_size, training=False, seed=0)
    probs = model.predict(ds, verbose=0)
    preds = probs.argmax(axis=1)
    accuracy = float((preds == y).mean())
    nll = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    cm = confusion_matrix(y, preds)

    cm_text = format_confusion_matrix(cm)
    report_text = format_classification_report(cm)
    logger.info("test_accuracy=%.4f test_nll=%.4f n=%d", accuracy, nll, len(y))
    logger.info("Confusion matrix:\n%s", cm_text)
    logger.info("Classification report:\n%s", report_text)

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "test_report.txt").write_text(
        f"test_accuracy={accuracy:.4f}\ntest_nll={nll:.4f}\n\n{cm_text}\n\n{report_text}\n",
        encoding="utf-8",
    )
    np.savetxt(report_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    if save_confusion_matrix_png(cm, report_dir / "confusion_matrix.png"):
        logger.info("saved confusion matrix image to %s", report_dir / "confusion_matrix.png")
    logger.info("saved reports to %s", report_dir.resolve())
    return EvalResult(accuracy, nll, cm)


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #
def train_high_accuracy_model(cfg: TrainConfig) -> EvalResult:
    """Run the full training pipeline and evaluate the best checkpoint on the test set."""
    logger.info("Initiating high-accuracy training pipeline | %s", cfg)
    set_global_seed(cfg.seed, cfg.deterministic)
    cfg.model_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)

    data = load_mnist_splits(cfg.val_fraction, cfg.seed)
    steps_per_epoch = len(data.x_train) // cfg.batch_size
    if steps_per_epoch < 1:
        raise ValueError(
            f"batch_size ({cfg.batch_size}) exceeds training split size ({len(data.x_train)})."
        )

    augmenter = build_augmenter(cfg.seed) if cfg.augment else None
    train_ds = make_dataset(
        data.x_train,
        data.y_train,
        cfg.batch_size,
        training=True,
        seed=cfg.seed,
        augmenter=augmenter,
    )
    val_ds = make_dataset(data.x_val, data.y_val, cfg.batch_size, training=False, seed=cfg.seed)

    model = build_model()
    schedule = compile_model(model, cfg, steps_per_epoch)
    logger.info(
        "model parameters=%s steps_per_epoch=%d", f"{model.count_params():,}", steps_per_epoch
    )

    training_callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(cfg.model_path), monitor="val_accuracy", mode="max", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=cfg.patience, restore_best_weights=True
        ),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(str(cfg.report_dir / "training_log.csv")),
        EpochLogger(schedule, steps_per_epoch),
    ]

    logger.info("Training started (augmentation=%s)...", cfg.augment)
    started = time.perf_counter()
    history = model.fit(
        train_ds,
        epochs=cfg.epochs,
        validation_data=val_ds,
        callbacks=training_callbacks,
        shuffle=False,
        verbose=0,
    )
    val_accs = history.history.get("val_accuracy", [])
    best_val = max(val_accs) if val_accs else float("nan")
    logger.info(
        "Training complete in %.1fs | epochs_run=%d best_val_accuracy=%.4f | saved to %s",
        time.perf_counter() - started,
        len(history.history.get("loss", [])),
        best_val,
        cfg.model_path,
    )

    best_model = keras.models.load_model(cfg.model_path, compile=False)
    return evaluate_model(best_model, data.x_test, data.y_test, cfg.batch_size, cfg.report_dir)


def run_evaluate(model_path: Path, batch_size: int, report_dir: Path) -> int:
    """Evaluate a saved model on the MNIST test set."""
    if not model_path.exists():
        logger.error("Model file %s not found. Train a model first.", model_path)
        return 1
    model = keras.models.load_model(model_path, compile=False)
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    evaluate_model(
        model,
        x_test[..., np.newaxis].astype(np.uint8),
        y_test.astype(np.int64),
        batch_size,
        report_dir,
    )
    return 0


# --------------------------------------------------------------------------- #
# Webcam preprocessing: make a camera crop look like an MNIST digit
# --------------------------------------------------------------------------- #
@dataclass
class PreprocessConfig:
    """Settings for DigitPreprocessor."""

    threshold: str = "adaptive"
    ink: str = "dark"
    blur_kernel: int = 5
    adaptive_block_size: int | None = None
    adaptive_c: int = 10
    flatten_fraction: float = 0.2
    otsu_max_threshold: int = 225
    morph_kernel: int = 3
    border_margin: int = 4
    min_area_ratio: float = 0.003
    max_area_ratio: float = 0.60
    keep_area_ratio: float = 0.15

    def __post_init__(self) -> None:
        if self.threshold not in ("adaptive", "otsu"):
            raise ValueError("threshold must be 'adaptive' or 'otsu'")
        if self.ink not in ("dark", "light"):
            raise ValueError("ink must be 'dark' or 'light'")
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd integer")
        if self.morph_kernel < 1 or self.morph_kernel % 2 == 0:
            raise ValueError("morph_kernel must be a positive odd integer")
        if self.border_margin < 0:
            raise ValueError("border_margin must be >= 0")
        if self.adaptive_block_size is not None and (
            self.adaptive_block_size % 2 == 0 or self.adaptive_block_size < 3
        ):
            raise ValueError("adaptive_block_size must be odd and >= 3 (or None for auto)")
        if not 0.0 < self.min_area_ratio < self.max_area_ratio <= 1.0:
            raise ValueError("Area ratios must satisfy 0 < min_area_ratio < max_area_ratio <= 1")
        if not 0.0 < self.keep_area_ratio <= 1.0:
            raise ValueError("keep_area_ratio must be in (0, 1]")


@dataclass
class PreprocessResult:
    """Output of DigitPreprocessor.__call__."""

    mask: np.ndarray
    bbox: tuple[int, int, int, int] | None = None
    model_input: np.ndarray | None = None


class DigitPreprocessor:
    """Convert a BGR ROI into an MNIST-style 28x28 normalized float32 canvas."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()

    def _flatten_background(self, gray: np.ndarray) -> np.ndarray:
        """Divide out slow illumination changes using morphological closing."""
        h, w = gray.shape
        down = 4
        small = cv2.resize(
            gray, (max(1, w // down), max(1, h // down)), interpolation=cv2.INTER_AREA
        )
        k = max(3, int(self.config.flatten_fraction * min(h, w) / down)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
        background = cv2.GaussianBlur(background, (0, 0), 3)
        return cv2.divide(gray, np.maximum(background, 1), scale=255)

    def _binarize(self, gray: np.ndarray) -> np.ndarray:
        """Return a binary mask where ink is 255 and background is 0."""
        cfg = self.config
        work = gray if cfg.ink == "dark" else cv2.bitwise_not(gray)
        blurred = cv2.GaussianBlur(work, (cfg.blur_kernel, cfg.blur_kernel), 0)

        if cfg.threshold == "otsu":
            flattened = self._flatten_background(blurred)
            level, binary = cv2.threshold(
                flattened, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
            )
            if level > cfg.otsu_max_threshold:
                binary[:] = 0
            return binary

        block = cfg.adaptive_block_size
        if block is None:
            block = max(31, min(gray.shape[:2]) // 4) | 1
        return cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            cfg.adaptive_c,
        )

    def _clean(self, binary: np.ndarray) -> np.ndarray:
        """Remove specks, bridge hairline gaps, and safely clear the ROI border."""
        cfg = self.config
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_kernel, cfg.morph_kernel))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
        h, w = cleaned.shape
        margin = min(cfg.border_margin, max(0, (min(h, w) - 2) // 4))
        if margin > 0:
            cleaned[:margin, :] = 0
            cleaned[-margin:, :] = 0
            cleaned[:, :margin] = 0
            cleaned[:, -margin:] = 0
        return cleaned

    def _select_digit(
        self, cleaned: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """Select the primary digit contour(s) and return the digit mask and bounding box."""
        cfg = self.config
        contours = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        roi_area = float(cleaned.shape[0] * cleaned.shape[1])
        candidates = [
            (cv2.contourArea(c), c)
            for c in contours
            if cfg.min_area_ratio * roi_area <= cv2.contourArea(c) <= cfg.max_area_ratio * roi_area
        ]
        if not candidates:
            return None
        largest = max(area for area, _ in candidates)
        kept = [c for area, c in candidates if area >= cfg.keep_area_ratio * largest]

        filled = np.zeros_like(cleaned)
        cv2.drawContours(filled, kept, -1, 255, thickness=cv2.FILLED)
        digit_mask = cv2.bitwise_and(cleaned, filled)
        bbox = cv2.boundingRect(np.vstack(kept))
        return digit_mask, (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))

    @staticmethod
    def _to_mnist_canvas(digit_crop: np.ndarray) -> np.ndarray:
        """Scale to fit 20x20 (aspect preserved), pad to 28x28, center by center of mass."""
        h, w = digit_crop.shape
        scale = DIGIT_BOX / float(max(h, w))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=interpolation)

        canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        off_x, off_y = (IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2
        canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized

        moments = cv2.moments(canvas)
        if moments["m00"] > 0:
            com_x = moments["m10"] / moments["m00"]
            com_y = moments["m01"] / moments["m00"]
            shift = np.float32(
                [[1, 0, round(COM_TARGET - com_x)], [0, 1, round(COM_TARGET - com_y)]]
            )
            canvas = cv2.warpAffine(
                canvas, shift, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderValue=0
            )
        return canvas

    def __call__(self, roi_bgr: np.ndarray) -> PreprocessResult:
        """Preprocess one BGR ROI into a 28x28 float32 tensor in [0, 1]."""
        if not isinstance(roi_bgr, np.ndarray) or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3:
            raise ValueError("roi_bgr must be a numpy.ndarray with shape (H, W, 3).")
        if roi_bgr.shape[0] == 0 or roi_bgr.shape[1] == 0:
            raise ValueError("roi_bgr must be non-empty.")

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        cleaned = self._clean(self._binarize(gray))
        selection = self._select_digit(cleaned)
        if selection is None:
            return PreprocessResult(mask=cleaned)

        digit_mask, (x, y, w, h) = selection
        canvas = self._to_mnist_canvas(digit_mask[y : y + h, x : x + w])
        return PreprocessResult(
            mask=digit_mask,
            bbox=(x, y, w, h),
            model_input=canvas.astype(np.float32) / 255.0,
        )


# --------------------------------------------------------------------------- #
# Fast inference backends and temporal smoothing
# --------------------------------------------------------------------------- #
class KerasPredictor:
    """Single-image predictor using a traced tf.function around model(x, training=False)."""

    def __init__(self, model: keras.Model) -> None:
        spec = tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 1], tf.float32)
        self._fn = tf.function(lambda x: model(x, training=False), input_signature=[spec])
        self(np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.shape != (1, IMG_SIZE, IMG_SIZE, 1):
            raise ValueError(f"Expected input shape (1, {IMG_SIZE}, {IMG_SIZE}, 1), got {x.shape}")
        return self._fn(tf.convert_to_tensor(x, dtype=tf.float32))[0].numpy()


def _tflite_interpreter_class() -> type:
    """Prefer standalone LiteRT runtime over deprecated tf.lite.Interpreter."""
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter
    except ImportError:
        return tf.lite.Interpreter


class TFLitePredictor:
    """Thread-safe single-image predictor backed by a TFLite/LiteRT interpreter."""

    def __init__(self, tflite_path: Path, num_threads: int = 2) -> None:
        interpreter_cls = _tflite_interpreter_class()
        self._lock = threading.Lock()
        self._interpreter = interpreter_cls(model_path=str(tflite_path), num_threads=num_threads)
        self._interpreter.allocate_tensors()
        self._input_index = self._interpreter.get_input_details()[0]["index"]
        self._output_index = self._interpreter.get_output_details()[0]["index"]
        self(np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.shape != (1, IMG_SIZE, IMG_SIZE, 1):
            raise ValueError(f"Expected input shape (1, {IMG_SIZE}, {IMG_SIZE}, 1), got {x.shape}")
        arr = np.ascontiguousarray(x, dtype=np.float32)
        with self._lock:
            self._interpreter.set_tensor(self._input_index, arr)
            self._interpreter.invoke()
            return self._interpreter.get_tensor(self._output_index)[0].copy()


def ensure_tflite_model(model_path: Path) -> Path:
    """Return a .tflite file next to model_path, atomically converting if missing or stale."""
    tflite_path = model_path.with_suffix(".tflite")
    if tflite_path.exists() and tflite_path.stat().st_mtime >= model_path.stat().st_mtime:
        return tflite_path

    logger.info("Converting %s to TensorFlow Lite (one-off)...", model_path)
    model = keras.models.load_model(model_path, compile=False)
    tf_logger = logging.getLogger("tensorflow")
    previous_level = tf_logger.level
    tf_logger.setLevel(logging.ERROR)
    try:
        tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    finally:
        tf_logger.setLevel(previous_level)

    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tflite_", suffix=".tmp", dir=str(tflite_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(tflite_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, tflite_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    logger.info("saved %s", tflite_path)
    return tflite_path


def build_predictor(model_path: Path, backend: str) -> Predictor:
    """Create a predictor for 'keras' or 'tflite' (falling back to Keras on TFLite error)."""
    if backend == "tflite":
        try:
            return TFLitePredictor(ensure_tflite_model(model_path))
        except Exception as exc:
            logger.warning("TFLite backend unavailable (%s); falling back to Keras.", exc)
    return KerasPredictor(keras.models.load_model(model_path, compile=False))


class ProbabilitySmoother:
    """Rolling mean of the last N softmax vectors to suppress flicker."""

    def __init__(self, window: int) -> None:
        self._buffer: deque[np.ndarray] = deque(maxlen=max(1, window))

    def update(self, probs: np.ndarray) -> np.ndarray:
        """Append a probability vector and return the current rolling mean."""
        self._buffer.append(probs)
        return np.mean(self._buffer, axis=0)

    def reset(self) -> None:
        """Clear history."""
        self._buffer.clear()


@dataclass
class RecognitionState:
    """Per-frame state rendered by the webcam HUD."""

    detected: bool = False
    digit: int | None = None
    confidence: float = 0.0
    probs: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.float32))
    model_input: np.ndarray | None = None
    mask: np.ndarray | None = None
    bbox: tuple[int, int, int, int] | None = None
    infer_ms: float = 0.0


class LiveRecognizer:
    """Pipeline connecting DigitPreprocessor, Predictor, and temporal smoothing."""

    def __init__(
        self,
        predictor: Predictor,
        preprocessor: DigitPreprocessor,
        window: int,
        miss_limit: int = 5,
    ) -> None:
        self._predictor = predictor
        self._preprocessor = preprocessor
        self._smoother = ProbabilitySmoother(window)
        self._miss_limit = miss_limit
        self._misses = 0
        self._last: RecognitionState | None = None

    def step(self, roi_bgr: np.ndarray) -> RecognitionState:
        """Process one ROI frame and return smoothed recognition state."""
        result = self._preprocessor(roi_bgr)
        if result.model_input is None:
            self._misses += 1
            if self._misses > self._miss_limit:
                self._smoother.reset()
                self._last = None
            base = self._last if self._last is not None else RecognitionState()
            return replace(base, detected=False, bbox=None, mask=result.mask)

        self._misses = 0
        started = time.perf_counter()
        probs = self._predictor(result.model_input.reshape(1, IMG_SIZE, IMG_SIZE, 1))
        infer_ms = (time.perf_counter() - started) * 1000.0
        smoothed = self._smoother.update(probs)
        digit = int(np.argmax(smoothed))
        state = RecognitionState(
            detected=True,
            digit=digit,
            confidence=float(smoothed[digit]),
            probs=smoothed,
            model_input=result.model_input,
            mask=result.mask,
            bbox=result.bbox,
            infer_ms=infer_ms,
        )
        self._last = state
        return state


# --------------------------------------------------------------------------- #
# Camera and HUD
# --------------------------------------------------------------------------- #
class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or stops delivering frames."""


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a webcam and verify that it delivers a frame."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = cap.read()
        if ok:
            logger.info(
                "camera index=%d opened (%dx%d)",
                index,
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            return cap
        cap.release()
    raise CameraError(
        f"Could not open camera index {index}. Check connection, permissions, or try --camera-index 1."
    )


def compute_roi(frame_shape: tuple[int, ...], roi_size: int) -> tuple[int, int, int, int]:
    """Return a centered square ROI as (x0, y0, x1, y1)."""
    h, w = frame_shape[:2]
    size = min(roi_size, h, w)
    x0, y0 = (w - size) // 2, (h - size) // 2
    return x0, y0, x0 + size, y0 + size


def _text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.5,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_panel(
    height: int,
    state: RecognitionState,
    fps: float,
    settings: PreprocessConfig,
    min_confidence: float,
) -> np.ndarray:
    """Draw the side HUD panel with model input, prediction, and class bars."""
    panel = np.full((height, PANEL_WIDTH, 3), PANEL_BG, dtype=np.uint8)
    confident = state.digit is not None and state.confidence >= min_confidence

    _text(panel, "MODEL INPUT (28x28)", (16, 24), 0.55)
    scale = 5
    size = IMG_SIZE * scale
    ox, oy = (PANEL_WIDTH - size) // 2, 32
    if state.model_input is not None:
        img = cv2.resize(
            (state.model_input * 255).astype(np.uint8),
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        )
        panel[oy : oy + size, ox : ox + size] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(panel, (ox - 1, oy - 1), (ox + size, oy + size), GRAY, 1)

    digit_text = str(state.digit) if confident else "?"
    digit_color = GREEN if (confident and state.detected) else GRAY
    _text(panel, "Prediction", (16, 196), 0.5, GRAY)
    _text(panel, digit_text, (16, 240), 1.8, digit_color, 3)

    bar_x, bar_y, bar_w, bar_h = 16, 252, PANEL_WIDTH - 32, 18
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), GRAY, 1)
    fill = int(bar_w * float(np.clip(state.confidence, 0.0, 1.0)))
    cv2.rectangle(
        panel,
        (bar_x + 1, bar_y + 1),
        (bar_x + max(fill - 1, 0), bar_y + bar_h - 1),
        GREEN if confident else ORANGE,
        cv2.FILLED,
    )
    thr_x = bar_x + int(bar_w * min_confidence)
    cv2.line(panel, (thr_x, bar_y - 3), (thr_x, bar_y + bar_h + 3), WHITE, 1)
    _text(
        panel,
        f"{state.confidence * 100:5.1f}%",
        (bar_x + 6, bar_y + 13),
        0.45,
        WHITE if fill < bar_w // 2 else (0, 0, 0),
    )

    top = 290
    for cls in range(NUM_CLASSES):
        y = top + cls * 15
        p = float(state.probs[cls])
        _text(panel, str(cls), (16, y + 11), 0.45, WHITE if cls == state.digit else GRAY)
        max_w = PANEL_WIDTH - 36 - 56
        cv2.rectangle(
            panel,
            (36, y + 2),
            (36 + int(max_w * p), y + 12),
            GREEN if cls == state.digit and state.detected else GRAY,
            cv2.FILLED,
        )
        _text(panel, f"{p * 100:4.0f}%", (36 + max_w + 6, y + 11), 0.4, GRAY)

    _text(panel, f"inference {state.infer_ms:5.2f} ms | {fps:4.1f} FPS", (16, height - 44), 0.42, GRAY)
    _text(panel, f"thresh={settings.threshold}  ink={settings.ink}", (16, height - 28), 0.42, GRAY)
    _text(panel, "q quit  t thresh  i ink  m mirror", (16, height - 12), 0.42, GRAY)
    return panel


def render_frame(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    state: RecognitionState,
    fps: float,
    settings: PreprocessConfig,
    min_confidence: float,
    mirror: bool,
) -> np.ndarray:
    """Compose the camera view and HUD panel into a single image."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = roi
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    dx0, dx1 = (w - x1, w - x0) if mirror else (x0, x1)

    cv2.rectangle(view, (dx0, y0), (dx1, y1), GREEN if state.detected else GRAY, 2)
    if state.bbox is not None:
        bx, by, bw, bh = state.bbox
        if mirror:
            bx = (x1 - x0) - bx - bw
        cv2.rectangle(view, (dx0 + bx, y0 + by), (dx0 + bx + bw, y0 + by + bh), BLUE, 1)

    _text(
        view,
        "Place digit here" if not state.detected else "Digit detected",
        (dx0, max(18, y0 - 10)),
        0.6,
        GREEN if state.detected else GRAY,
        2,
    )
    _text(view, f"FPS: {fps:4.1f}", (10, 24), 0.6, GREEN, 2)
    if state.digit is not None and state.confidence >= min_confidence:
        _text(
            view,
            f"Prediction: {state.digit} ({state.confidence * 100:.1f}%)",
            (dx0, min(h - 10, y1 + 30)),
            0.8,
            RED,
            2,
        )

    panel_h = max(h, MIN_PANEL_HEIGHT)
    if panel_h > h:
        view = cv2.copyMakeBorder(view, 0, panel_h - h, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return np.hstack((view, draw_panel(panel_h, state, fps, settings, min_confidence)))


def render_debug_mask(state: RecognitionState) -> np.ndarray | None:
    """Return the cleaned ROI mask annotated with the selected bounding box."""
    if state.mask is None:
        return None
    debug = cv2.cvtColor(state.mask, cv2.COLOR_GRAY2BGR)
    if state.bbox is not None:
        x, y, w, h = state.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), GREEN, 2)
    return debug


def run_live_camera(args: argparse.Namespace) -> int:
    """Run live webcam inference until the user quits."""
    logger.info("Starting live webcam inference")
    model_path: Path = args.model_path
    if not model_path.exists():
        logger.error("Model file %s not found. Train a model first (`train` subcommand).", model_path)
        return 1
    try:
        predictor = build_predictor(model_path, args.backend)
    except Exception:
        logger.exception("Failed to load model %s", model_path)
        return 1

    settings = PreprocessConfig(threshold=args.threshold, ink=args.ink)
    recognizer = LiveRecognizer(predictor, DigitPreprocessor(settings), args.smoothing_window)
    try:
        cap = open_camera(args.camera_index, args.width, args.height)
    except CameraError as exc:
        logger.error("%s", exc)
        return 1

    mirror: bool = args.mirror
    fps, last_tick, failures = 0.0, time.perf_counter(), 0
    max_failures = 30
    logger.info("Webcam initialized. Press 'q' or ESC to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > max_failures:
                    raise CameraError("Camera stopped delivering frames.")
                time.sleep(0.05)
                continue
            failures = 0

            roi = compute_roi(frame.shape, args.roi_size)
            x0, y0, x1, y1 = roi
            state = recognizer.step(frame[y0:y1, x0:x1].copy())

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_tick, 1e-6)
            fps = 0.9 * fps + 0.1 * instant_fps if fps else instant_fps
            last_tick = now

            cv2.imshow(
                WINDOW_NAME,
                render_frame(frame, roi, state, fps, settings, args.min_confidence, mirror),
            )
            if args.debug:
                debug = render_debug_mask(state)
                if debug is not None:
                    cv2.imshow(DEBUG_WINDOW_NAME, debug)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("t"):
                settings.threshold = "otsu" if settings.threshold == "adaptive" else "adaptive"
                logger.info("threshold -> %s", settings.threshold)
            elif key == ord("i"):
                settings.ink = "light" if settings.ink == "dark" else "dark"
                logger.info("ink -> %s", settings.ink)
            elif key == ord("m"):
                mirror = not mirror
    except CameraError as exc:
        logger.error("%s", exc)
        return 1
    except cv2.error as exc:
        logger.error("OpenCV display error: %s", exc)
        return 1
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _open_unit_interval(value: str) -> float:
    number = float(value)
    if not 0.0 < number < 1.0:
        raise argparse.ArgumentTypeError("must be strictly between 0 and 1")
    return number


def _unit_interval(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with train, evaluate, webcam, and menu subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Model file (.keras).")
    common.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    common.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    common.add_argument("--log-file", type=Path, default=None, help="Also write logs to this file.")

    parser = argparse.ArgumentParser(
        prog="mnist_vision.py",
        description="Train an MNIST CNN and run live webcam digit recognition.",
        epilog="Run with no arguments in a terminal for an interactive menu.",
    )
    sub = parser.add_subparsers(dest="command", metavar="{train,evaluate,webcam,menu}")

    train = sub.add_parser("train", parents=[common], help="Train the model.")
    train.add_argument("--epochs", type=_positive_int, default=50)
    train.add_argument("--batch-size", type=_positive_int, default=128)
    train.add_argument(
        "--val-split",
        type=_open_unit_interval,
        default=0.1,
        help="Fraction of the training set held out for validation (default: 0.1).",
    )
    train.add_argument("--learning-rate", type=float, default=1e-3, help="Peak learning rate.")
    train.add_argument("--weight-decay", type=float, default=5e-3, help="AdamW weight decay.")
    train.add_argument("--label-smoothing", type=_unit_interval, default=0.1)
    train.add_argument("--patience", type=_positive_int, default=7, help="Early-stopping patience.")
    train.add_argument("--no-augment", action="store_true", help="Disable data augmentation.")
    train.add_argument("--deterministic", action="store_true", help="Force deterministic TF ops.")
    train.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    train.set_defaults(func=lambda a: (train_high_accuracy_model(TrainConfig.from_args(a)), 0)[1])

    evaluate = sub.add_parser("evaluate", parents=[common], help="Evaluate a saved model.")
    evaluate.add_argument("--batch-size", type=_positive_int, default=256)
    evaluate.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    evaluate.set_defaults(func=lambda a: run_evaluate(a.model_path, a.batch_size, a.report_dir))

    webcam = sub.add_parser("webcam", parents=[common], help="Run live webcam inference.")
    webcam.add_argument("--camera-index", type=int, default=0)
    webcam.add_argument("--width", type=_positive_int, default=640)
    webcam.add_argument("--height", type=_positive_int, default=480)
    webcam.add_argument("--roi-size", type=_positive_int, default=300)
    webcam.add_argument("--threshold", choices=["adaptive", "otsu"], default="adaptive")
    webcam.add_argument("--ink", choices=["dark", "light"], default="dark")
    webcam.add_argument("--smoothing-window", type=_positive_int, default=7)
    webcam.add_argument("--min-confidence", type=_unit_interval, default=0.7)
    webcam.add_argument("--backend", choices=["keras", "tflite"], default="keras")
    webcam.add_argument("--mirror", action="store_true")
    webcam.add_argument("--debug", action="store_true")
    webcam.set_defaults(func=run_live_camera)

    menu = sub.add_parser("menu", parents=[common], help="Interactive menu.")
    menu.set_defaults(func=lambda a: run_interactive(parser))
    return parser


def run_interactive(parser: argparse.ArgumentParser) -> int:
    """Simple text menu executing each command with defaults."""
    options = {"1": "train", "2": "evaluate", "3": "webcam"}
    while True:
        print("\n========================================")
        print(" MNIST Vision System")
        print("========================================")
        print("1. Train High-Accuracy Model")
        print("2. Evaluate Saved Model on Test Set")
        print("3. Run Live Webcam Inference")
        print("4. Exit")
        try:
            choice = input("\nEnter your choice (1/2/3/4): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice not in options:
            print("Exiting...")
            return 0
        try:
            menu_args = parser.parse_args([options[choice]])
            code = menu_args.func(menu_args)
        except KeyboardInterrupt:
            logger.warning("Interrupted; returning to menu.")
            continue
        if code:
            logger.warning("%s finished with exit code %d", options[choice], code)


def main(argv: Sequence[str] | None = None) -> int:
    """Program entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        if sys.stdin.isatty():
            setup_logging("INFO")
            return run_interactive(parser)
        parser.print_help()
        return 2

    setup_logging(args.log_level, args.log_file)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130
    except Exception:
        logger.exception("Fatal error")
        return 1


if __name__ == "__main__":
    sys.exit(main())