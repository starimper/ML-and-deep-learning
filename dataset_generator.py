"""
Synthetic Geometric Pattern Dataset Generator
==============================================
Pure library module — no side effects on import.
Run main_train.py or ablation.py to generate data and figures.

11-class 28×28 grayscale dataset designed to stress-test convolutional
inductive bias against a flat MLP baseline. Three deliberately confusable
pairs plus a new ambiguous 11th class force the model to use local spatial
reasoning rather than global pixel statistics.

Confusable pairs
----------------
- Diagonal 35° vs Diagonal 50°   (small orientation difference)
- Circle vs Ellipse               (aspect-ratio discrimination)
- Rectangle vs Tilted Rectangle   (shear / corner displacement)
- Ellipse vs Rotated Ellipse 45°  (new — orientation of elongated shape)
"""

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Constants (importable by training scripts)
# ──────────────────────────────────────────────────────────────────────────────

SEED: int = 42
IMAGE_SIZE: int = 28
NOISE_STD: float = 0.24

CLASS_NAMES: list[str] = [
    "Horizontal Bars",    # 0  — easy reference
    "Vertical Bars",      # 1  — easy reference
    "Diagonal 35deg",     # 2  ─┐ confusable pair
    "Diagonal 50deg",     # 3  ─┘
    "Checkerboard",       # 4  — easy reference
    "Circle",             # 5  ─┐ confusable pair
    "Ellipse",            # 6  ─┘
    "Rectangle",          # 7  ─┐ confusable pair
    "Tilted Rectangle",   # 8  ─┘
    "Triangle",           # 9  — easy reference
    "Rotated Ellipse 45", # 10 — new: ambiguous with both Circle and Ellipse
]

NUM_CLASSES: int = len(CLASS_NAMES)

# Indices used in asymmetric sampling (main_train.py)
EASY_CLASSES: tuple[int, ...] = (0, 1, 4, 9)
HARD_CLASSES: tuple[int, ...] = (2, 3, 5, 6, 7, 8, 10)


# ──────────────────────────────────────────────────────────────────────────────
# Private drawing primitives
# ──────────────────────────────────────────────────────────────────────────────

def _add_noise(img: np.ndarray, noise_std: float = NOISE_STD,
               rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    return np.clip(img + rng.normal(0.0, noise_std, img.shape), 0.0, 1.0).astype("float32")


def _draw_rotated_line(img: np.ndarray, angle_deg: float,
                       center: np.ndarray, length: float, thickness: float) -> None:
    angle = np.deg2rad(angle_deg)
    direction = np.array([np.sin(angle), np.cos(angle)], dtype="float32")
    normal = np.array([direction[1], -direction[0]], dtype="float32")
    yy, xx = np.indices(img.shape)
    pts = np.stack([yy - center[0], xx - center[1]], axis=-1)
    along = pts @ direction
    across = np.abs(pts @ normal)
    img[(np.abs(along) <= length / 2) & (across <= thickness)] = 1.0


def _draw_ellipse_ring(img: np.ndarray, center: np.ndarray,
                       radius_y: float, radius_x: float,
                       thickness: float, angle_deg: float = 0.0) -> None:
    angle = np.deg2rad(angle_deg)
    yy, xx = np.indices(img.shape)
    y = yy - center[0]
    x = xx - center[1]
    xr = x * np.cos(angle) + y * np.sin(angle)
    yr = -x * np.sin(angle) + y * np.cos(angle)
    outer = (yr / radius_y) ** 2 + (xr / radius_x) ** 2
    iy = max(1.0, radius_y - thickness)
    ix = max(1.0, radius_x - thickness)
    inner = (yr / iy) ** 2 + (xr / ix) ** 2
    img[(outer <= 1.0) & (inner >= 1.0)] = 1.0


def _draw_rect_outline(img: np.ndarray, center: np.ndarray,
                       height: float, width: float,
                       thickness: float, shear: float = 0.0) -> None:
    yy, xx = np.indices(img.shape)
    y = yy - center[0]
    x = xx - center[1] - shear * y
    inside = (np.abs(y) <= height / 2) & (np.abs(x) <= width / 2)
    border_y = np.abs(np.abs(y) - height / 2) <= thickness
    border_x = np.abs(np.abs(x) - width / 2) <= thickness
    img[inside & (border_y | border_x)] = 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Per-class sample generator
# ──────────────────────────────────────────────────────────────────────────────

def _make_sample(class_id: int, rng: np.random.Generator,
                 noise_std: float = NOISE_STD) -> np.ndarray:
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype="float32")

    if class_id == 0:  # Horizontal bars
        bar_w = int(rng.integers(2, 5))
        gap = int(rng.integers(2, 5))
        x1, x2 = int(rng.integers(2, 5)), int(rng.integers(23, 27))
        y = int(rng.integers(1, 5))
        while y + bar_w < IMAGE_SIZE - 1:
            img[y:y + bar_w, x1:x2] = 1.0
            y += bar_w + gap

    elif class_id == 1:  # Vertical bars
        bar_w = int(rng.integers(2, 5))
        gap = int(rng.integers(2, 5))
        y1, y2 = int(rng.integers(2, 5)), int(rng.integers(23, 27))
        x = int(rng.integers(1, 5))
        while x + bar_w < IMAGE_SIZE - 1:
            img[y1:y2, x:x + bar_w] = 1.0
            x += bar_w + gap

    elif class_id == 2:  # Diagonal 35°
        angle = 35.0 + float(rng.normal(0, 4))
        center = np.array([14 + rng.integers(-3, 4), 14 + rng.integers(-3, 4)])
        _draw_rotated_line(img, angle, center,
                           length=float(34 + rng.integers(-3, 4)), thickness=1.4)

    elif class_id == 3:  # Diagonal 50°
        angle = 50.0 + float(rng.normal(0, 4))
        center = np.array([14 + rng.integers(-3, 4), 14 + rng.integers(-3, 4)])
        _draw_rotated_line(img, angle, center,
                           length=float(34 + rng.integers(-3, 4)), thickness=1.4)

    elif class_id == 4:  # Checkerboard
        sq = int(rng.integers(3, 5))
        oy, ox = int(rng.integers(0, sq)), int(rng.integers(0, sq))
        yy, xx = np.indices(img.shape)
        img[(((yy + oy) // sq + (xx + ox) // sq) % 2) == 0] = 1.0

    elif class_id == 5:  # Circle (mild anisotropy to overlap with Ellipse)
        center = np.array([14 + rng.integers(-3, 4), 14 + rng.integers(-3, 4)])
        r = float(rng.uniform(6.8, 9.8))
        stretch = float(rng.uniform(0.90, 1.10))
        _draw_ellipse_ring(img, center,
                           radius_y=r * stretch, radius_x=r / stretch,
                           thickness=float(rng.uniform(1.4, 2.4)),
                           angle_deg=float(rng.uniform(-10, 10)))

    elif class_id == 6:  # Ellipse (clear aspect ratio, random orientation)
        center = np.array([14 + rng.integers(-3, 4), 14 + rng.integers(-3, 4)])
        base = float(rng.uniform(7.0, 9.5))
        ratio = float(rng.uniform(1.18, 1.50))
        ry, rx = (base, base * ratio) if rng.random() < 0.5 else (base * ratio, base)
        _draw_ellipse_ring(img, center, radius_y=ry, radius_x=rx,
                           thickness=float(rng.uniform(1.4, 2.4)),
                           angle_deg=float(rng.uniform(-25, 25)))

    elif class_id == 7:  # Rectangle (small shear stays near 0)
        center = np.array([14 + rng.integers(-2, 3), 14 + rng.integers(-2, 3)])
        _draw_rect_outline(img, center,
                           height=float(rng.uniform(15.0, 20.0)),
                           width=float(rng.uniform(15.0, 20.0)),
                           thickness=float(rng.uniform(1.1, 2.1)),
                           shear=float(rng.uniform(-0.10, 0.10)))

    elif class_id == 8:  # Tilted Rectangle / parallelogram
        center = np.array([14 + rng.integers(-2, 3), 14 + rng.integers(-2, 3)])
        shear = float(rng.choice([-1, 1]) * rng.uniform(0.12, 0.28))
        _draw_rect_outline(img, center,
                           height=float(rng.uniform(15.0, 20.0)),
                           width=float(rng.uniform(15.0, 20.0)),
                           thickness=float(rng.uniform(1.1, 2.1)),
                           shear=shear)

    elif class_id == 9:  # Triangle (filled)
        peak_x = int(4 + rng.integers(-2, 3))
        peak_y = int(14 + rng.integers(-3, 4))
        base_x = int(23 + rng.integers(-2, 3))
        half_w = int(9 + rng.integers(-3, 4))
        for i in range(IMAGE_SIZE):
            t = (i - peak_x) / max(1, base_x - peak_x)
            if 0.0 <= t <= 1.0:
                left = int(peak_y - half_w * t)
                right = int(peak_y + half_w * t)
                img[i, max(0, left):min(IMAGE_SIZE, right + 1)] = 1.0

    elif class_id == 10:  # Rotated Ellipse 45° (new — ambiguous with both classes 5 & 6)
        # Fixed ≈45° rotation ± small jitter; clear aspect ratio ≥ 1.25.
        # Overlaps perceptually with Circle (when jitter nudges angle toward 0°)
        # and with Ellipse (which also has random orientation ±25°).
        center = np.array([14 + rng.integers(-3, 4), 14 + rng.integers(-3, 4)])
        base = float(rng.uniform(6.5, 9.0))
        ratio = float(rng.uniform(1.25, 1.60))
        ry, rx = base * ratio, base
        _draw_ellipse_ring(img, center, radius_y=ry, radius_x=rx,
                           thickness=float(rng.uniform(1.4, 2.4)),
                           angle_deg=float(45.0 + rng.normal(0, 8)))

    return _add_noise(img, noise_std=noise_std, rng=rng)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def generate_dataset(
    n_per_class_train: int = 600,
    n_per_class_val: int = 150,
    n_per_class_test: int = 300,
    seed: int = SEED,
    noise_std: float = NOISE_STD,
) -> tuple:
    """Return (X_train, y_train), (X_val, y_val), (X_test, y_test).

    All splits are balanced and shuffled. Pixel values in [0, 1] float32.
    Channel dimension is appended: shape = (N, 28, 28, 1).

    Parameters
    ----------
    n_per_class_train : int
        Samples per class in the training split.
    n_per_class_val : int
        Samples per class in the validation split.
    n_per_class_test : int
        Samples per class in the test split.
    seed : int
        Master RNG seed for reproducibility.
    noise_std : float
        Gaussian noise standard deviation applied to each sample.
        Pass 0.0 for noise-free images (used in ablation study).
    """
    rng = np.random.default_rng(seed)

    def _build_split(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for class_id in range(NUM_CLASSES):
            for _ in range(n_per_class):
                X.append(_make_sample(class_id, rng, noise_std=noise_std))
                y.append(class_id)
        X_arr = np.array(X, dtype="float32")[..., np.newaxis]   # (N,28,28,1)
        y_arr = np.array(y, dtype="int32")
        idx = rng.permutation(len(y_arr))
        return X_arr[idx], y_arr[idx]

    total_train = n_per_class_train * NUM_CLASSES
    total_val = n_per_class_val * NUM_CLASSES
    total_test = n_per_class_test * NUM_CLASSES
    print(f"Generating train set  ({total_train:,} samples, noise_std={noise_std:.2f})...")
    X_train, y_train = _build_split(n_per_class_train)
    print(f"Generating val set    ({total_val:,} samples)...")
    X_val, y_val = _build_split(n_per_class_val)
    print(f"Generating test set   ({total_test:,} samples)...")
    X_test, y_test = _build_split(n_per_class_test)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
