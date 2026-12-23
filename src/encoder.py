from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans

from src.features import extract_sift

WORDS = 512


def load_vocabulary(path: Path = Path("artifacts/visual_vocabulary.joblib")) -> KMeans:
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует словарь Stage 01: {path}")
    model = joblib.load(path)
    if (getattr(model, "n_clusters", None) != WORDS
            or getattr(model, "n_features_in_", None) != 128
            or model.cluster_centers_.shape != (WORDS, 128)
            or not np.isfinite(model.cluster_centers_).all()):
        raise ValueError("Ожидается словарь из 512 центров размерности 128.")
    return model


def encode_image(rgb: np.ndarray, vocabulary: KMeans) -> np.ndarray | None:
    """Вернуть L2-нормированную гистограмму или None при отсутствии точек."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        raise ValueError("Ожидается непустое RGB-изображение uint8.")
    descriptors = extract_sift(rgb)
    if not len(descriptors):
        return None
    labels = vocabulary.predict(descriptors)
    histogram = np.bincount(labels, minlength=WORDS).astype(np.float32)
    return histogram / np.linalg.norm(histogram)
