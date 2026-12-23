from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_rgb(source: Path | BinaryIO) -> np.ndarray:
    """Прочитать файл или поток с учётом ориентации камеры."""
    with Image.open(source) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def extract_sift(rgb: np.ndarray) -> np.ndarray:
    """Для RGB uint8 вернуть матрицу float32 с 128 столбцами."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, descriptors = cv2.SIFT_create().detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    return descriptors[np.isfinite(descriptors).all(axis=1)]
