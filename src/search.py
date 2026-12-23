import csv
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from src.encoder import WORDS, encode_image, load_vocabulary

DATABASE = Path("data/database")
INDEX = Path("artifacts/database.csv")
HEADER = ["id", "image_path", "vector"]


def parse_vector(raw: str) -> np.ndarray:
    values = json.loads(raw)
    if (not isinstance(values, list) or len(values) != WORDS
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in values)):
        raise ValueError("Нужен массив из 512 конечных чисел от 0 до 1.")
    vector = np.asarray(values, dtype=np.float32)
    if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5, rtol=0):
        raise ValueError("L2-норма вектора отличается от 1.")
    return vector


def read_index(path: Path = INDEX) -> tuple[list[tuple[int, str]], np.ndarray]:
    metadata, vectors = [], []
    ids, paths = set(), set()
    base = DATABASE.resolve()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            if next(reader, None) != HEADER:
                raise ValueError("Ожидается заголовок id,image_path,vector.")
            for row in reader:
                raw_id, name, raw_vector = row
                image_id = int(raw_id)
                image = Path(name)
                resolved = image.resolve()
                if (image.anchor or ".." in image.parts or not image.is_relative_to(DATABASE)
                        or not resolved.is_relative_to(base) or not resolved.is_file()):
                    raise ValueError(f"Недопустимый путь или нет файла: {name}")
                if image_id in ids or resolved in paths:
                    raise ValueError("Повтор ID или пути.")
                vectors.append(parse_vector(raw_vector))
                metadata.append((image_id, name))
                ids.add(image_id)
                paths.add(resolved)
        except (ValueError, csv.Error, OSError) as error:
            raise ValueError(f"{path}, строка {reader.line_num}: {error}") from error
    if not vectors:
        raise ValueError("В индексе нет изображений.")
    return metadata, np.stack(vectors)


class ImageSearch:
    """Загружает ресурсы один раз для всех запросов."""

    def __init__(self, vocabulary: KMeans, path: Path = INDEX):
        self.vocabulary = vocabulary
        self.metadata, matrix = read_index(path)
        self.neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)

    def search(self, rgb: np.ndarray, k: int) -> list[tuple[int, str, float]]:
        if type(k) is not int or not 1 <= k <= len(self.metadata):
            raise ValueError(f"K должно быть целым от 1 до {len(self.metadata)}.")
        vector = encode_image(rgb, self.vocabulary)
        if vector is None:
            raise ValueError("На изображении нет ключевых точек SIFT.")
        distances, positions = self.neighbors.kneighbors(vector[None, :], n_neighbors=k)
        return [(*self.metadata[pos], float(distance))
                for pos, distance in zip(positions[0], distances[0])]


def load_search() -> ImageSearch:
    return ImageSearch(load_vocabulary())
