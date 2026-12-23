from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.cluster import KMeans

from src.features import extract_sift, read_rgb

MODEL_PATH = Path("artifacts/visual_vocabulary.joblib")
CLUSTERS = 512
SEED = 42


def collect_descriptors(directory: Path) -> np.ndarray:
    if not directory.is_dir():
        raise ValueError(f"Нет каталога {directory}. Запустите scripts.prepare_data.")
    batches = []
    skipped = empty = 0
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        try:
            image = read_rgb(path)
        except (OSError, ValueError, SyntaxError):
            skipped += 1
            continue
        descriptors = extract_sift(image)
        if len(descriptors):
            batches.append(descriptors)
        else:
            empty += 1

    total = sum(map(len, batches))
    print(f"С признаками: {len(batches)}, нечитаемых: {skipped}, без точек: {empty}. "
          f"Всего дескрипторов: {total}")
    if total < CLUSTERS:
        raise ValueError(f"Для {CLUSTERS} кластеров нужно минимум {CLUSTERS} дескрипторов.")
    return np.concatenate(batches)


def sample_descriptors(rows: np.ndarray, limit: int = 200_000) -> np.ndarray:
    if len(rows) <= limit:
        return rows
    indices = np.random.default_rng(SEED).choice(len(rows), limit, replace=False)
    return rows[indices]


def main():
    rows = sample_descriptors(collect_descriptors(Path("data/train")))
    model = KMeans(n_clusters=CLUSTERS, init="k-means++", n_init=1,
                   algorithm="lloyd", max_iter=300, tol=1e-4, random_state=SEED)
    print(f"Матрица: {rows.shape}, KMeans: {model.get_params()}", flush=True)
    start = perf_counter()
    model.fit(rows)
    print(f"Обучение: {perf_counter() - start:.2f} с, итераций: {model.n_iter_}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    temporary = MODEL_PATH.with_suffix(".tmp")
    joblib.dump(model, temporary)
    restored = joblib.load(temporary)
    sample = rows[:1024]
    labels = restored.predict(sample)
    if (restored.cluster_centers_.shape != (CLUSTERS, 128)
            or not np.isfinite(restored.cluster_centers_).all()
            or labels.shape != (len(sample),)
            or not np.issubdtype(labels.dtype, np.integer)
            or labels.min() < 0 or labels.max() >= CLUSTERS):
        raise ValueError("Ошибка проверки сохранённого словаря.")
    temporary.replace(MODEL_PATH)
    print(f"{MODEL_PATH}: проверено {len(labels)} меток ({labels.min()}–{labels.max()}). "
          "Если есть CSV-индекс, пересоздайте его.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
