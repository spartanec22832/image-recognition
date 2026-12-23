import csv
import json
from time import perf_counter

from src.encoder import encode_image, load_vocabulary
from src.features import read_rgb
from src.search import DATABASE, HEADER, INDEX, read_index


def main():
    start = perf_counter()
    vocabulary = load_vocabulary()
    if not DATABASE.is_dir():
        raise FileNotFoundError(f"Отсутствует база Stage 01: {DATABASE}")
    files = sorted(p for p in DATABASE.iterdir() if p.is_file())
    temporary = INDEX.with_suffix(".csv.tmp")
    indexed = unreadable = empty = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            for image_id, path in enumerate(files):
                try:
                    rgb = read_rgb(path)
                except (OSError, ValueError, SyntaxError) as error:
                    unreadable += 1
                    print(f"{path}: ошибка чтения ({error})")
                    continue
                vector = encode_image(rgb, vocabulary)
                if vector is None:
                    empty += 1
                    print(f"{path}: нет точек SIFT")
                    continue
                writer.writerow([image_id, path.as_posix(), json.dumps(vector.tolist(), allow_nan=False)])
                indexed += 1

        print(f"Обработано: {len(files)}, включено: {indexed}, пропущено: {unreadable + empty} "
              f"(ошибки чтения: {unreadable}, без точек: {empty}).")
        if indexed <= 1000:
            raise ValueError("Пополните базу Stage 01: требуется более 1000 валидных изображений.")
        read_index(temporary)
        temporary.replace(INDEX)
        print(f"{INDEX}: {INDEX.stat().st_size} байт, {perf_counter() - start:.2f} с.")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
