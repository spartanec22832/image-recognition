import argparse
import hashlib
import random
import shutil
from pathlib import Path

from src.features import read_rgb


def select_images(source: Path, seen: set[bytes], limit: int | None = None) -> list[Path]:
    paths = sorted(p for p in source.rglob("*") if p.is_file())
    if limit is not None:
        random.Random(42).shuffle(paths)

    selected = []
    skipped = duplicates = 0
    for path in paths:
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            skipped += 1
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in seen:
                duplicates += 1
                continue
            read_rgb(path)
        except (OSError, ValueError, SyntaxError):
            skipped += 1
            continue
        seen.add(digest)
        selected.append(path)
        if len(selected) == limit:
            break

    print(f"{source}: отобрано {len(selected)}, пропущено {skipped}, "
          f"дубликатов {duplicates}, не рассмотрено "
          f"{len(paths) - len(selected) - skipped - duplicates}")
    return selected


def prepare(coco: Path, voc: Path, size: int, rebuild: bool):
    if size <= 1000:
        raise ValueError("Размер базы должен быть больше 1000.")
    train, database = Path("data/train"), Path("data/database")
    for source in (coco, voc):
        if not source.is_dir():
            raise ValueError(f"Нет каталога {source}")
        for target in (train, database):
            if (source.resolve().is_relative_to(target.resolve())
                    or target.resolve().is_relative_to(source.resolve())):
                raise ValueError("Исходные и целевые каталоги не должны пересекаться.")

    for target in (train, database):
        if target.is_symlink() or target.is_junction():
            raise ValueError(f"Целевой каталог является ссылкой: {target}")
        if target.exists() and any(target.iterdir()) and not rebuild:
            raise ValueError(f"{target} не пуст. Для замены обоих наборов укажите --rebuild.")

    seen = set()
    training = select_images(coco, seen)
    images = select_images(voc, seen, size)
    if len(training) != 128 or len(images) <= 1000:
        raise ValueError("Нужно 128 изображений COCO128 и более 1000 VOC. Проверьте источники.")
    if len(images) < size:
        print(f"Недостаточно валидных файлов для запрошенного размера {size}.")

    for target, paths in ((train, training), (database, images)):
        if rebuild and target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(paths):
            shutil.copyfile(path, target / f"{index:05d}_{path.name}")
        print(f"{target}: подготовлено {len(paths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка COCO128 и Pascal VOC 2012")
    parser.add_argument("--coco-dir", required=True, type=Path)
    parser.add_argument("--voc-dir", required=True, type=Path)
    parser.add_argument("--database-size", type=int, default=2000)
    parser.add_argument("--rebuild", action="store_true", help="Заменить оба подготовленных набора")
    args = parser.parse_args()
    try:
        prepare(args.coco_dir, args.voc_dir, args.database_size, args.rebuild)
    except (OSError, ValueError) as error:
        parser.error(str(error))
