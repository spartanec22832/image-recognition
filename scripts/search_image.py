import argparse
from pathlib import Path

from src.features import read_rgb
from src.search import load_search


def main():
    parser = argparse.ArgumentParser(description="Поиск похожих изображений по BoVW")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    try:
        rgb = read_rgb(args.image)
        results = load_search().search(rgb, args.k)
    except (OSError, ValueError, SyntaxError) as error:
        parser.error(str(error))

    print("№  ID  Косинусное расстояние  Путь")
    for rank, (image_id, path, distance) in enumerate(results, 1):
        print(f"{rank:2} {image_id:5} {distance:.8f}  {path}")


if __name__ == "__main__":
    main()
