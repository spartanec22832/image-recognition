from pathlib import Path
from pickle import UnpicklingError

import streamlit as st
from PIL import Image

from src.features import read_rgb
from src.search import DATABASE, INDEX, ImageSearch, load_search

IMAGE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


@st.cache_resource(show_spinner="Загружаем словарь и индекс…")
def get_engine() -> ImageSearch:
    return load_search()


def show_results(results):
    images = []
    for _, path, _ in results:
        try:
            images.append(read_rgb(Path(path)))
        except IMAGE_ERRORS:
            st.error(f"Не удалось открыть {path}. Восстановите файл базы и повторите поиск.")
            return

    st.subheader("Похожие изображения")
    st.caption("Косинусное сходство визуальных признаков, от большего к меньшему.")
    for start in range(0, len(results), 5):
        columns = st.columns(5)
        for i in range(start, min(start + 5, len(results))):
            similarity = 1 - results[i][2]
            with columns[i - start]:
                st.markdown(f"**№ {i + 1}** · {similarity:.1%}")
                st.image(images[i], width="stretch")


def main():
    st.set_page_config(page_title="Поиск по изображению", layout="wide")
    st.title("Поиск по изображению")
    if not DATABASE.is_dir() or not any(DATABASE.iterdir()):
        st.error("Нет фотографий в data/database. Подготовьте данные по инструкции в README.")
        st.code("python -m scripts.prepare_data --coco-dir data/raw/coco128/images/train2017 "
                "--voc-dir data/raw/VOCdevkit/VOC2012/JPEGImages")
        return
    if not Path("artifacts/visual_vocabulary.joblib").is_file():
        st.error("Не найден визуальный словарь. После обучения заново постройте индекс.")
        st.code("python -m scripts.train_vocabulary\npython -m scripts.build_index")
        return
    if not INDEX.is_file():
        st.error("Не найден CSV-индекс изображений.")
        st.code("python -m scripts.build_index")
        return
    try:
        engine = get_engine()
    except (OSError, ValueError, EOFError, UnpicklingError) as error:
        st.error(f"Не удалось загрузить базу. Проверьте словарь, изображения и индекс. {error}")
        st.code("python -m scripts.build_index")
        return

    size = len(engine.metadata)
    total = f"{size:,}".replace(",", " ")
    st.write(f"Загрузите фотографию, чтобы найти похожие по текстуре и деталям "
             f"среди {total} снимков Pascal VOC.")
    controls, preview = st.columns([2, 1], gap="large", vertical_alignment="center")
    with controls:
        upload = st.file_uploader("Ваше изображение", type=["jpg", "jpeg", "png", "webp", "tiff", "tif"])
        limit = min(20, size)
        count, action = st.columns(2, vertical_alignment="bottom")
        k = count.number_input("Количество результатов", 1, limit, min(5, limit), step=1)
        submit = action.button("Найти похожие", icon=":material/search:", type="primary",
                               width="stretch", disabled=upload is None)
    if upload is None:
        return

    try:
        rgb = read_rgb(upload)
    except IMAGE_ERRORS:
        st.error("Не удалось прочитать изображение. Выберите исправный файл JPEG, PNG, WEBP или TIFF.")
        return
    height, width = rgb.shape[:2]
    preview.image(rgb, width=max(1, min(380, round(240 * width / height))))
    if submit:
        try:
            with st.spinner("Ищем похожие изображения…"):
                results = engine.search(rgb, k)
        except ValueError as error:
            st.warning(str(error))
            return
        show_results(results)


if __name__ == "__main__":
    main()
