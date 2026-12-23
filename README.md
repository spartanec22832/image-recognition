# image-recognition

Локальное приложение для поиска визуально похожих фотографий. Пользователь
загружает изображение и получает K ближайших снимков из Pascal VOC.

## Быстрый запуск

Если уже есть окружение с зависимостями, каталог `data/database` и оба файла
`artifacts/visual_vocabulary.joblib` и `artifacts/database.csv`, запустите из корня проекта

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Приложение будет доступно по адресу:
```text
http://localhost:8501
```

Подгрузите изображение формата JPG, JPEG, PNG, WEBP, TIFF или TIF

### 1. Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests
```

Для тестов не нужны датасеты и обученная модель. Если активация недоступна,
после создания окружения используйте `.\.venv\Scripts\python.exe` вместо `python`.

### 2. Получение данных

Скачайте COCO128 из Ultralytics и архив trainval Pascal VOC 2012 с зеркала
и распакуйте только изображения:

```powershell
New-Item -ItemType Directory -Force data/raw
curl.exe -fsSL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o data/raw/coco128.zip
curl.exe -fsSL https://data.pjreddie.com/files/VOCtrainval_11-May-2012.tar -o data/raw/VOCtrainval_11-May-2012.tar
tar -xf data/raw/coco128.zip -C data/raw coco128/images
tar -xf data/raw/VOCtrainval_11-May-2012.tar -C data/raw VOCdevkit/VOC2012/JPEGImages
```

### 3. Подготовка и обучение

```powershell
python -m scripts.prepare_data --coco-dir data/raw/coco128/images/train2017 --voc-dir data/raw/VOCdevkit/VOC2012/JPEGImages --database-size 2000
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "8"
python -m scripts.train_vocabulary
```


### 4. Индексация и проверка поиска

Если словарь и `data/database` уже подготовлены, пропустите скачивание,
подготовку данных и обучение. Из корня проекта в активированном окружении выполните:

```powershell
python -m scripts.build_index
python -m scripts.search_image --image data/database/00000_2008_002408.jpg --k 5
python -m scripts.search_image --image data/raw/VOCdevkit/VOC2012/JPEGImages/2007_000042.jpg --k 5
python -m unittest discover -s tests
```

### 5. Запуск приложения

```powershell
python -m streamlit run app.py
```

Streamlit кеширует словарь, матрицу и готовую модель ближайших соседей.
Загруженное изображение обрабатывается в памяти. При замене словаря
остановите сервер через Ctrl+C, выполните `python -m scripts.build_index`
и снова запустите приложение. После замены CSV также перезапустите сервер.


## Структура

- `app.py` — интерфейс Streamlit.
- `src/` — чтение изображений и SIFT, кодирование BoVW, загрузка индекса и поиск.
- `scripts/` — подготовка данных, обучение, индексация и запрос из терминала.
- `tests/` — тесты
- `data/` и `artifacts/` — локальные данные, словарь и CSV.
