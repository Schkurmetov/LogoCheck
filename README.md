# 🔍 LogoCheck — система верификации подлинности логотипов

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv8-ultralytics-purple"/>
  <img src="https://img.shields.io/badge/Flask-3.0-black?logo=flask"/>
  <img src="https://img.shields.io/badge/Docker-ready-2496ed?logo=docker&logoColor=white"/>
</p>

Автоматизированная система для обнаружения и верификации подлинности логотипов брендов одежды на фото и видео. Двухэтапный пайплайн: **YOLOv8** находит логотип на изображении → **EfficientNet-B0** определяет бренд и сравнивает с эталонной базой.

---

## Как это работает

```
Фото / Видео
     │
     ▼
┌─────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  YOLOv8n   │────▶│  EfficientNet-B0 │────▶│  KMeans-верификация │
│  Детекция  │     │  Классификация   │     │  Косинусное сходство │
└─────────────┘     └──────────────────┘     └─────────────────────┘
     │                      │                          │
  bounding box           бренд                   REAL / FAKE
```

Ключевая особенность: эталонная база хранит не один усреднённый вектор на бренд, а **K=5 KMeans-кластеров**. Это позволяет корректно обрабатывать бренды с несколькими визуальными вариантами логотипа (чёрный/белый, вышивка/принт и т.д.).

---

## Возможности

- ✅ Верификация фотографий — REAL / FAKE с числовым показателем сходства
- ✅ Обработка видеофайлов с трекингом и сглаживанием вердикта
- ✅ Режим веб-камеры в реальном времени
- ✅ Веб-интерфейс с drag & drop загрузкой файлов
- ✅ История всех проверок в SQLite с фильтрацией
- ✅ GradCAM-визуализация — показывает на что смотрит нейросеть
- ✅ Синтетические фейки и ROC-кривая для оценки системы
- ✅ Сравнительный анализ архитектур (EfficientNet / ResNet / MobileNet)
- ✅ Экспорт моделей в ONNX
- ✅ Docker-контейнеризация

---

## Демонстрация

### Веб-интерфейс
![Веб-интерфейс](assets/web_interface.png)
![Веб-интерфейс](assets/history_page.png)
### Результат верификации
![Верификация](assets/demo_verify.jpg)
### GradCAM — на что смотрит нейросеть
![GradCAM](assets/gradcam.jpg)

### ROC-кривая верификационного модуля
![ROC](assets/roc_curve.png)

### Кривые обучения классификатора
![Training](assets/training_curves.png)

---

## Быстрый старт через Docker

```bash
git clone https://github.com/Schkurmetov/LogoCheck.git
cd LogoCheck
```

Открой `docker-compose.yml` и укажи путь к папке с обученными моделями:

```yaml
volumes:
  - D:/DIPLOM/logo_recognition_work_v2:/data/work   # ← твой путь
```

Запусти:

```bash
docker compose up
```

Открой браузер: **http://localhost:5000**

---

## Установка для обучения

### Требования

- Python **3.11** (не 3.12+ — PyTorch CUDA пока не поддерживает)
- NVIDIA GPU рекомендуется (CUDA 12.1+), CPU тоже работает

### 1. Клонируй репозиторий

```bash
git clone https://github.com/Schkurmetov/LogoCheck.git
cd LogoCheck
```

### 2. Создай окружение на Python 3.11

```bash
py -3.11 -m venv .venv311
.venv311\Scripts\Activate.ps1       # Windows
source .venv311/bin/activate        # macOS / Linux
```

### 3. Установи PyTorch с CUDA

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Без GPU (только CPU):

```bash
pip install torch torchvision
```

### 4. Установи остальные зависимости

```bash
pip install -r Requirements.txt
```

---

## Настройка

Открой `config.py` и укажи два пути:

```python
SOURCE_DIR = r"D:\datasets\LogoDet-3K\Clothes"   # датасет
WORK_DIR   = r"D:\logo_recognition_work"          # рабочая папка (создастся сама)
```

Датасет: **LogoDet-3K** подмножество Clothes.
Скачать: [kaggle.com/datasets/...](https://www.kaggle.com/datasets/lyly99/logodet3k)

---

## Обучение пайплайна

```bash
# Шаг 1 — подготовка данных и вырезание кропов
python prepare_data.py

# Шаг 2 — обучение детектора YOLOv8 
python train_detector.py

# Шаг 3 — повторно для вырезания кропов детектором
python prepare_data.py

# Шаг 4 — обучение классификатора EfficientNet-B0 
python train_classifier.py

# Шаг 5 — построение эталонной базы KMeans
python build_reference.py
```

После этого система готова к работе.

---

## Использование

### Веб-интерфейс

```bash
python app.py
# → http://localhost:5000
```

### Командная строка

```bash
# Проверка одного фото
python verify_logo.py --image фото.jpg

# Проверка папки
python verify_logo.py --folder D:\тест\ --conf 0.2

# Видеофайл
python verify_video.py --video видео.mp4

# Веб-камера
python verify_video.py --webcam

# GradCAM — визуализация внимания модели
python gradcam.py --image фото.jpg --show

# Синтетические фейки + ROC-кривая
python generate_fakes.py --n 50

# Сравнение архитектур
python compare_architectures.py --skip_existing

# Экспорт в ONNX
python export_onnx.py
```

---

## Структура проекта

```
logocheck/
├── config.py                — пути и гиперпараметры
├── prepare_data.py          — подготовка датасета
├── train_detector.py        — обучение YOLOv8
├── train_classifier.py      — обучение EfficientNet-B0
├── build_reference.py       — построение эталонной базы KMeans
├── verify_logo.py           — верификация изображений
├── verify_video.py          — верификация видео и веб-камеры
├── inference.py             — детекция + классификация без верификации
├── gradcam.py               — GradCAM визуализация
├── generate_fakes.py        — синтетические фейки и ROC-кривая
├── compare_architectures.py — сравнение EfficientNet/ResNet/MobileNet
├── export_onnx.py           — экспорт моделей в ONNX
├── db.py                    — SQLite логирование проверок
├── app.py                   — Flask веб-приложение
├── templates/
│   ├── index.html           — главная страница
│   └── history.html         — история проверок
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── Requirements.txt
```

Рабочая папка `WORK_DIR` (веса, кропы, датасет) создаётся автоматически и **не входит в репозиторий**.

---

## Стек технологий

| Компонент | Версия |
|---|---|
| Python | 3.11 |
| PyTorch | ≥ 2.0 |
| Ultralytics YOLOv8 | ≥ 8.0 |
| EfficientNet-B0 | torchvision |
| Flask | ≥ 3.0 |
| SQLite | встроен |
| scikit-learn | KMeans |
| OpenCV | ≥ 4.8 |
| Docker | — |

---

## Лицензия

MIT