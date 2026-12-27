# Multi-Class Animal Classification

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61DAFB?logo=react&logoColor=0b1215)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Classes](https://img.shields.io/badge/Classes-90%20Animals-2EA44F)
![Val Accuracy](https://img.shields.io/badge/Top--1%20Val%20Acc-84.44%25-brightgreen)
![Top-5 Accuracy](https://img.shields.io/badge/Top--5%20Val%20Acc-95.56%25-blue)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

A full-stack deep learning project that classifies **90 different animal species** using **transfer learning with MobileNetV2** in TensorFlow/Keras, served via a minimal **FastAPI** inference API and a modern **React + Vite** drag-and-drop web interface.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Web App Prediction Screenshots](#web-app-prediction-screenshots)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training & Evaluation Results](#training--evaluation-results)
- [Confusion Matrix & Classification Report](#confusion-matrix--classification-report)
- [Installation & Setup](#installation--setup)
- [Running the React Web App](#running-the-react-web-app)
- [Running Evaluation & Standalone Inference](#running-evaluation--standalone-inference)
- [Known Limitations & Technical Notes](#known-limitations--technical-notes)
- [License](#license)
- [Author](#author)

---

## Project Highlights

| Property | Value |
| --- | --- |
| **Task** | Multi-class image classification (90 animal species) |
| **Backbone** | MobileNetV2 (ImageNet pretrained, frozen base) |
| **Dataset Size** | 5,400 images (60 per class) |
| **Train / Validation Split** | 4,860 (90%) / 540 (10%) |
| **Input Resolution** | 224 × 224 × 3 (RGB, rescaled to `[0, 1]`) |
| **Saved Model (`MCAR.keras.bz2`) Top-1 Val Acc** | **84.44%** (456 / 540 correct) |
| **Saved Model (`MCAR.keras.bz2`) Top-5 Val Acc** | **95.56%** (516 / 540 correct) |
| **Macro F1 / Validation Loss** | **0.8403** / **0.7526** |
| **Perfect Classes (6/6 correct)** | **42 / 90** |
| **Notebook Cell 10 Recorded Run** | 87.22% val acc, 0.5344 loss *(see [Technical Notes](#known-limitations--technical-notes))* |
| **Web Stack** | **React + Vite** (`frontend/`) + **FastAPI** (`backend/`) |

---

## Web App Prediction Screenshots

Real screenshots captured from the live **React + Vite** app connected to the **FastAPI** backend running `MCAR.keras`:

### Cat (`99.99%` confidence)
![React App Prediction - Cat](docs/images/app_prediction_cat.png)

### Zebra (`99.99%` confidence)
![React App Prediction - Zebra](docs/images/app_prediction_zebra.png)

### Butterfly (`95.10%` confidence)
![React App Prediction - Butterfly](docs/images/app_prediction_butterfly.png)

### Original Notebook Inference Output (`cat/68a2e3af59.jpg`)
![Notebook Cat Prediction Output](docs/images/prediction_cat_notebook.png)

---

## Repository Structure

```text
Multi_Class_Animal_Classification/
├── MCAR.keras.bz2                           # Trained Keras model (bzip2 compressed, ~24.5 MB)
├── Multi_Class_Animal_Classification.ipynb  # Training, evaluation & inference notebook
├── class_names.json                         # Exact 90 class labels (alphabetical index 0–89)
├── evaluate.py                              # Reproducible eval: CM, report & metrics JSON
├── requirements.txt                         # Python dependencies (ML + FastAPI)
├── start.ps1                                # One-click Windows launcher (API + React UI)
├── LICENSE                                  # MIT License
├── backend/
│   ├── __init__.py
│   └── main.py                              # Minimal FastAPI inference API for MCAR.keras
├── frontend/                                # React + Vite image upload web app
│   ├── package.json
│   ├── vite.config.js                       # Proxies /api -> http://127.0.0.1:8000
│   ├── index.html
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── App.css
│       └── components/
│           ├── DropZone.jsx                 # Drag-and-drop / click image uploader
│           ├── PredictionCard.jsx           # Top prediction + Top-5 probability bars
│           └── ModelInfo.jsx                # Stats & searchable 90-class browser
├── docs/
│   ├── classification_report.txt            # Full 90-class precision/recall/F1 table
│   ├── metrics_summary.json                 # Machine-readable evaluation summary
│   └── images/
│       ├── sample_dataset_grid.png          # Sample images from 25 classes
│       ├── training_curves.png              # Training vs. validation accuracy & loss
│       ├── confusion_matrix.png             # Full 90×90 validation confusion matrix
│       ├── confusion_matrix_worst_classes.png # Error analysis: lowest recall & top pairs
│       ├── prediction_cat_notebook.png      # Original notebook inference output
│       ├── app_prediction_cat.png           # React UI prediction screenshot (Cat)
│       ├── app_prediction_zebra.png         # React UI prediction screenshot (Zebra)
│       └── app_prediction_butterfly.png     # React UI prediction screenshot (Butterfly)
├── .gitignore
└── README.md
```

---

## Dataset

This project uses the **[Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals)** from Kaggle (`iamsouravbanerjee/animal-image-dataset-90-different-animals`), downloaded automatically via `kagglehub`.

- **Total images:** `5,400` (`60` images per class)
- **Training split:** `4,860` images (`90%`, `54` per class)
- **Validation split:** `540` images (`10%`, `6` per class)
- **Image dimensions:** Varied raw resolutions and aspect ratios (e.g., `(147, 343, 3)` up to `(3072, 3072, 3)`), resized to **`224 × 224 × 3`**
- **Normalization:** `ImageDataGenerator(rescale=1./255, validation_split=0.1)` (scales pixels to `[0, 1]`; no geometric/color augmentation was applied in the original run)

### Sample Images

![Sample Dataset Grid](docs/images/sample_dataset_grid.png)

<details>
<summary><strong>View all 90 animal classes (alphabetical index 0–89)</strong></summary>

`0: antelope`, `1: badger`, `2: bat`, `3: bear`, `4: bee`, `5: beetle`, `6: bison`, `7: boar`, `8: butterfly`, `9: cat`, `10: caterpillar`, `11: chimpanzee`, `12: cockroach`, `13: cow`, `14: coyote`, `15: crab`, `16: crow`, `17: deer`, `18: dog`, `19: dolphin`, `20: donkey`, `21: dragonfly`, `22: duck`, `23: eagle`, `24: elephant`, `25: flamingo`, `26: fly`, `27: fox`, `28: goat`, `29: goldfish`, `30: goose`, `31: gorilla`, `32: grasshopper`, `33: hamster`, `34: hare`, `35: hedgehog`, `36: hippopotamus`, `37: hornbill`, `38: horse`, `39: hummingbird`, `40: hyena`, `41: jellyfish`, `42: kangaroo`, `43: koala`, `44: ladybugs`, `45: leopard`, `46: lion`, `47: lizard`, `48: lobster`, `49: mosquito`, `50: moth`, `51: mouse`, `52: octopus`, `53: okapi`, `54: orangutan`, `55: otter`, `56: owl`, `57: ox`, `58: oyster`, `59: panda`, `60: parrot`, `61: pelecaniformes`, `62: penguin`, `63: pig`, `64: pigeon`, `65: porcupine`, `66: possum`, `67: raccoon`, `68: rat`, `69: reindeer`, `70: rhinoceros`, `71: sandpiper`, `72: seahorse`, `73: seal`, `74: shark`, `75: sheep`, `76: snake`, `77: sparrow`, `78: squid`, `79: squirrel`, `80: starfish`, `81: swan`, `82: tiger`, `83: turkey`, `84: turtle`, `85: whale`, `86: wolf`, `87: wombat`, `88: woodpecker`, `89: zebra`

</details>

---

## Model Architecture

The classifier uses **transfer learning** with a frozen **MobileNetV2** feature extractor (`weights='imagenet'`, `include_top=False`) and a custom dense classification head:

```mermaid
flowchart LR
    A["Input Image\n(224 x 224 x 3)"] --> B["MobileNetV2 Base\n(ImageNet, Frozen)\n2,257,984 params"]
    B --> C["GlobalAveragePooling2D\n(1280)"]
    C --> D["Dense (1024, ReLU)\n1,311,744 params"]
    D --> E["Dropout*"]
    E --> F["Dense (90, Softmax)\n92,250 params"]
    F --> G["Predicted Class\n(90 Probabilities)"]
```

### Layer & Parameter Summary

| Layer | Output Shape | Parameters | Trainable |
| --- | --- | --- | --- |
| `InputLayer` | `(None, 224, 224, 3)` | `0` | — |
| `MobileNetV2` (`include_top=False`) | `(None, 7, 7, 1280)` | `2,257,984` | No (frozen) |
| `GlobalAveragePooling2D` | `(None, 1280)` | `0` | — |
| `Dense` (`relu`) | `(None, 1024)` | `1,311,744` | Yes |
| `Dropout`\* | `(None, 1024)` | `0` | — |
| `Dense` (`softmax`) | `(None, 90)` | `92,250` | Yes |

- **Total parameters:** `3,661,978` (`13.97 MB`)
- **Trainable parameters:** `1,403,994` (`5.36 MB`)
- **Non-trainable parameters:** `2,257,984` (`8.61 MB`)

*\*The notebook source defines `Dropout(0.5)`. The committed `MCAR.keras.bz2` file (saved at `2025-04-15@16:05:36`) stored `rate=0, noise_shape=5` from an earlier run using `Dropout(0, 5)`. Both `evaluate.py` and `backend/main.py` automatically normalize `"noise_shape": 5` → `null` in the extracted local `MCAR.keras` copy so it loads cleanly in Keras 3.16+ without altering the tracked archive.*

---

## Training & Evaluation Results

### Notebook Training Hyperparameters

| Setting | Value |
| --- | --- |
| Optimizer | `Adam(learning_rate=0.001)` |
| Loss Function | `categorical_crossentropy` |
| Metric | `accuracy` |
| Batch Size | `64` |
| Epochs | `20` |
| `steps_per_epoch` | `4860 // 64 = 75` |
| `validation_steps` | `540 // 64 = 8` |
| Hardware | Google Colab Tesla T4 GPU |

### Training Curves (from Notebook Cell 9)

![Training and Validation Accuracy and Loss](docs/images/training_curves.png)

### Evaluation Summary on Saved `MCAR.keras.bz2` (`evaluate.py`, `shuffle=False`, `n=540`)

| Metric | Value |
| --- | --- |
| **Top-1 Validation Accuracy** | **`84.44%`** (`456 / 540`) |
| **Top-5 Validation Accuracy** | **`95.56%`** (`516 / 540`) |
| **Validation Loss** | **`0.7526`** |
| **Macro Precision / Recall / F1** | **`0.8721` / `0.8444` / `0.8403`** |
| **Weighted Precision / Recall / F1** | **`0.8721` / `0.8444` / `0.8403`** |
| **Classes with 100% Recall (6/6)** | **`42 / 90`** |

*(The notebook Cell 10 output recorded `87.22%` accuracy / `0.5344` loss in a separate Colab run; see [Known Limitations & Technical Notes](#known-limitations--technical-notes) below.)*

---

## Confusion Matrix & Classification Report

### Full 90-Class Confusion Matrix (`n=540`)

![90-Class Confusion Matrix](docs/images/confusion_matrix.png)

### Error Analysis: Lowest-Recall Classes & Most Frequent Confusion Pairs

![Error Analysis Chart](docs/images/confusion_matrix_worst_classes.png)

Key takeaways from [docs/metrics_summary.json](docs/metrics_summary.json):
- **42 of 90 classes** achieved a perfect **6/6 (100% recall)** on the validation split (e.g., `bear`, `butterfly`, `elephant`, `flamingo`, `goldfish`, `kangaroo`, `koala`, `leopard`, `panda`, `parrot`, `penguin`, `zebra`).
- Most misclassifications happen between visually similar species:
  - `ox → cow` (3 errors)
  - `squid → moth` (3 errors)
  - `cow → dog` (2 errors)
  - `donkey → horse` (2 errors)
  - `okapi → horse` (2 errors)
  - `pelecaniformes → crow` (2 errors)
  - `rat → mouse` (2 errors)
  - `whale → shark` (2 errors)

### Full Classification Report

See the full 90-class precision, recall, F1-score, and support table in **[docs/classification_report.txt](docs/classification_report.txt)** (generated directly by `evaluate.py` using `sklearn.metrics.classification_report`).

---

## Installation & Setup

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** and **npm** (for the React + Vite frontend)

### 1. Clone the repository

```bash
git clone https://github.com/Shasvat-pandey/Multi_Class_Animal_Classification.git
cd Multi_Class_Animal_Classification
```

### 2. Set up the Python virtual environment & install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Install the React frontend dependencies

```bash
cd frontend
npm install
cd ..
```

*(You do **not** need to extract `MCAR.keras.bz2` manually — both `backend/main.py` and `evaluate.py` automatically decompress it to `MCAR.keras` and patch its legacy Keras config on first run.)*

---

## Running the React Web App

### Quick Start (Windows one-click launcher)

```powershell
.\start.ps1
```

This starts both the FastAPI backend (`:8000`) and React frontend (`:5173`), opens the app in your browser, and stops both cleanly when you press **Enter**.

### Manual Start (All platforms)

Open **two terminals** from the project root:

**Terminal 1 — FastAPI Inference Backend (`http://127.0.0.1:8000`):**

```powershell
# Windows (PowerShell)
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`):**

```bash
cd frontend
npm run dev
```

Then open **`http://127.0.0.1:5173`** in your browser, wait for the status pill to turn **`Model Ready`**, and drag-and-drop or browse any animal image (`.jpg`, `.png`, `.webp`, `.bmp`, up to 15 MB) to see the predicted species and Top-5 probability bars.

### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, model name, class count & metrics |
| `GET` | `/api/classes` | Returns all 90 class labels from `class_names.json` |
| `POST` | `/api/predict` | Accepts `multipart/form-data` (`file`) and returns `{ predicted_class, confidence, top5, image_size, inference_ms }` |

Interactive Swagger docs are automatically available at `http://127.0.0.1:8000/docs`.

---

## Running Evaluation & Standalone Inference

### Regenerate Confusion Matrix & Classification Report

```powershell
# Uses kagglehub to fetch/locate the dataset automatically
.\.venv\Scripts\python.exe evaluate.py

# Or pass a local path directly
.\.venv\Scripts\python.exe evaluate.py --dataset-path path/to/animals/animals
```

Outputs saved to:
- `docs/classification_report.txt`
- `docs/metrics_summary.json`
- `docs/images/confusion_matrix.png`
- `docs/images/confusion_matrix_worst_classes.png`

### Standalone Python Inference

```python
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

with open("class_names.json", "r", encoding="utf-8") as f:
    class_names = json.load(f)

model = load_model("MCAR.keras", compile=False)

img = image.load_img("path/to/animal.jpg", target_size=(224, 224))
arr = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)

probs = model.predict(arr, verbose=0)[0]
top_idx = int(np.argmax(probs))
print(f"Predicted: {class_names[top_idx]} ({probs[top_idx] * 100:.2f}%)")
```

---

## Known Limitations & Technical Notes

1. **Saved model vs. notebook run:** The committed `MCAR.keras.bz2` archive (`2025-04-15@16:05:36`) was saved with `Dropout(0, 5)` (`rate=0, noise_shape=5`) and scores **84.44% Top-1 / 95.56% Top-5** on the current Kaggle v5 validation split (`shuffle=False`), whereas the notebook's final Cell 10 output recorded **87.22%** (`loss: 0.5344`). `backend/main.py` and `evaluate.py` transparently patch `"noise_shape": 5` → `null` inside the local extracted `MCAR.keras` copy for Keras 3.16+ compatibility without altering `MCAR.keras.bz2`.
2. **Even-epoch step truncation:** In the original training cell, `4860 % 64 = 60` and `steps_per_epoch=75` was hardcoded, so odd epochs ran full passes (~40–86 s) while even epochs exited after a single batch (~3–6 s). Effectively, the model completed ~10 full passes rather than 20.
3. **No data augmentation:** Despite the comment in the notebook, `ImageDataGenerator` only applied `rescale=1./255` (no flips, rotations, shifts, or zoom).
4. **Input scaling vs. MobileNetV2 default:** Images are normalized to `[0, 1]` (`/ 255.0`) rather than MobileNetV2's standard `[-1, 1]` (`mobilenet_v2.preprocess_input`). Keep `/ 255.0` when serving the existing `MCAR.keras` weights.
5. **Next-step improvements:** Retrain with `Dropout(0.5)`, data augmentation, `mobilenet_v2.preprocess_input`, proper epoch stepping (`steps_per_epoch` omitted), and optional fine-tuning of the top MobileNetV2 blocks.

---

## License

This project is licensed under the **[MIT License](LICENSE)**.

---

## Author

**Shasvat Pandey** — [GitHub](https://github.com/Shasvat-pandey)
