# Multi-Class Animal Classification

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Architecture](https://img.shields.io/badge/Model-MobileNetV2-4285F4)
![Classes](https://img.shields.io/badge/Classes-90%20Animals-2EA44F)
![Val Accuracy](https://img.shields.io/badge/Val%20Accuracy-87.22%25-brightgreen)

A deep learning image classification project that identifies **90 different animal species** using **transfer learning with MobileNetV2** in TensorFlow/Keras. Trained on a Google Colab **T4 GPU**, the saved model (`MCAR.keras.bz2`) achieves **87.22% validation accuracy** across 540 validation images.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration & Results](#training-configuration--results)
- [Sample Prediction](#sample-prediction)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Known Limitations & Technical Notes](#known-limitations--technical-notes)
- [Planned Enhancements](#planned-enhancements)

---

## Project Highlights

| Property | Value |
| --- | --- |
| **Task** | Multi-class image classification |
| **Backbone** | MobileNetV2 (pretrained on ImageNet, frozen) |
| **Classes** | 90 animal species |
| **Dataset Size** | 5,400 images (60 per class) |
| **Train / Validation Split** | 4,860 (90%) / 540 (10%) |
| **Input Resolution** | 224 × 224 × 3 (RGB, rescaled to `[0, 1]`) |
| **Validation Accuracy** | **87.22%** (471 / 540 correct) |
| **Validation Loss** | **0.5344** |
| **Hardware** | Google Colab Tesla T4 GPU |
| **Saved Model** | `MCAR.keras.bz2` (~24.5 MB compressed) |

---

## Repository Structure

```text
Multi_Class_Animal_Classification/
├── MCAR.keras.bz2                           # Trained Keras model (bzip2 compressed)
├── Multi_Class_Animal_Classification.ipynb  # Training, evaluation & inference notebook
├── docs/
│   └── images/
│       ├── sample_dataset_grid.png          # Sample images from 25 classes
│       ├── training_curves.png              # Training vs. validation accuracy & loss
│       └── prediction_cat_notebook.png      # Sample inference output
├── .gitignore
└── README.md
```

---

## Dataset

This project uses the **[Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals)** from Kaggle (`iamsouravbanerjee/animal-image-dataset-90-different-animals`), downloaded automatically in the notebook via `kagglehub`.

- **Total images:** `5,400` (`60` images per class)
- **Training split:** `4,860` images (`90%`, `54` per class)
- **Validation split:** `540` images (`10%`, `6` per class)
- **Image dimensions:** Varied raw resolutions and aspect ratios (e.g., `(147, 343, 3)` up to `(3072, 3072, 3)`), resized to **`224 × 224 × 3`**
- **Normalization:** Pixel values scaled with `ImageDataGenerator(rescale=1./255, validation_split=0.1)` (no geometric/color augmentation is currently applied)

### Sample Images

Below are sample images from the first 25 classes loaded in the notebook along with their original shapes:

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
    D --> E["Dropout (0.5)"]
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
| `Dropout` (`rate=0.5`) | `(None, 1024)` | `0` | — |
| `Dense` (`softmax`) | `(None, 90)` | `92,250` | Yes |

- **Total parameters:** `3,661,978` (`13.97 MB`)
- **Trainable parameters:** `1,403,994` (`5.36 MB`)
- **Non-trainable parameters:** `2,257,984` (`8.61 MB`)

---

## Training Configuration & Results

### Hyperparameters

| Setting | Value |
| --- | --- |
| Optimizer | `Adam(learning_rate=0.001)` |
| Loss Function | `categorical_crossentropy` |
| Evaluation Metric | `accuracy` |
| Batch Size | `64` |
| Epochs | `20` |
| `steps_per_epoch` | `4860 // 64 = 75` |
| `validation_steps` | `540 // 64 = 8` |

### Key Metrics

| Milestone | Train Accuracy | Train Loss | Val Accuracy | Val Loss |
| --- | --- | --- | --- | --- |
| Epoch 1 | `32.75%` | `3.1517` | `77.34%` | `0.8233` |
| Epoch 12 *(lowest val loss)* | `100.00%`* | `0.1137` | `86.33%` | **`0.4761`** |
| Epoch 19 *(best val accuracy in fit)* | `98.28%` | `0.0587` | **`87.30%`** | `0.5134` |
| Epoch 20 *(final epoch)* | `98.44%` | `0.0402` | `86.91%` | `0.5383` |
| **Full `model.evaluate` (540 images / 9 batches)** | — | — | **`87.22%`** | **`0.5344`** |

*\*See [Known Limitations & Technical Notes](#known-limitations--technical-notes) for why even-numbered epochs behave differently from odd-numbered epochs.*

### Training & Validation Curves

![Training and Validation Accuracy and Loss](docs/images/training_curves.png)

Training accuracy quickly rises to ~98–100% (loss ~0.04), while validation accuracy plateaus around **85–87.3%** (loss ~0.48–0.57), indicating **overfitting** after roughly Epoch 7–8.

---

## Sample Prediction

Output from the notebook's `predict_animal()` helper on a test image (`cat/68a2e3af59.jpg`):

![Cat Prediction Output](docs/images/prediction_cat_notebook.png)

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shasvat-pandey/Multi_Class_Animal_Classification.git
cd Multi_Class_Animal_Classification
```

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install tensorflow numpy pillow matplotlib scikit-learn kagglehub
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install tensorflow numpy pillow matplotlib scikit-learn kagglehub
```

### 3. Extract the pretrained model (`MCAR.keras.bz2`)

```python
import bz2, shutil

with bz2.open("MCAR.keras.bz2", "rb") as src, open("MCAR.keras", "wb") as dst:
    shutil.copyfileobj(src, dst)
print("Extracted MCAR.keras")
```

### 4. (Optional) Configure Kaggle to re-download the dataset

The notebook downloads the dataset using `kagglehub`. If Kaggle prompts for credentials, create an API token from **Kaggle → Account → Settings → Create New Token** and place `kaggle.json` in:

- **Windows:** `%USERPROFILE%\.kaggle\kaggle.json`
- **macOS / Linux:** `~/.kaggle/kaggle.json`

---

## Usage

### Run the Notebook

Open `Multi_Class_Animal_Classification.ipynb` in **Google Colab** (recommended, with a T4 GPU) or **Jupyter Notebook**, then run the cells in order.

> **Note:** In Cell 0, remove the stray leading space before `import kagglehub` if you encounter an `IndentationError`.

### Run Standalone Inference on an Image

Because `MCAR.keras` was trained with `rescale=1./255`, inputs must be resized to `224 × 224` and divided by `255.0`:

```python
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

CLASS_NAMES = [
    'antelope', 'badger', 'bat', 'bear', 'bee', 'beetle', 'bison', 'boar',
    'butterfly', 'cat', 'caterpillar', 'chimpanzee', 'cockroach', 'cow',
    'coyote', 'crab', 'crow', 'deer', 'dog', 'dolphin', 'donkey', 'dragonfly',
    'duck', 'eagle', 'elephant', 'flamingo', 'fly', 'fox', 'goat', 'goldfish',
    'goose', 'gorilla', 'grasshopper', 'hamster', 'hare', 'hedgehog',
    'hippopotamus', 'hornbill', 'horse', 'hummingbird', 'hyena', 'jellyfish',
    'kangaroo', 'koala', 'ladybugs', 'leopard', 'lion', 'lizard', 'lobster',
    'mosquito', 'moth', 'mouse', 'octopus', 'okapi', 'orangutan', 'otter',
    'owl', 'ox', 'oyster', 'panda', 'parrot', 'pelecaniformes', 'penguin',
    'pig', 'pigeon', 'porcupine', 'possum', 'raccoon', 'rat', 'reindeer',
    'rhinoceros', 'sandpiper', 'seahorse', 'seal', 'shark', 'sheep', 'snake',
    'sparrow', 'squid', 'squirrel', 'starfish', 'swan', 'tiger', 'turkey',
    'turtle', 'whale', 'wolf', 'wombat', 'woodpecker', 'zebra'
]

model = load_model("MCAR.keras")

img = image.load_img("path/to/animal.jpg", target_size=(224, 224))
img_array = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)

probs = model.predict(img_array)[0]
top_idx = int(np.argmax(probs))
print(f"Predicted: {CLASS_NAMES[top_idx]} ({probs[top_idx] * 100:.2f}%)")
```

---

## Known Limitations & Technical Notes

These are documented observations from reviewing the original notebook implementation:

1. **Even-epoch step truncation:** Because `4860 % 64 = 60` and `steps_per_epoch=75` was hardcoded, odd epochs ran full passes (~40–86 s) while even epochs hit the end of the iterator and finished in 3–6 s on a single batch (giving exact multiples of `1/64` for training accuracy). Effectively, the model trained for ~10 full passes over the dataset instead of 20.
2. **No data augmentation:** Despite the comment in Cell 5, `ImageDataGenerator` only performs `rescale=1./255` with no flips, rotations, shifts, or zooms.
3. **Input scaling vs. MobileNetV2 default:** Images are normalized to `[0, 1]` (`rescale=1./255`) rather than MobileNetV2's standard `[-1, 1]` (`mobilenet_v2.preprocess_input`). Any inference script using the existing `MCAR.keras` must stick to `/ 255.0`.
4. **Label mapping not bundled:** `predict_animal()` relies on the in-memory `class_names` variable rather than loading a saved `class_names.json` file.
5. **Minor notebook issues:** Leading space before `import kagglehub` in Cell 0, unused `classification_report` import in Cell 1, `histroy` variable typo in Cells 8–9, and `Number of classes: {90}` printed as a Python set in Cell 3.

---

## Planned Enhancements

- [ ] Export `class_names.json` alongside the model
- [ ] Add a full 90-class **classification report** and **confusion matrix** (with `shuffle=False` on the validation generator)
- [ ] Build a **React + Vite** image upload web interface backed by a minimal **FastAPI** inference API
- [ ] Add real prediction screenshots from the web UI
- [ ] Experiment with data augmentation, `mobilenet_v2.preprocess_input`, and fine-tuning top MobileNetV2 layers to reduce overfitting

---

## Author

**Shasvat Pandey** — [GitHub](https://github.com/Shasvat-pandey)
