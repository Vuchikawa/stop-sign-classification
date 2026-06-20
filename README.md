# Stop Sign Classification

PyTorch project for classifying images as `stop` or `not_stop`.

The project uses a ResNet18 model with transfer learning, reads labels from the dataset `_annotations.json` file, creates stratified cross-validation folds and saves the best fold model to `models/model.pt`.

## Project Structure

```text
.
|-- data/
|   `-- raw/                  # Downloaded images and _annotations.json
|-- models/
|   `-- model.pt              # Trained model weights
|-- notebooks/
|   `-- exploratory.ipynb     # Dataset exploration
|-- scripts/
|   |-- train.py              # Training entry point
|   `-- predict.py            # Prediction entry point
|-- src/
|   |-- config.py             # Project settings
|   |-- data.py               # Dataset, transforms, fold manifest
|   |-- model.py              # ResNet18 model
|   |-- train.py              # Training logic
|   `-- predict.py            # Prediction logic
`-- requirements.txt
```

## Setup

Using the system Python, install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Or, using Conda:

```powershell
conda create -n IA python=3.12
conda activate IA
python -m pip install -r requirements.txt
```

## Dataset

Training expects the raw dataset in `data/raw`, including `_annotations.json`. If the dataset is not already present, set `DATA_URL` before running training. The original download URL was omitted because it is related to the Coursera course assignment.

The training script regenerates `data/raw/_fold_manifest.csv` every time it runs, so changes to `N_SPLITS` in `src/config.py` are reflected in the next training run.

## Training

Run training from the project root:

```powershell
python -B scripts\train.py
```

With Conda:

```powershell
conda run -n IA python -B scripts\train.py
```

Training uses the settings from `src/config.py`, including:

- `N_SPLITS`
- `N_EPOCHS`
- `BATCH_SIZE`
- `LEARNING_RATE`
- `EARLY_STOPPING_PATIENCE`
- `EARLY_STOPPING_MIN_DELTA`

For each fold, the model is trained from scratch and evaluated on that fold's validation split. The best fold weights are saved to:

```text
models/model.pt
```

## Prediction

After training, run prediction with an image path:

```powershell
python -B scripts\predict.py data\raw\00225513-2c14-4250-ae63-5b5273be4716.jpg
```

With Conda:

```powershell
conda run -n IA python -B scripts\predict.py data\raw\00225513-2c14-4250-ae63-5b5273be4716.jpg
```

Example output:

```text
Prediction: not_stop
Confidence: 0.7891
```

## Notebook

Open the exploratory notebook to inspect class balance, fold balance, image sizes, and the training transform:

```text
notebooks/exploratory.ipynb
```

## Course Reference

This project is based on the final project from the Coursera course
[Introduction to Computer Vision and Image Processing](https://www.coursera.org/learn/introduction-computer-vision-watson-opencv),
offered by IBM. The reference assignment is Module 6,
[Project Case: Not Quite a Self-Driving Car - Traffic Sign Classification](https://www.coursera.org/learn/introduction-computer-vision-watson-opencv/home/module/6).
