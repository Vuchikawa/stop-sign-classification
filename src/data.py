import json
import os
import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from pydantic import BaseModel
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import (
    ANNOTATIONS_FILE,
    FOLD_MANIFEST_FILE,
    IMAGE_SIZE,
    N_SPLITS,
    RANDOM_STATE,
    RAW_DIR,
)


class Annotation(BaseModel):
    label: str
    id: str


class Annotations(BaseModel):
    version: str
    type: str
    labels: list[str]
    annotations: dict[str, list[Annotation]]


def download_and_extract_flat(url: str, dest_folder: Path):
    os.makedirs(dest_folder, exist_ok=True)

    response = requests.get(url)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as zip_ref:
        for member in zip_ref.namelist():
            filename = os.path.basename(member)
            if not filename:
                continue
            target_path = os.path.join(dest_folder, filename)
            with zip_ref.open(member) as source, open(target_path, "wb") as target:
                shutil.copyfileobj(source, target)


def reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_annotations() -> Annotations:
    with (RAW_DIR / ANNOTATIONS_FILE).open() as file:
        annotations = Annotations.model_validate(json.load(file))
    return annotations


def load_images_df(annotations: Annotations) -> pd.DataFrame:
    rows = []

    for filename, image_annotations in annotations.annotations.items():
        image_path = RAW_DIR / filename

        for annotation in image_annotations:
            rows.append(
                {
                    "filename": filename,
                    "path": image_path,
                    "label": annotation.label,
                }
            )

    # index = images_df[images_df["filename"] == "60e51cce-96d5-4bb1-b748-299d2a9fc644.jpg"].index[0]
    return pd.DataFrame(rows)


def generate_fold_manifest(images_df: pd.DataFrame):
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    for fold, (_, val_index) in enumerate(skf.split(images_df, images_df["label"])):
        images_df.loc[val_index, "fold"] = fold

        # fold = 0
        # train_df = images_df[images_df["fold"] != fold]
        # val_df = images_df[images_df["fold"] == fold]

    images_df["fold"] = images_df["fold"].astype(int)

    images_df.to_csv(RAW_DIR / FOLD_MANIFEST_FILE, index=True)
    return images_df


def load_fold_manifest():
    return pd.read_csv(RAW_DIR / FOLD_MANIFEST_FILE)


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class StopSignDataset(Dataset):
    """
    A dataset represents a collection of examples.

    It knows:
    - how many images exist;
    - where each image is stored;
    - which label is assigned to each image;
    - how to open the image;
    - how to apply the image transform;
    - how to return an item in the format that the model expects.
    """

    def __init__(
        self,
        images_df: pd.DataFrame,
        label_encoding: dict[str, int] | None = None,
    ) -> None:
        self.images_df = images_df.reset_index(drop=True)
        self.transform = build_transform()

        # Encode each class name as a number.
        if label_encoding is None:
            labels = sorted(self.images_df["label"].unique())
            label_encoding = {label: index for index, label in enumerate(labels)}

        self.label_encoding = label_encoding
        self.index_to_label = {index: label for label, index in label_encoding.items()}

    def __len__(self) -> int:
        return len(self.images_df)

    def __getitem__(self, index: int):
        row = self.images_df.iloc[index]
        image_path = Path(row["path"])
        label = row["label"]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        encoded_label = self.label_encoding[label]

        return image, encoded_label
