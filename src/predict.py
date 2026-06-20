from pathlib import Path

import torch
from PIL import Image

from src.config import MODEL_PATH
from src.data import build_transform, load_annotations
from src.model import load_model


def load_label_encoding() -> dict[str, int]:
    annotations = load_annotations()
    labels = sorted(annotations.labels)
    return {label: index for index, label in enumerate(labels)}


@torch.no_grad()
def predict_image(
    image_path: Path,
) -> tuple[str, float]:
    label_encoding = load_label_encoding()
    encoded_to_label = {index: label for label, index in label_encoding.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(str(MODEL_PATH), n_classes=len(label_encoding)).to(device)
    transform = build_transform()

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]
    predicted_index = int(probabilities.argmax().item())
    confidence = float(probabilities[predicted_index].item())

    return encoded_to_label[predicted_index], confidence
