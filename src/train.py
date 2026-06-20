from pathlib import Path

import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.config import (
    ANNOTATIONS_FILE,
    BATCH_SIZE,
    DATA_URL,
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MODEL_PATH,
    N_EPOCHS,
    N_SPLITS,
    RAW_DIR,
)
from src.data import (
    StopSignDataset,
    download_and_extract_flat,
    generate_fold_manifest,
    load_annotations,
    load_images_df,
)
from src.model import StopSignResNet


def prepare_manifest() -> pd.DataFrame:
    if not (RAW_DIR / ANNOTATIONS_FILE).exists():
        if DATA_URL is None:
            raise ValueError(
                "DATA_URL environment variable is required to download data."
            )
        download_and_extract_flat(DATA_URL, RAW_DIR)

    annotations = load_annotations()
    images_df = load_images_df(annotations)
    return generate_fold_manifest(images_df)


def build_label_encoding(images_df: pd.DataFrame) -> dict[str, int]:
    labels = sorted(images_df["label"].unique())
    return {label: index for index, label in enumerate(labels)}


def build_dataloaders(
    images_df: pd.DataFrame,
    fold: int = 0,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    label_encoding = build_label_encoding(images_df)

    train_df = images_df[images_df["fold"] != fold]
    val_df = images_df[images_df["fold"] == fold]

    train_dataset = StopSignDataset(train_df, label_encoding=label_encoding)
    val_dataset = StopSignDataset(val_df, label_encoding=label_encoding)

    # Deliver the data in batches during training.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, val_loader, label_encoding


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(data_loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate the model on the validation set.

    This is used for early stopping and follows a similar flow to
    `train_one_epoch`, but without updating the model weights.
    """
    model.eval()
    total_loss = 0.0
    correct = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        correct += (predictions == labels).sum().item()

    avg_loss = total_loss / len(data_loader.dataset)
    accuracy = correct / len(data_loader.dataset)

    return avg_loss, accuracy


def train_model(
    epochs: int = N_EPOCHS,
    model_path: Path = MODEL_PATH,
    pretrained: bool = True,
) -> StopSignResNet:
    images_df = prepare_manifest()
    label_encoding = build_label_encoding(images_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_overall_loss = float("inf")
    best_overall_accuracy = 0.0
    best_overall_state_dict = None
    best_overall_fold = None
    last_model = None
    fold_results = []

    for fold in range(N_SPLITS):
        print(f"Fold {fold + 1}/{N_SPLITS}")

        train_loader, val_loader, _ = build_dataloaders(images_df, fold=fold)
        model, val_loss, val_accuracy = train_fold(
            train_loader=train_loader,
            val_loader=val_loader,
            n_classes=len(label_encoding),
            epochs=epochs,
            pretrained=pretrained,
            device=device,
        )
        last_model = model
        fold_results.append((val_loss, val_accuracy))

        if val_loss < best_overall_loss:
            best_overall_loss = val_loss
            best_overall_accuracy = val_accuracy
            best_overall_fold = fold
            best_overall_state_dict = {
                name: value.detach().cpu().clone()
                for name, value in model.model.state_dict().items()
            }

    if best_overall_state_dict is None or last_model is None:
        raise RuntimeError("No fold was trained.")

    last_model.model.load_state_dict(best_overall_state_dict)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(last_model.model.state_dict(), model_path)

    print(
        f"Best fold: {best_overall_fold + 1}/{N_SPLITS} "
        f"- val_loss: {best_overall_loss:.4f} "
        f"- val_accuracy: {best_overall_accuracy:.4f}"
    )
    mean_val_loss = sum(loss for loss, _ in fold_results) / len(fold_results)
    mean_val_accuracy = sum(accuracy for _, accuracy in fold_results) / len(
        fold_results
    )
    print(
        f"Cross-validation average "
        f"- val_loss: {mean_val_loss:.4f} "
        f"- val_accuracy: {mean_val_accuracy:.4f}"
    )
    print(f"Model saved to {model_path}")

    return last_model


def train_fold(
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_classes: int,
    epochs: int,
    pretrained: bool,
    device: torch.device,
) -> tuple[StopSignResNet, float, float]:
    model = StopSignResNet(
        n_classes=n_classes,
        freeze_backbone=True,
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        momentum=0.9,
    )

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_state_dict = None
    epochs_without_improvement = 0

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_accuracy = evaluate(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- train_loss: {train_loss:.4f} "
            f"- val_loss: {val_loss:.4f} "
            f"- val_accuracy: {val_accuracy:.4f}"
        )

        improved = val_loss < best_val_loss - EARLY_STOPPING_MIN_DELTA
        if improved:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_state_dict = {
                name: value.detach().cpu().clone()
                for name, value in model.model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    if best_state_dict is not None:
        model.model.load_state_dict(best_state_dict)

    return model, best_val_loss, best_val_accuracy
