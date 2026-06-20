import torch
from torch import nn
from torchvision import models


class StopSignResNet(nn.Module):
    def __init__(
        self,
        n_classes: int = 2,
        freeze_backbone: bool = True,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model = self._load_resnet18(pretrained=pretrained)

        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False

        self.model.fc = nn.Linear(self.model.fc.in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @staticmethod
    def _load_resnet18(pretrained: bool) -> nn.Module:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        return models.resnet18(weights=weights)


def load_model(model_path: str, n_classes: int) -> StopSignResNet:
    model = StopSignResNet(
        n_classes=n_classes,
        freeze_backbone=False,
        pretrained=False,
    )
    state_dict = torch.load(model_path, map_location="cpu")
    model.model.load_state_dict(state_dict)
    model.eval()
    return model
