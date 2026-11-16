"""Model B: ResNet-18, pretrained on ImageNet, fine-tuned to judge form from the saved video frames."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]  # the colour averages ResNet-18 was trained with
IMAGENET_STD = [0.229, 0.224, 0.225]


def frame_transforms(train: bool) -> v2.Compose:
    """Image → normalised tensor. Training images also get small random changes (augmentation)."""

    augment = [v2.RandomHorizontalFlip(), v2.RandomRotation(10),
               v2.ColorJitter(brightness=0.2, contrast=0.2)] if train else []
    
    return v2.Compose([v2.ToImage(), *augment, v2.ToDtype(torch.float32, scale=True),
                       v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class FrameDataset(Dataset):
    """Saved frames as tensors: a square, padded, normalised image in; label (1 = good form) out."""

    def __init__(self, frames: pd.DataFrame, root: Path, transform: v2.Compose, size: int = 224):
        self.paths = [root / p for p in frames["frame_path"]]
        self.y = torch.tensor(frames["label"].to_numpy(), dtype=torch.float32)
        self.transform, self.size = transform, size

    def __len__(self) -> int:
        
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[i]) as file:
            image = file.convert("RGB")
        
        image = ImageOps.pad(image, (self.size, self.size))  # shrink to fit, black bars, no stretching
        
        return self.transform(image), self.y[i]


class FrameResNet(nn.Module):
    """ResNet-18 with its 1,000-class last layer swapped for one score (a logit: above 0 means good form)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
       
        for parameter in self.net.parameters():
            parameter.requires_grad = False                    # stage 1: freeze everything learned on ImageNet...
        
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)   # ...and add a new last layer, which can learn

    def unfreeze_last_block(self) -> None:
        """Stage 2: let the last residual block (layer4) learn too."""
        
        for parameter in self.net.layer4.parameters():
            parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        return self.net(x).squeeze(1)  # (batch, 1) → (batch,)