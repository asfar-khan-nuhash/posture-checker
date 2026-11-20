"""Model B: ResNet-18, pretrained on ImageNet, fine-tuned to judge form from the saved video frames."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2
from tqdm.auto import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]  # the colour averages ResNet-18 was trained with
IMAGENET_STD = [0.229, 0.224, 0.225]
BOX_COLUMNS = ["box_left", "box_top", "box_right", "box_bottom"]


def frame_transforms(train: bool) -> v2.Compose:
    """Image -> normalised tensor. Training images also get small random changes (augmentation)."""

    augment = [v2.RandomHorizontalFlip(), v2.RandomRotation(10),
               v2.ColorJitter(brightness=0.2, contrast=0.2)] if train else []
    
    return v2.Compose([v2.ToImage(), *augment, v2.ToDtype(torch.float32, scale=True),
                       v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

def person_boxes(keypoints: pd.DataFrame) -> pd.DataFrame:
    """The smallest box around each frame's 33 points, as fractions of the picture (0 to 1)."""
    
    xs = keypoints[[f"x{i:02d}" for i in range(33)]]
    ys = keypoints[[f"y{i:02d}" for i in range(33)]]
    
    boxes = pd.DataFrame({"box_left": xs.min(axis=1), "box_top": ys.min(axis=1),
                          "box_right": xs.max(axis=1), "box_bottom": ys.max(axis=1)})
    
    return boxes.clip(0, 1)  # points MediaPipe guessed outside the picture are moved to its edge

def crop_to_box(image: Image.Image, box: Sequence[float], margin: float) -> Image.Image:
    """Cut an image down to a box (fractions), widened on every side by margin × the box's longer side."""
    
    width, height = image.size
    left, top, right, bottom = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    extra = margin * max(right - left, bottom - top)
    
    return image.crop((max(left - extra, 0), max(top - extra, 0),
                       min(right + extra, width), min(bottom + extra, height)))

class FrameDataset(Dataset):
    """Saved frames as tensors: a square, padded, normalised image in; label (1 = good form) out.

    With a crop_margin, each frame is first cut down to its person box (E6); None keeps the whole frame (E5).
    """

    def __init__(self, frames: pd.DataFrame, root: Path, transform: v2.Compose, size: int = 224,
                 crop_margin: float | None = None):
        
        self.paths = [root / p for p in frames["frame_path"]]
        self.y = torch.tensor(frames["label"].to_numpy(), dtype=torch.float32)
        self.transform, self.size = transform, size
        self.crop_margin = crop_margin
        self.boxes = frames[BOX_COLUMNS].to_numpy().tolist() if crop_margin is not None else []

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[i]) as file:
            image = file.convert("RGB")
        
        if self.crop_margin is not None:
            image = crop_to_box(image, self.boxes[i], self.crop_margin)  # only the person, plus a margin
        
        image = ImageOps.pad(image, (self.size, self.size))  # shrink to fit, black bars, no stretching
        
        return self.transform(image), self.y[i]

class FrameResNet(nn.Module):
    """ResNet-18 with its 1,000-class last layer swapped for one score (a logit: above 0 means good form)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
       
        for parameter in self.net.parameters():
            parameter.requires_grad = False  # stage 1: freeze everything learned on ImageNet
        
        self.net.fc = nn.Linear(self.net.fc.in_features, 1) # add a new last layer, which can learn

    def unfreeze_last_block(self) -> None:
        """Stage 2: let the last residual block (layer4) learn too."""
        
        for parameter in self.net.layer4.parameters():
            parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        return self.net(x).squeeze(1)  # (batch, 1) → (batch,)

@torch.no_grad()
def resnet_features(loader: DataLoader, device: torch.device, pretrained: bool = True) -> np.ndarray:
    """ResNet-18's 512 ImageNet features for every image in the loader: the numbers Model B's last layer reads."""

    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Identity()  # keep the 512 numbers but skip the 1,000 class layer
    net.eval().to(device)  # eval: batch norm uses ImageNet's stored statistics, not each batch's
    batches = [net(x.to(device)).cpu() for x, _ in tqdm(loader, desc="ResNet features")]
    
    return torch.cat(batches).numpy()