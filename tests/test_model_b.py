"""Tests for Model B's images and its frozen and unfrozen layers."""

import pandas as pd
import torch
from PIL import Image

from posture.model_b import FrameDataset, FrameResNet, frame_transforms


def trainable(model: torch.nn.Module) -> int:
    """How many weights would change during training."""

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_a_wide_frame_becomes_a_square_image(tmp_path):
    Image.new("RGB", (100, 50), color=(200, 30, 30)).save(tmp_path / "frame.jpg")
    
    frames = pd.DataFrame({"frame_path": ["frame.jpg"], "label": [1]})
    data = FrameDataset(frames, tmp_path, frame_transforms(train=False), size=32)
    x, y = data[0]
    
    assert x.shape == (3, 32, 32)  # 3 colour channels, square, nothing stretched or cut off
    assert y.item() == 1


def test_at_first_only_the_new_last_layer_learns():
    model = FrameResNet(pretrained=False)
    
    assert trainable(model) == 512 + 1  # one weight per ResNet feature, plus a bias
    
    model.eval()
    
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2,)


def test_unfreezing_opens_the_last_block():
    model = FrameResNet(pretrained=False)
    model.unfreeze_last_block()
    
    assert trainable(model) == 8_393_728 + 513  # layer4's weights join the new last layer