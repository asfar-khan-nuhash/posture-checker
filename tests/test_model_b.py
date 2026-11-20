"""Tests for Model B's images and its frozen and unfrozen layers."""

import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2
from torch.utils.data import DataLoader

from posture.model_b import (FrameDataset, 
                             FrameResNet, 
                             crop_to_box, 
                             frame_transforms, 
                             person_boxes,
                             resnet_features
                             )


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
    
    assert trainable(model) == 8_393_728 + 513  # layer 4's weights join the new last layer

def test_a_person_box_surrounds_every_point_and_stays_inside_the_picture():
    points = {f"{c}{i:02d}": [0.5] for i in range(33) for c in "xy"}  # every point in the middle
    points["x11"], points["y11"] = [0.2], [0.3]  # leaves out shoulders
    points["x27"], points["y27"] = [0.7], [1.1]  # leaves out ankes
    box = person_boxes(pd.DataFrame(points)).iloc[0]
    
    assert box.tolist() == [0.2, 0.3, 0.7, 1.0]

def test_cropping_adds_the_margin_but_stays_inside_the_picture():
    image = Image.new("RGB", (100, 100))
    box = [0.0, 0.25, 0.5, 0.75]  # 50 × 50 pixels, touching the left edge
    
    assert crop_to_box(image, box, margin=0).size == (50, 50)
    assert crop_to_box(image, box, margin=0.1).size == (55, 60)  # 5 more pixels per side, but not past the edge

def test_a_cropped_frame_shows_only_the_box(tmp_path):
    image = Image.new("RGB", (100, 50), color=(0, 0, 255))  # a blue background
    image.paste((255, 0, 0), (0, 0, 50, 50))  # a red "person" on the left half
    image.save(tmp_path / "frame.png")  # PNG keeps exact colours; JPG would blur the edge
    
    frames = pd.DataFrame({"frame_path": ["frame.png"], "label": [1],
                           "box_left": [0.0], "box_top": [0.0], "box_right": [0.5], "box_bottom": [1.0]})
    
    plain = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])  # colours 0–1, not normalised
    x, _ = FrameDataset(frames, tmp_path, plain, size=32, crop_margin=0)[0]
    
    assert x[0].min() == 1 and x[2].max() == 0  # all red, no blue left

def test_resnet_features_gives_512_numbers_per_image(tmp_path):
    for name in ("a.png", "b.png"):
        Image.new("RGB", (40, 30), color=(10, 200, 30)).save(tmp_path / name)
    frames = pd.DataFrame({"frame_path": ["a.png", "b.png"], "label": [1, 0]})
    loader = DataLoader(FrameDataset(frames, tmp_path, frame_transforms(train=False), size=64), batch_size=2)
    assert resnet_features(loader, "cpu", pretrained=False).shape == (2, 512)  # random weights: no download