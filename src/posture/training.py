"""Train and score any PyTorch model that gives one score per example (Model A, Model B)."""

import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from posture.evaluation import evaluate


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
                    optimiser: torch.optim.Optimizer, device: torch.device) -> float:
    """One pass over the training data, updating the weights after every batch. Returns the mean loss."""

    model.train()
    
    total, count = 0.0, 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()           # forget the previous batch's gradients
        loss = loss_fn(model(x), y)     # forward pass: predict, then measure how wrong
        loss.backward()                 # backward pass: how each weight affected the loss
        optimiser.step()                # nudge every weight to make the loss smaller
        total += loss.item() * len(y)
        count += len(y)
    
    return total / count


@torch.no_grad()
def evaluate_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
                   device: torch.device) -> tuple[float, np.ndarray]:
    """Mean loss and each example's chance of good form, without learning anything."""

    model.eval()
    
    total, count, probs = 0.0, 0, []
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        scores = model(x)
        total += loss_fn(scores, y).item() * len(y)
        count += len(y)
        probs.append(torch.sigmoid(scores).cpu())
    
    return total / count, torch.cat(probs).numpy()


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                val_frames: pd.DataFrame, checkpoint_path: Path, log_dir: Path, *,
                lr: float, weight_decay: float, max_epochs: int, patience: int,
                device: torch.device, extra: dict | None = None, print_every: int = 5) -> pd.DataFrame:
    """Train with AdamW until the validation loss stops improving, then keep the best epoch's weights.

    val_frames has video_id and label for every validation example, in loader order.
    extra is saved in the checkpoint next to the weights (e.g. how the inputs were scaled).
    A log line prints every print_every epochs; print_every=0 trains silently.
    Returns the history: one row per epoch with both losses and the validation scores.
    """
    
    loss_fn = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    shutil.rmtree(log_dir, ignore_errors=True)  # a re-run replaces its old logs instead of adding to them
    
    writer = SummaryWriter(str(log_dir))
    history, best_loss, best_epoch, waited = [], float("inf"), 0, 0
    
    try:
        for epoch in range(1, max_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimiser, device)
            val_loss, probs = evaluate_epoch(model, val_loader, loss_fn, device)
            scores = evaluate(val_frames.assign(prob=probs))
            
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **scores})
            
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("val/video_f1", scores["video_f1"], epoch)

            if val_loss < best_loss:  # best so far: save it
                best_loss, best_epoch, waited = val_loss, epoch, 0
                
                torch.save({"weights": model.state_dict(), "epoch": epoch, **(extra or {})}, checkpoint_path)
            else:
                waited += 1
            
            if print_every and epoch % print_every == 0:
                print(f"epoch {epoch:3d} | train loss {train_loss:.3f} | val loss {val_loss:.3f}"
                      f" | val video F1 {scores['video_f1']:.3f}")
            
            if waited == patience:
                break
    
    finally:
        writer.close()

    if print_every:
        print(f"Stopped after epoch {epoch}; best epoch {best_epoch} (val loss {best_loss:.3f})")
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["weights"])
    
    return pd.DataFrame(history)