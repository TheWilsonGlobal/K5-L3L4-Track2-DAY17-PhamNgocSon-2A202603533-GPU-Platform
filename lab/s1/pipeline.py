from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 2
MEAN = (0.491, 0.482, 0.447)
STD = (0.247, 0.243, 0.262)

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = d[f"y_{split}"].astype(np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.x[i], int(self.y[i])

def _gpu_preprocess(x: torch.Tensor) -> torch.Tensor:
    x = x.float().div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std

def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)

def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

def train_one_epoch(model, opt, loader, device) -> list[float]:
    torch.backends.cudnn.benchmark = True
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    losses = []
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        x = _gpu_preprocess(x)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if step % 20 == 0:
            print(f"  step {step:4d}  loss {np.mean(losses[-20:]):.3f}")
    return losses

def prepare_for_inference(model, device):
    torch.backends.cudnn.benchmark = True
    return model.to(device).eval()

@torch.no_grad()
def infer_step(model, x):
    x = _gpu_preprocess(x)
    with torch.amp.autocast("cuda", enabled=(x.device.type == "cuda")):
        return model(x)
