"""Draw one class-conditioned SR3 sample.

The loop is the same DDIM steps as SR3.sample. This file does not change
sr3.py. Seed 612 is set before each draw, so the same photo repeats. It is
still a new draw: the scored test PNGs used one seed for the whole test set.
"""

import sys
import time
from pathlib import Path

import torch
from PIL import Image

DATASET = Path(__file__).resolve().parents[1] / "dataset"
sys.path.insert(0, str(DATASET))

from srcnn import ROOT  # noqa: E402
from sr3 import SR3  # noqa: E402
from ucmerced_sr3 import UCMercedTriples  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "sr3_residual.pt"
CROP = 128
SEED = 612

_model = None
_device = None
_triples = None


def center_crop(tensor, crop=CROP):
    height, width = tensor.shape[-2:]
    top = (height - crop) // 2
    left = (width - crop) // 2
    return tensor[..., top:top + crop, left:left + crop]


def save_png(tensor, path):
    """Write one CHW float image in [0, 1]."""
    array = (tensor.detach().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def load_model():
    global _model, _device
    if _model is not None:
        return _model, _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=_device)
    _model = SR3(
        checkpoint["steps"],
        checkpoint["base"],
        checkpoint["num_classes"],
        checkpoint["use_class"],
        residual=bool(checkpoint["residual"]),
    ).to(_device)
    _model.load_state_dict(checkpoint.get("ema_state_dict", checkpoint["model_state_dict"]))
    _model.eval()
    print(f"loaded {CHECKPOINT.name} on {_device}", flush=True)
    return _model, _device


def test_set():
    global _triples
    if _triples is None:
        _triples = UCMercedTriples(ROOT / "split.json", "test")
    return _triples


def find(relative):
    relative = relative.replace("\\", "/")
    triples = test_set()
    for index, path in enumerate(triples.paths):
        if path.replace("\\", "/") == relative:
            return triples, index
    raise KeyError(relative)


def ddim_frames(model, cond, label, ddim_steps):
    """Photo guess after each step. cond is NCHW in [-1, 1]."""
    ts = torch.linspace(model.steps - 1, 0, ddim_steps).round().long().tolist()
    x = torch.randn_like(cond)
    frames = []
    for k, i in enumerate(ts):
        t = torch.full((cond.size(0),), i, device=cond.device, dtype=torch.long)
        eps = model.net(torch.cat([cond, x], 1), t, label)
        a = model.abar[i]
        a_prev = model.abar[ts[k + 1]] if k + 1 < len(ts) else torch.ones_like(a)
        x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        photo = (cond + 2 * x0).clamp(-1, 1) if model.residual else x0
        frames.append(((photo + 1) / 2).clamp(0, 1)[0].cpu())
    return frames


@torch.no_grad()
def draw(relative, ddim_steps=50):
    """Return frames, the ground-truth crop, seconds, and the device name."""
    model, device = load_model()
    triples, index = find(relative)
    _low, cond, target, label = triples[index]
    cond = center_crop(cond, CROP).unsqueeze(0).to(device)
    target = center_crop(target, CROP)
    label = label.view(1).to(device)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    started = time.perf_counter()
    frames = ddim_frames(model, cond * 2 - 1, label, ddim_steps)
    seconds = time.perf_counter() - started
    return frames, target, seconds, device.type
