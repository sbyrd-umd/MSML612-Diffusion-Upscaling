# MSML 612 - Step 3 check: one forward + backward pass on a UC Merced batch,
# first with the class embedding on, then the same batch with it off.
# Exits with an error unless the README done-when conditions hold.
import math
import sys

import torch
from torch.utils.data import DataLoader

from srcnn import ROOT
from sr3 import SR3
from ucmerced_sr3 import UCMercedTriples

# Per-image shapes from the Step 1 triple. The loader adds a batch dimension.
EXPECTED_SHAPES = ((3, 64, 64), (3, 256, 256), (3, 256, 256))
NUM_CLASSES = 21


def fail(message):
    print(message, file=sys.stderr)
    raise SystemExit(1)


def noise_prediction(model, cond, label):
    """Predict noise for a fixed input so only the class label can change the result."""
    timestep = torch.zeros(cond.size(0), device=cond.device, dtype=torch.long)
    noisy = torch.zeros_like(cond)
    return model.net(torch.cat([cond, noisy], 1), timestep, label)


torch.manual_seed(612)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = UCMercedTriples(ROOT / "split.json", "train")
if len(data.class_names) != NUM_CLASSES:
    fail(f"expected {NUM_CLASSES} classes, found {len(data.class_names)}")

lr_img, cond, target, label = next(iter(DataLoader(data, batch_size=4, shuffle=False)))
found = (tuple(lr_img.shape[1:]), tuple(cond.shape[1:]), tuple(target.shape[1:]))
if found != EXPECTED_SHAPES:
    fail(f"expected shapes {EXPECTED_SHAPES}, found {found}")

print(len(data.class_names), "classes")
print(
    "lr", tuple(lr_img.shape),
    "| bicubic cond", tuple(cond.shape),
    "| target", tuple(target.shape),
    "| class", label.tolist(),
)

cond = cond.to(device) * 2 - 1
target = target.to(device) * 2 - 1
label = label.to(device)
# A different valid class for every image. The prediction may change only
# when the land-use embedding is actually added.
other = (label + 1) % NUM_CLASSES

for use_class in (True, False):
    model = SR3(200, 32, NUM_CLASSES, use_class).to(device)
    with torch.no_grad():
        original = noise_prediction(model, cond, label)
        relabeled = noise_prediction(model, cond, other)
    label_changes_prediction = not torch.equal(original, relabeled)
    if use_class and not label_changes_prediction:
        fail("class embedding on: changing the label left the noise prediction unchanged")
    if not use_class and label_changes_prediction:
        fail("class embedding off: changing the label changed the noise prediction")

    loss = model.loss(cond, target, label)
    if not math.isfinite(loss.item()):
        fail(f"loss is not finite: {loss.item()}")
    loss.backward()

    grad = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    if not math.isfinite(grad) or grad <= 0:
        fail("backward pass produced no gradients")

    embedding_grad = model.net.cemb.weight.grad
    if use_class and (embedding_grad is None or float(embedding_grad.abs().sum()) <= 0):
        fail("class embedding on: backward pass did not give the embedding a gradient")
    if not use_class and embedding_grad is not None:
        fail("class embedding off: the embedding still received a gradient")
    embedding_has_grad = embedding_grad is not None

    state = "on " if use_class else "off"
    print(
        f"class embedding {state}: loss={loss.item():.4f}, grad sum={grad:.3f}, "
        f"embedding got gradient: {embedding_has_grad}, "
        f"label changes prediction: {label_changes_prediction}"
    )

    # One DDIM sample is enough to confirm sampling returns the condition's shape.
    if use_class:
        sample = model.sample(cond[:1], label[:1], ddim_steps=10)
        if tuple(sample.shape) != tuple(cond[:1].shape):
            fail(
                f"DDIM sample shape {tuple(sample.shape)} != "
                f"condition shape {tuple(cond[:1].shape)}"
            )
        print("DDIM sample shape", tuple(sample.shape))

print("step 3 check passed")
