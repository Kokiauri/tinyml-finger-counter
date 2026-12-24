"""Train a small CNN to count fingers (0-5) on 64x64 grayscale images.

Practice run on the Kaggle "fingers" dataset, to have a working model for the
export step (ESP-PPQ -> .espdl) before the board arrives. Later the same script
trains on your own board-camera images.

Run from the repo root, inside `nix develop`:
    python python/train_fingers.py

The big picture (same as micrograd, just with PyTorch doing the work):
    1. data:  images + correct labels
    2. model: a function with many adjustable numbers (weights)
    3. loop:  predict -> measure how wrong (loss) -> loss.backward() computes
              gradients -> optimizer nudges the weights -> repeat
In micrograd you wrote Value, backward() and the update yourself. Here
torch.Tensor is a whole array of Values, autograd does backward() for every
operation automatically, and torch.optim does the update.
"""

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Images are read with Pillow, NOT OpenCV: in this nix environment, importing cv2
# and torch in the same process makes multi-threaded torch hang forever
# (see notes.md). Keep cv2 out of every script that trains or runs torch.

ROOT = Path(__file__).resolve().parent.parent  # repo root, wherever you run this from
DATA = ROOT / "data/external/fingers-counter/datasets/fingers_64x64"
OUT = ROOT / "models/fingers_cnn.pt"

# Hyperparameters: settings we choose (the model learns the weights, not these).
IMG = 64  # input is IMG x IMG grayscale. Must match the preprocessing on the board!
NUM_CLASSES = 6  # 0..5 fingers. Becomes 7 when "no hand" is added with your own data.
BATCH = 64  # images per weight update
EPOCHS = 10  # passes over the whole training set
LR = 1e-3  # learning rate: step size of the optimizer

# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------


def load_split(folder: Path) -> TensorDataset:
    """Load every PNG in folder into memory: images (N, 1, 64, 64) and labels (N,).

    The whole set is only ~74 MB as bytes, so loading it all at once is
    simpler and faster than reading files during training.
    """
    files = sorted(folder.glob("*.png"))  # sorted: same order every run
    if not files:
        raise SystemExit(f"no images in {folder}")
    images = np.empty((len(files), IMG, IMG), dtype=np.uint8)
    labels = np.empty(len(files), dtype=np.int64)
    for i, path in enumerate(files):
        # .convert("L") = grayscale ("luminance"); np.asarray -> 2D array of bytes 0..255
        img = np.asarray(Image.open(path).convert("L"))
        assert img.shape == (IMG, IMG), path
        images[i] = img
        labels[i] = int(path.stem[-2])  # filename "<uuid>_3L.png" -> 3 fingers

    # PyTorch conv layers expect (batch, channels, height, width). Grayscale = 1
    # channel, so add that axis: (N, 64, 64) -> (N, 1, 64, 64).
    x = torch.from_numpy(images).unsqueeze(1)
    y = torch.from_numpy(labels)
    # TensorDataset pairs them up: dataset[i] == (x[i], y[i]).
    return TensorDataset(x, y)


def to_float(x: torch.Tensor) -> torch.Tensor:
    """Bytes 0..255 -> floats 0..1. Neural nets train badly on big input numbers.

    The board must do exactly the same scaling before running the model, or the
    model sees inputs it was never trained on.
    """
    return x.float() / 255.0


# --------------------------------------------------------------------------
# 2. Model
# --------------------------------------------------------------------------


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """conv 3x3 -> batchnorm -> ReLU -> maxpool 2x2. Halves height and width."""
    return nn.Sequential(
        # Conv2d(in_channels, out_channels, kernel_size). padding=1 adds a
        # 1-pixel border so a 3x3 conv keeps the size (64 stays 64).
        # bias=False: the BatchNorm right after has its own shift, so a bias
        # here would be redundant.
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        # BatchNorm rescales each channel to mean 0 / std 1 over the batch,
        # then applies a learned scale and shift. It keeps every layer's
        # outputs in a stable range, which makes training much faster and less
        # sensitive to the learning rate. For export, ESP-PPQ folds it into the
        # conv weights, so it costs nothing on the board.
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class FingerNet(nn.Module):
    """A small CNN. Shapes for one 64x64 image (channels x height x width):

        input            1 x 64 x 64
        conv block       8 x 32 x 32    8 filters, each looks at 3x3 patches;
                                        maxpool keeps the strongest response per 2x2 block
        conv block      16 x 16 x 16
        conv block      32 x  8 x  8
        global avg pool 32 x  1 x  1    one number per filter: "how much of this
                                        pattern is in the image, anywhere"
        linear          NUM_CLASSES     one score (logit) per class

    Why this shape: early layers find edges, later ones combine them into
    "finger-like" parts. Pooling halves the size each time, so later filters
    see a bigger part of the image. Global average pooling (instead of
    flattening 32*8*8 numbers into a big linear layer) keeps the model tiny
    (~6k weights, ~6 KB as int8): good for the ESP32.

    Only standard layers (Conv, BatchNorm, ReLU, MaxPool, GlobalAvgPool,
    Linear) that ESP-DL supports on the ESP32-S3.
    """

    # nn.Module is PyTorch's base class for models, like micrograd's Module.
    # Layers assigned as attributes in __init__ are registered automatically:
    # model.parameters() finds all their weights.
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()  # run nn.Module's own setup first
        # nn.Sequential = run these layers in order.
        self.features = nn.Sequential(
            conv_block(1, 8),
            conv_block(8, 16),
            conv_block(16, 32),
            nn.AdaptiveAvgPool2d(1),  # global average pool -> 32 x 1 x 1
            nn.Flatten(),  # -> 32 numbers per image
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Called when you write model(x). Returns logits (raw scores), not
        probabilities: the loss function applies softmax itself."""
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------
# 3. Training and evaluation
# --------------------------------------------------------------------------


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, np.ndarray]:
    """Accuracy and confusion matrix on a dataset. No learning happens here."""
    # Inference mode. Matters for BatchNorm: in training it normalizes with the
    # current batch's statistics, in eval mode with the averages it learned.
    model.eval()
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    # no_grad: don't record operations for backward(). Faster, less memory.
    with torch.no_grad():
        for x, y in loader:
            pred = model(to_float(x)).argmax(dim=1)  # class with the highest score
            for t, p in zip(y.tolist(), pred.tolist()):
                confusion[t, p] += 1
    accuracy = confusion.trace() / confusion.sum()  # trace = sum of the diagonal = correct
    return accuracy, confusion


def train_one_epoch(model, loader, loss_fn, optimizer) -> float:
    """One pass over the training data. Returns the average loss."""
    model.train()  # training mode (the counterpart of model.eval())
    total_loss, n = 0.0, 0
    for x, y in loader:  # the DataLoader hands out shuffled batches of BATCH images
        x = to_float(x)

        # Data augmentation: mirror a random half of the batch left-right.
        # A mirrored hand still shows the same number of fingers, so this is
        # "free" extra training data and makes the model less picky about
        # which hand / which side.
        flip = torch.rand(x.shape[0]) < 0.5
        x[flip] = x[flip].flip(dims=[3])  # dim 3 = width

        logits = model(x)  # forward pass: (BATCH, NUM_CLASSES) scores
        loss = loss_fn(logits, y)  # softmax + cross-entropy, averaged over the batch

        optimizer.zero_grad()  # clear old gradients (they accumulate, like in micrograd)
        loss.backward()  # autograd: gradient of loss w.r.t. every weight
        optimizer.step()  # update every weight using its gradient

        total_loss += loss.item() * x.shape[0]  # .item(): tensor with one number -> float
        n += x.shape[0]
    return total_loss / n


def main() -> None:
    torch.manual_seed(0)  # same random init + shuffling every run -> comparable results

    print("loading images...")
    train_set = load_split(DATA / "train")
    test_set = load_split(DATA / "test")
    print(f"train {len(train_set)}, test {len(test_set)} images")

    # shuffle=True: new random order every epoch (so batches aren't e.g. all "3 fingers")
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256)

    model = FingerNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params} parameters")

    # CrossEntropyLoss = softmax + -log(probability of the correct class).
    loss_fn = nn.CrossEntropyLoss()
    # Adam: like SGD (w -= lr * grad), but it adapts the step size per weight.
    # Usually works well without tuning, so it's the default choice for small projects.
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        test_acc, _ = evaluate(model, test_loader)
        print(f"epoch {epoch}  loss {loss:.4f}  test acc {test_acc:.3f}  ({time.time() - start:.0f}s)")

    # Confusion matrix: row = true finger count, column = predicted.
    # Everything on the diagonal is correct; off-diagonal shows which counts
    # get mixed up (e.g. 3 vs 4 is a typical one).
    test_acc, confusion = evaluate(model, test_loader)
    print("\nconfusion matrix (rows: true 0-5, cols: predicted 0-5)")
    print(confusion)

    # Save only the weights (state_dict), not the Python object. To load it:
    #     model = FingerNet(); model.load_state_dict(torch.load(path))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT)
    print(f"\nsaved {OUT.relative_to(ROOT)}  (test acc {test_acc:.3f})")
    print("Note: Kaggle images are easy (clean dark background). This number says")
    print("nothing about your demo; only your own held-out board-camera sessions do.")


if __name__ == "__main__":
    main()
