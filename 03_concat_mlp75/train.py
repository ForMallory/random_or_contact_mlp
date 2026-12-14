"""Houston 2013 paired spatial token ablation. Python 3.10+."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.utils.data import DataLoader, Dataset

EXPERIMENT = "03_concat_mlp75"
SIDE = 11
CENTER = SIDE * SIDE // 2
DIM = 64
KEEP = 31


def read_array(root, spec):
    # Relative path plus optional MATLAB variable, e.g. Houston.mat:HSI
    filename, _, key = spec.partition(":")
    path = root / filename
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    arrays = {k: v for k, v in loadmat(path).items()
              if not k.startswith("__") and v.size > 1}
    if not key and len(arrays) == 1:
        return next(iter(arrays.values()))
    if key not in arrays:
        raise ValueError(f"{path}: specify file.mat:KEY from {list(arrays)}")
    return arrays[key]


def prepare_image(image, mask):
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or image.shape[:2] != mask.shape:
        raise ValueError(f"Expected H,W,C aligned with {mask.shape}, got {image.shape}")
    image = image.astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError("Input contains NaN/Inf")
    samples = image[mask]
    image -= samples.mean(axis=0)
    image /= samples.std(axis=0).clip(min=1e-6)
    r = SIDE // 2
    return np.pad(image, ((r, r), (r, r), (0, 0)), mode="reflect")


class Patches(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.xy = np.argwhere(labels > 0)
        self.y = labels[labels > 0].astype(np.int64) - 1

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        row, col = self.xy[i]
        h, l = [torch.from_numpy(x[row:row+SIDE, col:col+SIDE].transpose(2, 0, 1))
                for x in self.images]
        return h, l, self.y[i]


def data(args):
    train, test = [read_array(args.root, s).squeeze() for s in (args.train, args.test)]
    if train.ndim != 2 or train.shape != test.shape:
        raise ValueError("Provide two aligned H x W label maps")
    for y in (train, test):
        if not np.isfinite(y).all() or (y < 0).any() or (y != np.floor(y)).any():
            raise ValueError("Expected integer labels, 0 for background")
    if ((train > 0) & (test > 0)).any():
        raise ValueError("Overlapping train/test centers")
    classes = np.unique(train[train > 0])
    if (not len(classes) or not np.array_equal(classes, np.arange(1, len(classes)+1))
            or not (test > 0).any() or test.max() > len(classes)):
        raise ValueError("Train must contain classes 1..C, test must use known classes")
    images = [prepare_image(read_array(args.root, s), train > 0)
              for s in (args.hsi, args.lidar)]
    loaders = [DataLoader(Patches(images, y), batch_size=args.batch, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed))
               for y, shuffle in ((train, True), (test, False))]
    return loaders, [x.shape[-1] for x in images], len(classes)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(2 * DIM, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, h, l, rng):
        logits = self.score(torch.cat((h, l), dim=-1)).squeeze(-1)
        ranking = logits.detach().clone()
        ranking[:, CENTER] = torch.inf
        ids = ranking.topk(KEEP, dim=1, sorted=True).indices
        if not self.training:
            return ids, 1.0
        # Straight-through surrogate: forward weights equal 1. Backward uses
        # a soft gate around the detached cutoff, excluding the forced center.
        selected = logits.gather(1, ids)
        cutoff = selected[:, -1:].detach()
        gate = torch.sigmoid(selected[:, 1:] - cutoff)
        weights = torch.cat((torch.ones_like(cutoff), 1 + (gate - gate.detach())), 1)
        return ids, weights.unsqueeze(-1)


def encoder():
    layer = nn.TransformerEncoderLayer(DIM, 4, 128, dropout=0.1,
                                       activation="gelu", batch_first=True)
    return nn.TransformerEncoder(layer, num_layers=2)


class Model(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.stems = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, DIM, 3, padding=1), nn.GELU())
            for c in channels
        ])
        self.pos = nn.Parameter(torch.randn(1, SIDE**2, DIM) * 0.02)
        self.enc_h, self.enc_l = encoder(), encoder()
        self.head = nn.Sequential(nn.LayerNorm(2 * DIM), nn.Linear(2 * DIM, classes))
        self.selector = Selector()

    def forward(self, h, l, rng):
        h, l = [stem(x).flatten(2).transpose(1, 2)
                for stem, x in zip(self.stems, (h, l))]
        # Put the center first and preserve the original position embeddings.
        idx, weight = self.selector(h, l, rng)
        indices = idx.unsqueeze(-1).expand(-1, -1, DIM)
        h = (h + self.pos).gather(1, indices) * weight
        l = (l + self.pos).gather(1, indices) * weight
        fused = torch.cat((self.enc_h(h)[:, 0], self.enc_l(l)[:, 0]), dim=-1)
        return self.head(fused)


def evaluate(model, loader, device, classes, seed):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    cm = np.zeros((classes, classes), dtype=np.int64)
    start = time.perf_counter()
    with torch.inference_mode():
        for h, l, y in loader:
            pred = model(h.to(device), l.to(device), rng).argmax(1).cpu().numpy()
            np.add.at(cm, (y.numpy(), pred), 1)
    elapsed = time.perf_counter() - start
    counts = cm.sum(1)
    acc = cm.diagonal() / counts.clip(min=1)
    oa = cm.trace() / cm.sum()
    pe = (counts / cm.sum()) @ (cm.sum(0) / cm.sum())
    return dict(OA=float(oa), AA=float(acc[counts > 0].mean()),
                Kappa=float((oa - pe)/(1 - pe)) if pe < 1 else None,
                class_accuracy=[float(a) if n else None for a, n in zip(acc, counts)],
                confusion_matrix=cm.tolist(), test_seconds=elapsed)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/kaggle/input/houston2013"))
    for name, default in dict(hsi="HSI.mat", lidar="LiDAR.mat",
                              train="TRLabel.mat", test="TSLabel.mat").items():
        parser.add_argument("--" + name, default=default)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (train, test), channels, classes = data(args)
    model = Model(channels, classes).to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    print(EXPERIMENT, device, channels, classes, len(train.dataset), len(test.dataset))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for h, l, y in train:
            opt.zero_grad(set_to_none=True)
            logits = model(h.to(device), l.to(device), rng)
            loss = nn.functional.cross_entropy(logits, y.to(device))
            loss.backward()
            if args.check:
                assert logits.shape == (len(y), classes) and torch.isfinite(loss)
                for p in model.selector.parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                print("Batch check passed", logits.shape, loss.item())
                return
            opt.step()
            total += loss.detach().item() * len(y)
        history.append(total / len(train.dataset))
        print(f"Epoch {epoch+1}/{args.epochs} loss={history[-1]:.5f}", flush=True)
    # Fixed training budget. Never select a checkpoint on test accuracy.
    metrics = evaluate(model, test, device, classes, args.seed)
    out = args.out / EXPERIMENT / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    metrics.update(experiment=EXPERIMENT, keep=KEEP, args=vars(args), loss=history,
                   channels=channels, classes=classes,
                   parameters=sum(p.numel() for p in model.parameters()))
    torch.save(model.state_dict(), out / "last.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str),
                                      encoding="utf-8")
    print({k: metrics[k] for k in ("OA", "AA", "Kappa", "test_seconds")}, out)


if __name__ == "__main__":
    main()
