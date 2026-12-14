"""
palm_layout.py - first version

Research question
    Does binarising a manuscript image BEFORE layout segmentation help,
    and does the result transfer to West African Ajami/Arabic manuscripts?

Pipeline
    1. preprocess : grayscale -> resize -> background correction -> binarisation
                    (one cached copy of every image per "variant")
    2. train      : same small U-Net, same settings, one run per variant
    3. eval       : per-class IoU on a split (test, or your own west_african set)
    4. compare    : one table with all variants side by side

Variants (the experiment)
    raw      grayscale only (baseline, no preprocessing)
    bgcorr   background-corrected grayscale (separates the effect of background
             removal from the effect of binarisation)
    niblack  bgcorr + Niblack local threshold
    sauvola  bgcorr + Sauvola local threshold
    howe     bgcorr + simplified Howe-style global threshold (see bin_howe_like)

Expected data layout (you must build the masks, see README notes in the chat)
    data/<split>/images/<name>.jpg
    data/<split>/masks/<name>.png     (pixel value = class id, 0 = background)
    splits: train, val, test, west_african

Usage
    python palm_layout.py preprocess --data data --cache cache --splits train val test west_african
    python palm_layout.py train --variant sauvola --cache cache --runs runs
    python palm_layout.py eval  --variant sauvola --cache cache --runs runs --split test
    python palm_layout.py eval  --variant sauvola --cache cache --runs runs --split west_african
    python palm_layout.py compare --runs runs --split test
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.filters import threshold_niblack, threshold_sauvola
from torch.utils.data import DataLoader, Dataset

VARIANTS = ["raw", "bgcorr", "niblack", "sauvola", "howe"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# 1. Preprocessing
# --------------------------------------------------------------------------
def estimate_background(gray, k):
    """Estimate the page background and divide it out.

    A morphological closing with a large kernel removes dark structures
    thinner than the kernel (the ink), so what is left is the background
    (stains, uneven lighting). Dividing by it flattens the illumination.
    k must be larger than the ink stroke width.
    """
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 6)
    out = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def bin_niblack(g, window, k):
    """Niblack: T = mean - k*std over a local window (skimage convention)."""
    t = threshold_niblack(g, window_size=window, k=k)
    return ((g > t) * 255).astype(np.uint8)


def bin_sauvola(g, window, k):
    """Sauvola: T = mean * (1 + k*(std/R - 1)); stable on blank background."""
    t = threshold_sauvola(g, window_size=window, k=k)
    return ((g > t) * 255).astype(np.uint8)


def bin_howe_like(g, n_thresholds=40):
    """SIMPLIFIED, Howe-inspired global threshold. NOT the full method.

    Howe (2013) minimises an energy that uses Laplacian edge strength, solved
    with a graph cut. Here we keep only the core idea: pick the global
    threshold whose black/white boundary lies on the strongest Laplacian
    edges. Replace with a full implementation if time allows.
    """
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F))
    kernel = np.ones((3, 3), np.uint8)
    best_t, best_score = float(np.median(g)), -1.0
    for t in np.unique(np.percentile(g, np.linspace(2, 60, n_thresholds))):
        b = (g > t).astype(np.uint8)
        boundary = cv2.morphologyEx(b, cv2.MORPH_GRADIENT, kernel) > 0
        if boundary.sum() < 100:
            continue
        score = float(lap[boundary].mean())
        if score > best_score:
            best_t, best_score = float(t), score
    return ((g > best_t) * 255).astype(np.uint8)


def apply_variant(gray, bgc, variant, a):
    if variant == "raw":
        return gray
    if variant == "bgcorr":
        return bgc
    if variant == "niblack":
        return bin_niblack(bgc, a.win, a.k)
    if variant == "sauvola":
        return bin_sauvola(bgc, a.win, a.k)
    if variant == "howe":
        return bin_howe_like(bgc)
    raise ValueError(variant)


def list_pairs(split_dir):
    imgs = sorted(p for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    for p in imgs:
        m = split_dir / "masks" / (p.stem + ".png")
        if not m.exists():
            print(f"[skip] no mask for {p.name}")
            continue
        yield p, m


def cmd_preprocess(a):
    data, cache = Path(a.data), Path(a.cache)
    assert a.height % 16 == 0 and a.width % 16 == 0, "height and width must be multiples of 16"
    assert a.win % 2 == 1 and a.bg_kernel % 2 == 1, "win and bg_kernel must be odd"
    meta_p = cache / "meta.json"
    max_cls = json.loads(meta_p.read_text())["num_classes"] - 1 if meta_p.exists() else 0

    for split in a.splits:
        count = 0
        for img_p, msk_p in list_pairs(data / split):
            gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
            msk = cv2.imread(str(msk_p), cv2.IMREAD_UNCHANGED)
            if gray is None or msk is None:
                print(f"[skip] unreadable: {img_p.name}")
                continue
            if msk.ndim == 3:
                msk = msk[..., 0]
            gray = cv2.resize(gray, (a.width, a.height), interpolation=cv2.INTER_AREA)
            msk = cv2.resize(msk, (a.width, a.height), interpolation=cv2.INTER_NEAREST)
            bgc = estimate_background(gray, a.bg_kernel)

            for v in a.variants:
                out_dir = cache / v / split
                out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_dir / f"{img_p.stem}.png"), apply_variant(gray, bgc, v, a))
            mdir = cache / "masks" / split
            mdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mdir / f"{img_p.stem}.png"), msk)
            max_cls = max(max_cls, int(msk.max()))
            count += 1
        print(f"[preprocess] {split}: {count} images")

    meta = {"num_classes": max_cls + 1, "height": a.height, "width": a.width,
            "win": a.win, "k": a.k, "bg_kernel": a.bg_kernel}
    cache.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=2))
    print(f"[preprocess] num_classes = {max_cls + 1} (saved to {meta_p})")


# --------------------------------------------------------------------------
# 2. Data and model
# --------------------------------------------------------------------------
class SegSet(Dataset):
    def __init__(self, cache, variant, split):
        self.img_dir = Path(cache) / variant / split
        self.msk_dir = Path(cache) / "masks" / split
        self.names = sorted(p.name for p in self.img_dir.glob("*.png"))
        if not self.names:
            raise FileNotFoundError(f"No cached images in {self.img_dir}. Run preprocess first.")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        x = cv2.imread(str(self.img_dir / n), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        y = cv2.imread(str(self.msk_dir / n), cv2.IMREAD_UNCHANGED).astype(np.int64)
        return torch.from_numpy(x)[None], torch.from_numpy(y), n


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Small U-Net: 4 down steps, 4 up steps, skip connections."""

    def __init__(self, in_ch, n_cls, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([conv_block(in_ch, c[0]), conv_block(c[0], c[1]),
                                  conv_block(c[1], c[2]), conv_block(c[2], c[3])])
        self.mid = conv_block(c[3], c[4])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(3, -1, -1)])
        self.dec = nn.ModuleList([conv_block(c[i] * 2, c[i]) for i in range(3, -1, -1)])
        self.head = nn.Conv2d(c[0], n_cls, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([s, up(x)], dim=1))
        return self.head(x)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights(cache, n):
    """Weight rare classes more (1/sqrt(frequency)). Same for every variant."""
    cnt = np.zeros(n)
    for p in (Path(cache) / "masks" / "train").glob("*.png"):
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        cnt += np.bincount(m.ravel(), minlength=n)[:n]
    freq = cnt / max(cnt.sum(), 1)
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-6)), 1.0)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# --------------------------------------------------------------------------
# 3. Metrics
# --------------------------------------------------------------------------
def confusion(pred, gt, n):
    idx = gt.reshape(-1) * n + pred.reshape(-1)
    return torch.bincount(idx, minlength=n * n).reshape(n, n).cpu().numpy().astype(np.float64)


def iou_from_conf(conf):
    """IoU per class = TP / (TP + FP + FN). NaN if the class is absent everywhere."""
    tp = np.diag(conf)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    denom = tp + fp + fn
    return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)


@torch.no_grad()
def run_eval(model, loader, n, dev, keep_preds=False):
    model.eval()
    total = np.zeros((n, n))
    per_image, preds = [], {}
    for x, y, names in loader:
        x, y = x.to(dev), y.to(dev)
        p = model(x).argmax(1)
        for i, name in enumerate(names):
            c = confusion(p[i], y[i], n)
            total += c
            per_image.append((name, float(np.nanmean(iou_from_conf(c)))))
            if keep_preds:
                preds[name] = p[i].cpu().numpy().astype(np.uint8)
    return total, per_image, preds


# --------------------------------------------------------------------------
# 4. Commands: train / eval / compare
# --------------------------------------------------------------------------
def cmd_train(a):
    seed_all(a.seed)
    cache = Path(a.cache)
    n = json.loads((cache / "meta.json").read_text())["num_classes"]
    dev = pick_device()
    run_dir = Path(a.runs) / a.variant
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if k != "fn"}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_dl = DataLoader(SegSet(cache, a.variant, "train"), batch_size=a.bs, shuffle=True)
    val_dl = DataLoader(SegSet(cache, a.variant, "val"), batch_size=a.bs)
    model = UNet(1, n, a.base).to(dev)
    w = None if a.no_weights else class_weights(cache, n).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    best, log = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        run_loss = 0.0
        for x, y, _ in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.size(0)
        run_loss /= len(train_dl.dataset)
        conf, _, _ = run_eval(model, val_dl, n, dev)
        miou = float(np.nanmean(iou_from_conf(conf)))
        log.append({"epoch": ep, "train_loss": run_loss, "val_miou": miou})
        print(f"[{a.variant}] epoch {ep:3d}/{a.epochs}  loss {run_loss:.4f}  val mIoU {miou:.4f}")
        if miou > best:
            best = miou
            torch.save({"model": model.state_dict(), "num_classes": n, "base": a.base}, run_dir / "best.pt")

    with open(run_dir / "train_log.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_miou"])
        wr.writeheader()
        wr.writerows(log)
    print(f"[{a.variant}] best val mIoU {best:.4f} -> {run_dir / 'best.pt'}")


def make_palette(n):
    pal = np.random.RandomState(0).randint(60, 255, (n, 3)).astype(np.uint8)
    pal[0] = 0
    return pal


def cmd_eval(a):
    cache = Path(a.cache)
    run_dir = Path(a.runs) / a.variant
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    n = ckpt["num_classes"]
    dev = pick_device()
    model = UNet(1, n, ckpt["base"]).to(dev)
    model.load_state_dict(ckpt["model"])

    ds = SegSet(cache, a.variant, a.split)
    conf, per_image, preds = run_eval(model, DataLoader(ds, batch_size=a.bs), n, dev, keep_preds=True)
    iou = iou_from_conf(conf)
    miou = float(np.nanmean(iou))
    print(f"[{a.variant}] {a.split}: mIoU {miou:.4f}")
    for c in range(n):
        print(f"    class {c}: IoU {'n/a' if np.isnan(iou[c]) else f'{iou[c]:.4f}'}")

    result = {"variant": a.variant, "split": a.split, "miou": miou, "n_images": len(ds),
              "iou_per_class": [None if np.isnan(v) else float(v) for v in iou]}
    (run_dir / f"{a.split}_iou.json").write_text(json.dumps(result, indent=2))
    with open(run_dir / f"{a.split}_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "mean_iou"])
        wr.writerows(per_image)

    # Save the worst images: raw material for the failure analysis (3-5 cases)
    ranked = sorted((p for p in per_image if not np.isnan(p[1])), key=lambda t: t[1])[:a.n_fail]
    fail_dir = run_dir / f"{a.split}_failures"
    fail_dir.mkdir(exist_ok=True)
    pal = make_palette(n)
    for name, score in ranked:
        gray = cv2.imread(str(ds.img_dir / name), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(ds.msk_dir / name), cv2.IMREAD_UNCHANGED)
        row = np.hstack([cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), pal[gt], pal[preds[name]]])
        cv2.imwrite(str(fail_dir / f"{score:.3f}_{name}"), row)  # input | ground truth | prediction
    print(f"[{a.variant}] worst {len(ranked)} images saved in {fail_dir}")


def cmd_compare(a):
    rows = []
    for p in sorted(Path(a.runs).glob(f"*/{a.split}_iou.json")):
        rows.append(json.loads(p.read_text()))
    if not rows:
        print("No results found. Run eval first.")
        return
    n = len(rows[0]["iou_per_class"])
    head = ["variant", "mIoU"] + [f"IoU c{c}" for c in range(n)]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in sorted(rows, key=lambda r: -r["miou"]):
        cells = [r["variant"], f"{r['miou']:.4f}"]
        cells += ["n/a" if v is None else f"{v:.4f}" for v in r["iou_per_class"]]
        print("| " + " | ".join(cells) + " |")


# --------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preprocess")
    p.add_argument("--data", default="data")
    p.add_argument("--cache", default="cache")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--win", type=int, default=25, help="local window (odd) for Niblack/Sauvola")
    p.add_argument("--k", type=float, default=0.2, help="Niblack/Sauvola k")
    p.add_argument("--bg_kernel", type=int, default=51, help="background estimation kernel (odd)")
    p.set_defaults(fn=cmd_preprocess)

    p = sub.add_parser("train")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--cache", default="cache")
    p.add_argument("--runs", default="runs")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_weights", action="store_true")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--cache", default="cache")
    p.add_argument("--runs", default="runs")
    p.add_argument("--split", default="test")
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--n_fail", type=int, default=5)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("compare")
    p.add_argument("--runs", default="runs")
    p.add_argument("--split", default="test")
    p.set_defaults(fn=cmd_compare)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
