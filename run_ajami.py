"""
run_ajami.py - does preprocessing before segmentation help?  (pilot experiment)

Input, written by prepare_ajami.py:
    prepared/images/{raw,bgcorr,niblack,sauvola}/<page>.png
    prepared/masks/<page>.png            0 = background, 1 = text

What it does
    1. Loads every page that has a mask and all four image variants
       (use --exclude page_001 to leave out the cover page).
    2. Resizes pages to --size x --size (images: area interpolation,
       masks: nearest neighbour).
    3. k-fold cross-validation over PAGES. All pages come from ONE manuscript,
       so this measures within-manuscript performance only; it says nothing
       about other manuscripts.
    4. For every fold, trains the SAME small U-Net once per variant. Same
       folds, same seed, same initial weights, same batch order, same random
       augmentation: only the input image differs.
    5. Scores two no-learning baselines so you can see whether the U-Net learned
       anything beyond "text is usually in the middle of the page":
         all_text : predict text everywhere
         prior    : average training mask, thresholded at 0.5
    6. Prints a table and saves per-page scores and overlays.

Usage
    python run_ajami.py --prepared prepared --exclude page_001
    python run_ajami.py --prepared prepared --exclude page_001 --seeds 0 1 2 --epochs 60
    (quick CPU check:  --size 256 --base 8 --epochs 5 --folds 3)
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

VARIANTS = ["raw", "bgcorr", "niblack", "sauvola"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def find_pages(root, exclude):
    pages = []
    for m in sorted((root / "masks").glob("*.png")):
        if m.stem in exclude:
            print(f"[skip] {m.stem} (excluded)")
        elif all((root / "images" / v / m.name).exists() for v in VARIANTS):
            pages.append(m.stem)
        else:
            print(f"[skip] {m.stem}: a variant image is missing")
    return pages


def load_all(root, pages, size):
    """X[variant] has shape (n_pages, size, size) uint8; Y has shape (n_pages, size, size) in {0,1}."""
    X = {v: np.stack([cv2.resize(cv2.imread(str(root / "images" / v / f"{p}.png"), cv2.IMREAD_GRAYSCALE),
                                 (size, size), interpolation=cv2.INTER_AREA) for p in pages])
         for v in VARIANTS}
    Y = np.stack([cv2.resize(cv2.imread(str(root / "masks" / f"{p}.png"), cv2.IMREAD_UNCHANGED),
                             (size, size), interpolation=cv2.INTER_NEAREST) for p in pages])
    return X, (Y > 0).astype(np.uint8)


def warp(x, y, rs):
    """Small random rotation, scale and shift, applied identically to image and mask."""
    h, w = x.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rs.uniform(-3, 3), rs.uniform(0.9, 1.1))
    m[:, 2] += (rs.uniform(-0.05, 0.05) * w, rs.uniform(-0.05, 0.05) * h)
    x = cv2.warpAffine(x, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    y = cv2.warpAffine(y, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return x, y


class Pages(Dataset):
    """The augmentation of sample i at epoch e depends only on (seed, e, i), so every
    variant receives exactly the same geometric transforms."""

    def __init__(self, x, y, augment, seed):
        self.x, self.y, self.augment, self.seed, self.epoch = x, y, augment, seed, 0

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.augment:
            rs = np.random.RandomState((self.seed * 1000003 + self.epoch * 9973 + i) % (2 ** 32 - 1))
            x, y = warp(x, y, rs)
        return torch.from_numpy(x.astype(np.float32) / 255.0)[None], torch.from_numpy(y.astype(np.int64))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Small U-Net: 4 down steps, a bottleneck, 4 up steps with skip connections.
    Input size must be a multiple of 16."""

    def __init__(self, in_ch=1, n_cls=2, base=16):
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
    torch.backends.cudnn.benchmark = False


def train_predict(x_tr, y_tr, x_te, a, seed, fold, dev):
    """Train for a FIXED number of epochs, predict the held-out pages with the final model.
    No checkpoint is selected with the test pages, so the score is not tuned on them."""
    seed_all(seed)
    model = UNet(1, 2, a.base).to(dev)
    ds = Pages(x_tr, y_tr, augment=not a.no_aug, seed=seed * 100 + fold)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(seed * 100 + fold))
    cnt = np.bincount(y_tr.ravel(), minlength=2).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(cnt / cnt.sum(), 1e-6))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=dev))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    for ep in range(1, a.epochs + 1):
        ds.epoch = ep
        model.train()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for img in x_te:
            t = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None].to(dev)
            preds.append(model(t).argmax(1)[0].cpu().numpy().astype(np.uint8))
    return np.stack(preds)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def conf2(pred, gt):
    """[[TN, FP], [FN, TP]] with text = 1."""
    p, g = pred.astype(bool), gt.astype(bool)
    tp = float(np.sum(p & g))
    fp = float(np.sum(p & ~g))
    fn = float(np.sum(~p & g))
    return np.array([[p.size - tp - fp - fn, fp], [fn, tp]])


def scores(c):
    (tn, fp), (fn, tp) = c
    iou_t = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    iou_b = tn / (tn + fp + fn) if tn + fp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {"iou_text": iou_t, "iou_bg": iou_b, "miou": float(np.nanmean([iou_t, iou_b])),
            "precision": prec, "recall": rec, "f1": f1}


def overlay_strip(img, gt, pred):
    """input | ground truth | prediction | errors (green = correct text, red = false text, blue = missed text)."""
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def tint(mask, color):
        out = base.copy()
        out[mask.astype(bool)] = (0.5 * out[mask.astype(bool)] + 0.5 * np.array(color)).astype(np.uint8)
        return out

    err = base.copy() // 2
    err[(pred == 1) & (gt == 1)] = (0, 200, 0)
    err[(pred == 1) & (gt == 0)] = (0, 0, 220)
    err[(pred == 0) & (gt == 1)] = (220, 80, 0)
    return np.hstack([base, tint(gt, (0, 200, 0)), tint(pred, (0, 0, 220)), err])


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default="prepared")
    ap.add_argument("--runs", default="runs_ajami")
    ap.add_argument("--exclude", nargs="*", default=[], help="page names (no extension) to leave out, e.g. page_001")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--size", type=int, default=512, help="pages are resized to size x size (multiple of 16)")
    ap.add_argument("--folds", type=int, default=5, help="use the number of pages for leave-one-page-out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--no_aug", action="store_true")
    a = ap.parse_args()
    assert a.size % 16 == 0, "--size must be a multiple of 16"

    root, out = Path(a.prepared), Path(a.runs)
    pages = find_pages(root, set(a.exclude))
    if len(pages) < 3 or a.folds > len(pages):
        raise SystemExit(f"{len(pages)} usable pages, --folds {a.folds}: need at least 3 pages and folds <= pages.")
    X, Y = load_all(root, pages, a.size)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(pages)} pages, text covers {100 * Y.mean():.1f}% of the pixels, device {dev}")
    print("[note] all pages are from one manuscript: results are within-manuscript only.")

    names = list(a.variants) + ["prior", "all_text"]
    unit_iou = {n: [] for n in names}                  # IoU(text) per (seed, fold): used for paired comparison
    pooled = {n: np.zeros((2, 2)) for n in names}      # confusion summed over every held-out page
    page_rows = []
    for v in a.variants:
        (out / v / "oof").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for seed in a.seeds:
        order = np.random.RandomState(seed).permutation(len(pages))
        for fold, te in enumerate(np.array_split(order, a.folds)):
            te = np.sort(te)
            tr = np.setdiff1d(np.arange(len(pages)), te)
            prior = (Y[tr].mean(0) > 0.5).astype(np.uint8)
            fold_pred = {"prior": np.stack([prior] * len(te)), "all_text": np.ones((len(te),) + Y.shape[1:], np.uint8)}
            for v in a.variants:
                fold_pred[v] = train_predict(X[v][tr], Y[tr], X[v][te], a, seed, fold, dev)
                print(f"[seed {seed} fold {fold}] {v:8s} done  ({time.time() - t0:.0f}s elapsed)")
            for n in names:
                c = sum(conf2(fold_pred[n][k], Y[i]) for k, i in enumerate(te))
                pooled[n] += c
                unit_iou[n].append(scores(c)["iou_text"])
                for k, i in enumerate(te):
                    page_rows.append((n, seed, pages[i], scores(conf2(fold_pred[n][k], Y[i]))["iou_text"]))
                    if n in a.variants and seed == a.seeds[0]:
                        s = page_rows[-1][3]
                        cv2.imwrite(str(out / n / "oof" / f"{s:.3f}_{pages[i]}.png"),
                                    overlay_strip(X[n][i], Y[i], fold_pred[n][k]))

    with open(out / "per_page.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["variant", "seed", "page", "iou_text"])
        wr.writerows(page_rows)

    summary = {}
    print(f"\n{len(pages)} pages, {a.folds}-fold CV over pages, seeds {a.seeds}, {a.epochs} epochs, size {a.size}")
    print("| model | IoU text | IoU bg | mIoU | precision | recall | F1 | IoU text per fold (mean +/- std) | diff vs raw |")
    print("|---|---|---|---|---|---|---|---|---|")
    raw_units = np.array(unit_iou["raw"]) if "raw" in unit_iou and "raw" in a.variants else None
    for n in names:
        s = scores(pooled[n])
        u = np.array(unit_iou[n])
        diff = "-"
        if raw_units is not None and n in a.variants and n != "raw":
            d = u - raw_units
            diff = f"{d.mean():+.4f} (better in {int((d > 0).sum())}/{len(d)})"
        summary[n] = dict(s, unit_iou_text=[float(x) for x in u])
        print(f"| {n} | {s['iou_text']:.4f} | {s['iou_bg']:.4f} | {s['miou']:.4f} | {s['precision']:.4f} | "
              f"{s['recall']:.4f} | {s['f1']:.4f} | {np.nanmean(u):.4f} +/- {np.nanstd(u):.4f} | {diff} |")
    (out / "results.json").write_text(json.dumps({"args": vars(a), "pages": pages, "results": summary}, indent=2))
    print(f"\nSaved: {out}/results.json, {out}/per_page.csv, overlays in {out}/<variant>/oof/ "
          f"(input | ground truth | prediction | errors)")


if __name__ == "__main__":
    main()
