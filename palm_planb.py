"""
palm_planb.py - Plan B when Indiscapes2 is not available.

Needs only a SMALL pool of pages that you annotated yourself.
It reuses preprocessing and the U-Net from palm_layout.py (keep both files in
the same folder).

Part 1 (classical, no training): projection-profile text-line segmentation,
        run on raw / bgcorr / niblack / sauvola / howe versions of each page.
Part 2 (small U-Net): same 5 versions, grouped k-fold cross-validation.

Data layout (one pool, no train/val/test folders):
    data/pages/images/<manuscript>__<page>.jpg
    data/pages/masks/<manuscript>__<page>.png     pixel value = class id, 0 = background

Naming matters: everything before "__" is the manuscript id. Pages of the same
manuscript are never split between train and test folds (they look alike, so
mixing them would inflate the scores).

Annotation rule for the projection-profile part: draw EACH text line as its
own region (class --line_class, default 1) with a visible gap between lines.
If you draw one big text block, line IoU is meaningless.

Steps
    python palm_layout.py preprocess --data data --cache cache --splits pages --height 512 --width 1024
    python palm_planb.py pp          --cache cache
    python palm_planb.py pp-sweep    --cache cache
    python palm_planb.py cv          --cache cache --variants raw bgcorr niblack sauvola howe
    python palm_planb.py cv-compare  --runs runs_cv
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import DataLoader, Dataset

from palm_layout import VARIANTS, UNet, iou_from_conf, make_palette, pick_device, run_eval, seed_all

BINARY = {"niblack", "sauvola", "howe"}  # variants that are pure black/white


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
def page_names(cache):
    names = sorted(p.name for p in (Path(cache) / "masks" / "pages").glob("*.png"))
    if not names:
        raise SystemExit("No pages found. Run: python palm_layout.py preprocess "
                         f"--data data --cache {cache} --splits pages")
    return names


def read_gray(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


# --------------------------------------------------------------------------
# Part 1: projection-profile line segmentation
# --------------------------------------------------------------------------
def ink_map(img, variant):
    """Turn an image into an 'amount of ink' map (higher = more ink).

    Binarised variants: ink = black pixels (0 or 1).
    Grayscale variants (raw, bgcorr): ink = how much darker a pixel is than the
    page background level (90th percentile of gray). The profile threshold is
    relative, so the scale does not matter, but stains and uneven lighting do:
    that is exactly what the comparison measures.
    """
    if variant in BINARY:
        return (img < 128).astype(np.float32)
    g = img.astype(np.float32)
    level = np.percentile(g, 90)
    return np.clip(level - g, 0, None) / 255.0


def runs(mask):
    """(start, end) of each stretch of consecutive True values; end exclusive."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def pp_segment(ink, smooth, frac, min_h, col_frac):
    """Projection-profile text-line segmentation (horizontal lines assumed).

    1. Sum the ink along each row -> horizontal profile (one value per row).
    2. Smooth it (gaussian, sigma = smooth rows) so that the dots/diacritics
       of one line do not split it into pieces.
    3. Threshold at  min + frac * (max - min):  rows above = inside a line.
    4. Each run of rows at least min_h tall is one line band.
    5. Inside a band, the line spans the columns where the vertical profile
       exceeds col_frac * its maximum.
    Returns a binary mask (1 = line) and the number of lines found.
    """
    pred = np.zeros(ink.shape, np.uint8)
    prof = gaussian_filter1d(ink.sum(1), smooth)
    lo, hi = float(prof.min()), float(prof.max())
    if hi - lo < 1e-6:
        return pred, 0
    thr = lo + frac * (hi - lo)
    count = 0
    for y0, y1 in runs(prof > thr):
        if y1 - y0 < min_h:
            continue
        col = ink[y0:y1].sum(0)
        if col.max() <= 0:
            continue
        cols = np.where(col > col_frac * col.max())[0]
        pred[y0:y1, cols[0]:cols[-1] + 1] = 1
        count += 1
    return pred, count


def bin_conf(pred, gt):
    """2x2 confusion, rows = ground truth, columns = prediction (same as palm_layout)."""
    tp = float(np.sum(pred & gt))
    fp = float(np.sum(pred & ~gt))
    fn = float(np.sum(~pred & gt))
    tn = float(pred.size) - tp - fp - fn
    return np.array([[tn, fp], [fn, tp]])


def load_variant(cache, variant, line_class):
    d = Path(cache) / variant / "pages"
    m = Path(cache) / "masks" / "pages"
    items = []
    for n in page_names(cache):
        img = read_gray(d / n)
        gt = cv2.imread(str(m / n), cv2.IMREAD_UNCHANGED)
        items.append((n, img, gt == line_class))
    return items


def pp_eval(items, variant, params):
    conf = np.zeros((2, 2))
    rows, preds = [], {}
    for name, img, gt in items:
        pred, n_pred = pp_segment(ink_map(img, variant), **params)
        pred_b = pred.astype(bool)
        c = bin_conf(pred_b, gt)
        conf += c
        denom = c[1, 1] + c[0, 1] + c[1, 0]
        iou = float(c[1, 1] / denom) if denom > 0 else float("nan")
        n_gt = cv2.connectedComponents(gt.astype(np.uint8))[0] - 1
        rows.append((name, iou, n_pred, n_gt))
        preds[name] = pred
    return conf, rows, preds


def pp_params(a):
    return dict(smooth=a.smooth, frac=a.frac, min_h=a.min_h, col_frac=a.col_frac)


def cmd_pp(a):
    out = Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    pal = np.array([[0, 0, 0], [0, 200, 255]], np.uint8)
    summary = []
    for v in a.variants:
        items = load_variant(a.cache, v, a.line_class)
        conf, rows, preds = pp_eval(items, v, pp_params(a))
        iou = iou_from_conf(conf)
        count_err = float(np.mean([abs(r[2] - r[3]) for r in rows]))
        summary.append((v, float(iou[1]), float(iou[0]), count_err))

        vdir = out / v
        vdir.mkdir(exist_ok=True)
        with open(vdir / "pp_per_page.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["page", "line_iou", "lines_found", "lines_in_gt"])
            wr.writerows(rows)
        ranked = sorted((r for r in rows if not np.isnan(r[1])), key=lambda r: r[1])[:a.n_fail]
        imgs = {n: im for n, im, _ in items}
        gts = {n: g for n, _, g in items}
        for name, score, _, _ in ranked:  # input | ground truth | prediction
            strip = np.hstack([cv2.cvtColor(imgs[name], cv2.COLOR_GRAY2BGR),
                               pal[gts[name].astype(np.uint8)], pal[preds[name]]])
            cv2.imwrite(str(vdir / f"{score:.3f}_{name}"), strip)

    (out / "pp_summary.json").write_text(json.dumps(
        {"params": pp_params(a), "results": [
            {"variant": v, "iou_line": i1, "iou_other": i0, "mean_line_count_error": ce}
            for v, i1, i0, ce in summary]}, indent=2))
    print(f"Projection profile, params {pp_params(a)}  ({len(items)} pages)")
    print("| variant | IoU line | IoU other | mean |lines found - lines in GT| |")
    print("|---|---|---|---|")
    for v, i1, i0, ce in sorted(summary, key=lambda t: -t[1]):
        print(f"| {v} | {i1:.4f} | {i0:.4f} | {ce:.2f} |")
    print(f"Worst pages per variant saved under {out}/<variant>/ (input | ground truth | prediction)")


def cmd_sweep(a):
    """Sensitivity of line IoU to the two main parameters, for every variant.

    CAUTION: the 'best' cell is picked on the same pages it is scored on, so it
    is optimistic. Report the grid (sensitivity) and the default-parameter
    result from `pp`, and say that the best cell is tuned on the test pages.
    """
    base = pp_params(a)
    best_rows = []
    for v in a.variants:
        items = load_variant(a.cache, v, a.line_class)
        grid = np.zeros((len(a.smooths), len(a.fracs)))
        for i, s in enumerate(a.smooths):
            for j, fr in enumerate(a.fracs):
                conf, _, _ = pp_eval(items, v, dict(base, smooth=s, frac=fr))
                grid[i, j] = iou_from_conf(conf)[1]
        print(f"\n[{v}] line IoU (rows = smooth sigma, columns = frac)")
        print("| smooth \\ frac | " + " | ".join(f"{x:g}" for x in a.fracs) + " |")
        print("|---|" + "---|" * len(a.fracs))
        for i, s in enumerate(a.smooths):
            print(f"| {s:g} | " + " | ".join("n/a" if np.isnan(x) else f"{x:.3f}" for x in grid[i]) + " |")
        bi, bj = np.unravel_index(np.nanargmax(grid), grid.shape)
        best_rows.append((v, float(grid[bi, bj]), a.smooths[bi], a.fracs[bj], float(np.nanmean(grid))))
    print("\nBest cell per variant (optimistic, tuned on the evaluated pages):")
    print("| variant | best IoU | smooth | frac | mean over grid |")
    print("|---|---|---|---|---|")
    for v, b, s, fr, m in sorted(best_rows, key=lambda t: -t[1]):
        print(f"| {v} | {b:.4f} | {s:g} | {fr:g} | {m:.4f} |")


# --------------------------------------------------------------------------
# Part 2: small U-Net, grouped cross-validation
# --------------------------------------------------------------------------
def group_of(name):
    return Path(name).stem.split("__")[0]


def make_folds(names, k, seed):
    """Split pages into k folds; all pages of one manuscript stay in one fold."""
    groups = sorted({group_of(n) for n in names})
    if not any("__" in n for n in names):
        print("[warn] no '<manuscript>__<page>' names found: every page is its own group, "
              "so pages of one manuscript can end up in train AND test (optimistic scores).")
    if len(groups) < k:
        raise SystemExit(f"Only {len(groups)} manuscript group(s) but --folds {k}. "
                         f"Use --folds {len(groups)} or fewer, or annotate more manuscripts.")
    rs = np.random.RandomState(seed)
    rs.shuffle(groups)
    fold_of = {g: i % k for i, g in enumerate(groups)}
    folds = []
    for f in range(k):
        te = [n for n in names if fold_of[group_of(n)] == f]
        tr = [n for n in names if fold_of[group_of(n)] != f]
        folds.append((tr, te))
        print(f"[folds] fold {f}: {len(tr)} train pages, {len(te)} test pages")
    return folds


def warp(x, y, rs, binary):
    """Small random rotation, scale and shift, same transform for image and mask."""
    h, w = x.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rs.uniform(-3, 3), rs.uniform(0.9, 1.1))
    m[:, 2] += (rs.uniform(-0.05, 0.05) * w, rs.uniform(-0.05, 0.05) * h)
    interp = cv2.INTER_NEAREST if binary else cv2.INTER_LINEAR  # keep binarised pages binary
    x = cv2.warpAffine(x, m, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    y = cv2.warpAffine(y, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return x, y


class PageSet(Dataset):
    """Pages of one variant, preloaded in memory (the data is small).

    The augmentation of sample i at epoch e is seeded by (seed, e, i), so every
    variant sees exactly the same geometric transforms: only the input
    preprocessing differs between runs.
    """

    def __init__(self, cache, variant, names, augment=False, seed=0):
        d = Path(cache) / variant / "pages"
        m = Path(cache) / "masks" / "pages"
        self.names = list(names)
        self.imgs = [read_gray(d / n) for n in self.names]
        self.msks = [cv2.imread(str(m / n), cv2.IMREAD_UNCHANGED).astype(np.uint8) for n in self.names]
        self.augment, self.seed, self.epoch = augment, seed, 0
        self.binary = variant in BINARY

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        x, y = self.imgs[i], self.msks[i]
        if self.augment:
            rs = np.random.RandomState((self.seed * 1000003 + self.epoch * 9973 + i) % (2 ** 32 - 1))
            x, y = warp(x, y, rs, self.binary)
        return (torch.from_numpy(x.astype(np.float32) / 255.0)[None],
                torch.from_numpy(y.astype(np.int64)), self.names[i])


def weights_from(masks, n):
    cnt = np.zeros(n)
    for m in masks:
        cnt += np.bincount(m.ravel(), minlength=n)[:n]
    freq = cnt / max(cnt.sum(), 1)
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-6)), 1.0)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def train_fold(cache, variant, tr, te, n, a, fold, dev):
    """Train on tr for a FIXED number of epochs and evaluate the final model on te.

    No checkpoint is chosen using the test fold, so the score is not tuned on it.
    Seeds are identical across variants: same initial weights, same batch order.
    """
    seed_all(a.seed)
    model = UNet(1, n, a.base).to(dev)
    ds_tr = PageSet(cache, variant, tr, augment=not a.no_aug, seed=a.seed)
    dl = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(a.seed + fold))
    loss_fn = nn.CrossEntropyLoss(weight=None if a.no_weights else weights_from(ds_tr.msks, n).to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    for ep in range(1, a.epochs + 1):
        ds_tr.epoch = ep
        model.train()
        tot = 0.0
        for x, y, _ in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"[{variant}] fold {fold} epoch {ep:3d}/{a.epochs}  loss {tot / len(ds_tr):.4f}")
    ds_te = PageSet(cache, variant, te)
    conf, per_image, preds = run_eval(model, DataLoader(ds_te, batch_size=a.bs), n, dev, keep_preds=True)
    return conf, per_image, preds, ds_te


def cmd_cv(a):
    cache = Path(a.cache)
    n = json.loads((cache / "meta.json").read_text())["num_classes"]
    folds = make_folds(page_names(cache), a.folds, a.seed)
    dev = pick_device()
    pal = make_palette(n)
    for v in a.variants:
        out = Path(a.runs) / v
        (out / "oof").mkdir(parents=True, exist_ok=True)
        total = np.zeros((n, n))
        fold_miou, rows = [], []
        for f, (tr, te) in enumerate(folds):
            conf, per_image, preds, ds_te = train_fold(cache, v, tr, te, n, a, f, dev)
            total += conf
            fold_miou.append(float(np.nanmean(iou_from_conf(conf))))
            rows += per_image
            score = dict(per_image)
            for i, name in enumerate(ds_te.names):  # input | ground truth | prediction
                strip = np.hstack([cv2.cvtColor(ds_te.imgs[i], cv2.COLOR_GRAY2BGR),
                                   pal[ds_te.msks[i]], pal[preds[name]]])
                cv2.imwrite(str(out / "oof" / f"{score[name]:.3f}_{name}"), strip)
        iou = iou_from_conf(total)
        result = {"variant": v, "folds": a.folds, "epochs": a.epochs, "seed": a.seed,
                  "pooled_miou": float(np.nanmean(iou)),
                  "pooled_iou_per_class": [None if np.isnan(x) else float(x) for x in iou],
                  "fold_miou": fold_miou}
        (out / "cv_summary.json").write_text(json.dumps(result, indent=2))
        with open(out / "cv_per_page.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["page", "mean_iou"])
            wr.writerows(rows)
        print(f"[{v}] pooled mIoU {result['pooled_miou']:.4f}  "
              f"fold mIoU {np.mean(fold_miou):.4f} +/- {np.std(fold_miou):.4f}")


def cmd_cv_compare(a):
    res = {}
    for p in sorted(Path(a.runs).glob("*/cv_summary.json")):
        r = json.loads(p.read_text())
        res[r["variant"]] = r
    if not res:
        print("No results found. Run cv first.")
        return
    n = len(next(iter(res.values()))["pooled_iou_per_class"])
    head = ["variant", "pooled mIoU", "fold mIoU (mean +/- std)", "diff vs raw"] + [f"IoU c{c}" for c in range(n)]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    raw = res.get("raw")
    for v, r in sorted(res.items(), key=lambda kv: -kv[1]["pooled_miou"]):
        fm = np.array(r["fold_miou"])
        diff = "-"
        if raw is not None and v != "raw" and len(raw["fold_miou"]) == len(fm):
            d = fm - np.array(raw["fold_miou"])  # paired: same folds, same seed
            diff = f"{d.mean():+.4f} (better in {int((d > 0).sum())}/{len(d)} folds)"
        cls = ["n/a" if x is None else f"{x:.4f}" for x in r["pooled_iou_per_class"]]
        print("| " + " | ".join([v, f"{r['pooled_miou']:.4f}", f"{fm.mean():.4f} +/- {fm.std():.4f}", diff] + cls) + " |")


# --------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pp_args(p):
        p.add_argument("--cache", default="cache")
        p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
        p.add_argument("--line_class", type=int, default=1, help="class id of text lines in the masks")
        p.add_argument("--smooth", type=float, default=2.0, help="gaussian sigma (rows) on the profile")
        p.add_argument("--frac", type=float, default=0.3, help="threshold position between profile min and max")
        p.add_argument("--min_h", type=int, default=4, help="minimum line height in pixels")
        p.add_argument("--col_frac", type=float, default=0.05, help="horizontal extent threshold")

    p = sub.add_parser("pp")
    pp_args(p)
    p.add_argument("--runs", default="runs_pp")
    p.add_argument("--n_fail", type=int, default=5)
    p.set_defaults(fn=cmd_pp)

    p = sub.add_parser("pp-sweep")
    pp_args(p)
    p.add_argument("--smooths", type=float, nargs="+", default=[1, 2, 4])
    p.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("cv")
    p.add_argument("--cache", default="cache")
    p.add_argument("--runs", default="runs_cv")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--no_weights", action="store_true")
    p.set_defaults(fn=cmd_cv)

    p = sub.add_parser("cv-compare")
    p.add_argument("--runs", default="runs_cv")
    p.set_defaults(fn=cmd_cv_compare)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
