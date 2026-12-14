#!/usr/bin/env python3
"""Validate prepared Ajami page images and masks, and create visual previews."""

from pathlib import Path
import argparse
import csv

import cv2
import numpy as np

VARIANTS = ("raw", "bgcorr", "niblack", "sauvola")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default="prepared")
    parser.add_argument("--preview", default="validation")
    args = parser.parse_args()

    root = Path(args.prepared)
    preview_dir = Path(args.preview)
    preview_dir.mkdir(parents=True, exist_ok=True)

    mask_dir = root / "masks"
    if not mask_dir.exists():
        raise SystemExit(f"Missing mask directory: {mask_dir}")

    mask_paths = sorted(mask_dir.glob("*.png"))
    if not mask_paths:
        raise SystemExit(f"No masks found in {mask_dir}")

    rows = []
    errors = []

    for mask_path in mask_paths:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            errors.append(f"Cannot read mask: {mask_path.name}")
            continue
        if mask.ndim == 3:
            errors.append(f"Mask is not single-channel grayscale: {mask_path.name}")
            continue

        values = np.unique(mask)
        if not set(values.tolist()).issubset({0, 1}):
            errors.append(
                f"{mask_path.name}: expected pixel values 0 and 1; found {values.tolist()}"
            )
        foreground = int(np.count_nonzero(mask == 1))
        total = int(mask.size)
        ratio = foreground / total if total else 0.0

        row = {
            "page": mask_path.stem,
            "width": mask.shape[1],
            "height": mask.shape[0],
            "text_pixels": foreground,
            "text_percent": round(100 * ratio, 2),
            "unique_values": ",".join(map(str, values.tolist())),
        }

        for variant in VARIANTS:
            image_path = root / "images" / variant / f"{mask_path.stem}.png"
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                errors.append(f"Missing/unreadable {variant} image for {mask_path.stem}")
                continue
            if image.shape != mask.shape:
                errors.append(
                    f"Dimension mismatch {mask_path.stem} {variant}: "
                    f"image {image.shape}, mask {mask.shape}"
                )
            row[f"{variant}_exists"] = True

        if foreground == 0:
            errors.append(f"{mask_path.name}: mask contains no text pixels")
        if ratio > 0.90:
            errors.append(
                f"{mask_path.name}: >90% foreground; check whether polygon includes too much paper"
            )
        if ratio < 0.001:
            errors.append(
                f"{mask_path.name}: <0.1% foreground; check whether text was annotated"
            )

        # Make foreground visible as white for human inspection.
        display_mask = (mask == 1).astype(np.uint8) * 255
        cv2.imwrite(str(preview_dir / f"{mask_path.stem}_mask_preview.png"), display_mask)

        raw_path = root / "images" / "raw" / f"{mask_path.stem}.png"
        raw = cv2.imread(str(raw_path), cv2.IMREAD_GRAYSCALE)
        if raw is not None and raw.shape == mask.shape:
            overlay = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            tint = np.zeros_like(overlay)
            tint[:, :, 1] = 255
            foreground_pixels = mask == 1
            overlay[foreground_pixels] = (
                0.55 * overlay[foreground_pixels] + 0.45 * tint[foreground_pixels]
            ).astype(np.uint8)
            cv2.imwrite(str(preview_dir / f"{mask_path.stem}_overlay.png"), overlay)

        rows.append(row)

    report_path = preview_dir / "dataset_report.csv"
    if rows:
        with report_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"Found {len(mask_paths)} masks.")
    print(f"Report: {report_path.resolve()}")
    print(f"Previews: {preview_dir.resolve()}")

    if errors:
        print("\nCHECK THESE ISSUES:")
        for item in errors:
            print(f" - {item}")
    else:
        print("\nBasic checks passed: masks and image variants exist and dimensions match.")
        print("This does NOT prove annotation quality; inspect every overlay manually.")

    if len(mask_paths) != 11:
        print(f"\nNOTE: expected 11 masks for this pilot; found {len(mask_paths)}.")


if __name__ == "__main__":
    main()
