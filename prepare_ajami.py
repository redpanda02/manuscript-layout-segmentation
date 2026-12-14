#!/usr/bin/env python3
"""
prepare_ajami.py

Prepare a small LabelMe-annotated Ajami manuscript dataset.

Expected input:
    project/
      dataset/
        1.jpg
        1.json
        2.jpg
        2.json
        ...

Each JSON is created by LabelMe. Draw polygon(s) around TEXT REGIONS and
use the label exactly: "text".

Mask convention:
    0 = background
    1 = text

Outputs:
    prepared/
      images/raw/1.png
      images/bgcorr/1.png
      images/niblack/1.png
      images/sauvola/1.png
      masks/1.png

This script does not train a model yet. First create and inspect the masks.
"""

from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from skimage.filters import threshold_niblack, threshold_sauvola


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def read_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def labelme_to_mask(image_path: Path, json_path: Path) -> np.ndarray:
    """Convert LabelMe polygons labelled 'text' into a binary mask."""
    image = read_image(image_path)
    height, width = image.shape[:2]

    with json_path.open("r", encoding="utf-8") as f:
        annotation = json.load(f)

    mask = np.zeros((height, width), dtype=np.uint8)
    text_shapes = 0

    for shape in annotation.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        if label != "text":
            continue

        points = np.asarray(shape.get("points", []), dtype=np.float32)
        if len(points) < 3:
            print(f"[warning] Ignoring polygon with fewer than 3 points: {json_path}")
            continue

        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        polygon = np.round(points).astype(np.int32)
        cv2.fillPoly(mask, [polygon], color=1)
        text_shapes += 1

    if text_shapes == 0:
        raise RuntimeError(
            f"No polygons labelled 'text' in {json_path}. "
            "Open it in LabelMe and annotate the text region."
        )

    return mask


def correct_background(gray: np.ndarray) -> np.ndarray:
    """Simple background flattening; kernel is scaled to image dimensions."""
    h, w = gray.shape
    k = max(31, int(min(h, w) * 0.08))
    if k % 2 == 0:
        k += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=max(3, k / 6))

    corrected = gray.astype(np.float32) / np.maximum(background.astype(np.float32), 1)
    corrected = np.clip(corrected * 220, 0, 255)
    return corrected.astype(np.uint8)


def make_variants(gray: np.ndarray):
    bgcorr = correct_background(gray)

    # Window sizes should be odd. They are scaled for the source resolution.
    window = max(25, int(min(gray.shape) * 0.035))
    if window % 2 == 0:
        window += 1

    niblack_threshold = threshold_niblack(bgcorr, window_size=window, k=-0.2)
    sauvola_threshold = threshold_sauvola(
        bgcorr, window_size=window, k=0.2, r=128
    )

    # White paper/background, black ink. This convention is for display only;
    # the segmentation labels remain in separate mask files.
    niblack = np.where(bgcorr > niblack_threshold, 255, 0).astype(np.uint8)
    sauvola = np.where(bgcorr > sauvola_threshold, 255, 0).astype(np.uint8)

    return {
        "raw": gray,
        "bgcorr": bgcorr,
        "niblack": niblack,
        "sauvola": sauvola,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="dataset",
                        help="Folder containing page images and LabelMe JSON files")
    parser.add_argument("--output", default="prepared",
                        help="Output folder")
    args = parser.parse_args()

    image_dir = Path(args.images)
    output_dir = Path(args.output)

    if not image_dir.exists():
        raise SystemExit(f"Input folder does not exist: {image_dir}")

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {image_dir}")

    for variant in ("raw", "bgcorr", "niblack", "sauvola"):
        (output_dir / "images" / variant).mkdir(parents=True, exist_ok=True)
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)

    processed = 0
    missing_annotations = []

    for image_path in image_paths:
        json_path = image_path.with_suffix(".json")
        if not json_path.exists():
            missing_annotations.append(image_path.name)
            continue

        image = read_image(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Build ground-truth mask at the ORIGINAL image dimensions.
        mask = labelme_to_mask(image_path, json_path)
        cv2.imwrite(str(output_dir / "masks" / f"{image_path.stem}.png"), mask)

        variants = make_variants(gray)
        for name, variant_image in variants.items():
            cv2.imwrite(
                str(output_dir / "images" / name / f"{image_path.stem}.png"),
                variant_image,
            )

        processed += 1
        print(f"[ok] {image_path.name}: {gray.shape[1]}x{gray.shape[0]}")

    print(f"\nPrepared {processed} annotated page(s).")
    if missing_annotations:
        print("\nImages still missing LabelMe JSON annotations:")
        for name in missing_annotations:
            print(f"  - {name}")
        print("\nAnnotate these images, save the JSON beside each image, then rerun.")

    if processed:
        print(f"\nOutput: {output_dir.resolve()}")
        print("Next: visually inspect every mask before model training.")


if __name__ == "__main__":
    main()
