# Manuscript Layout Segmentation

This project includes preprocessing and layout-segmentation experiments for manuscript images. `prepare_ajami.py` prepares LabelMe-annotated Ajami pages; `palm_layout.py` contains the segmentation experiment pipeline.

## Prepare the Ajami dataset

### 1. Arrange images and annotations

Put each image and its LabelMe JSON annotation side by side in `dataset/`. The image and JSON must have the same filename stem:

```text
dataset/
  1.jpg
  1.json
  2.jpg
  2.json
```

The script also accepts `.jpeg`, `.png`, `.tif`, and `.tiff` images. In LabelMe, draw polygons around the text regions and use the label `text`.

### 2. Install preprocessing dependencies

Run this in the terminal for the Python environment that will run the script:

```powershell
python -m pip install numpy opencv-python scikit-image
```

The import name is `skimage`, but the package to install is `scikit-image`.

### 3. Run preprocessing

Open a terminal in the project directory and run:

```powershell
python prepare_ajami.py
```

This uses the default input folder `dataset` and output folder `prepared`.

### 4. Review the outputs

The script writes grayscale image variants and masks, retaining each input filename stem:

```text
prepared/
  images/
    raw/1.png
    bgcorr/1.png
    niblack/1.png
    sauvola/1.png
  masks/
    1.png
```

Masks use class IDs: `0` is background and `1` is text. The foreground value of `1` can look black in ordinary image viewers because it is very dark in an 8-bit image. The values are intentional; keep them as class IDs for training.

### 5. Check the prepared dataset

From the project directory, run:

```powershell
python check_ajami_dataset.py
```

This checks that the masks and image variants exist and have matching dimensions. It writes a CSV report and visual previews to `validation/`. Inspect the overlays manually; passing these basic checks does not guarantee annotation quality.

### 6. Run the Ajami segmentation experiment

Run the experiment with its default settings from the project directory:

```powershell
python run_ajami.py
```

The results are saved under `runs_ajami/`. This script requires PyTorch in the active Python environment.

For a shorter CPU smoke test, run:

```powershell
python run_ajami.py --size 256 --base 8 --epochs 5 --folds 3
```
