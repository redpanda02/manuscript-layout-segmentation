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

The import name is `skimage`, but the package to install is `scikit-image`. If working in a notebook, use `%pip install numpy opencv-python scikit-image` in a cell so the packages install into the notebook's active environment.

### 3. Run preprocessing

From the project directory in PowerShell:

```powershell
python .\prepare_ajami.py --images .\dataset --output .\prepared
```

The options default to `dataset` and `prepared`. When running from a notebook, run the script with IPython's `%run` magic rather than executing the whole script in a cell; this keeps Jupyter's own `--f` argument from being parsed by the script:

```python
%run ".\prepare_ajami.py" --images .\dataset --output .\prepared
```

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

Masks use class IDs: `0` is background and `1` is text. The foreground value of `1` can look black in ordinary image viewers because it is very dark in an 8-bit image. The values are intentional; keep them as class IDs for training. To view a mask clearly in a notebook, display it with a fixed range:

```python
import cv2
import matplotlib.pyplot as plt

mask = cv2.imread(r"prepared\masks\1.png", cv2.IMREAD_UNCHANGED)
plt.imshow(mask, cmap="gray", vmin=0, vmax=1)
plt.axis("off")
plt.show()
```

Install `matplotlib` as well if it is not already available in the notebook environment.
