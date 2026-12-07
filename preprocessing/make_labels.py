from PIL import Image
import numpy as np
import glob
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage
from sklearn.model_selection import train_test_split

MASK_DIR = os.path.join(os.path.dirname(__file__), "../dataset/raw/masks")
ORIGINAL_DIR = os.path.join(os.path.dirname(__file__), "../dataset/raw/original-images")

def _load_images():
    '''
    return:
        images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array.

    Load the images and masks from the dataset.
    '''
    images = []

    for file_path in sorted(glob.glob(f"{ORIGINAL_DIR}/*.jpg")):
        file_name = os.path.splitext(os.path.basename(file_path))[0]
        mask_path = f"{MASK_DIR}/{file_name}.png"
        try:
            img = np.array(Image.open(file_path).convert("RGB"))
            mask = np.array(Image.open(mask_path).convert("L"))
        except Exception as e:
            print(f"Skipping {file_name}: {e}")
            continue

        mask = (mask > 127).astype(np.uint8)
        if mask.shape != img.shape[:2]:
            print(f"Skipping {file_name}: mask {mask.shape} != image {img.shape[:2]}")
            continue

        images.append((file_name, img, mask))

    return images

def show_overlay(name, img, mask, alpha=0.5, zoom=True, pad=150):
    '''Image with the mask in translucent red and a box around each Waldo.'''
    overlay = img.astype(np.float32).copy()
    red = np.array([255, 0, 0], np.float32)
    overlay[mask == 1] = (1 - alpha) * overlay[mask == 1] + alpha * red

    # one box per connected blob (a partly hidden Waldo may give several)
    labels, n = ndimage.label(mask)
    boxes = ndimage.find_objects(labels)

    fig, axes = plt.subplots(1, 2 if (zoom and boxes) else 1, figsize=(18, 8),
                             gridspec_kw={"width_ratios": [3, 1]} if (zoom and boxes) else None)
    axes = np.atleast_1d(axes)

    axes[0].imshow(overlay.astype(np.uint8))
    for sl in boxes:
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        axes[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,   # (x, y) = (col, row)
                                    fill=False, edgecolor="yellow", linewidth=2))
    pct = 100 * mask.mean()
    axes[0].set_title(f"image {name}: {n} blob(s), mask covers {pct:.3f}% of pixels")

    if zoom and boxes:
        # zoom on the area around all the blobs
        ys = [s[0].start for s in boxes] + [s[0].stop for s in boxes]
        xs = [s[1].start for s in boxes] + [s[1].stop for s in boxes]
        y0, y1 = max(min(ys) - pad, 0), min(max(ys) + pad, img.shape[0])
        x0, x1 = max(min(xs) - pad, 0), min(max(xs) + pad, img.shape[1])
        axes[1].imshow(overlay[y0:y1, x0:x1].astype(np.uint8))
        axes[1].contour(mask[y0:y1, x0:x1], levels=[0.5], colors="yellow", linewidths=1)
        axes[1].set_title("zoomed")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def _split_data(images, split=0.2):
    '''
    Param:
        images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array.
        split: float
        The proportion of the dataset to reserve for testing.
    Return:
        train_images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array for the training set.
        test_images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array for the test set.

    Splits a set of images in train, validation and test sets.
    '''

    train_images, test_images = train_test_split(images, test_size=split, random_state=42)

    return train_images, test_images

def preprocess():
    '''
    Return:
        train_images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array for the training set.
        test_images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array for the test set.
    
    Loads and preprocesses the dataset.
    '''
    images = _load_images()

    train_images, test_images = _split_data(images, split=0.2)

    return train_images, test_images

if __name__ == "__main__":
    preprocess()