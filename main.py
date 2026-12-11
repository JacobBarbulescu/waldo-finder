from train.train import tune, tune_pretrained, tune_tiramisu, _augment_data
from preprocessing.make_labels import preprocess, show_overlay

import json

import numpy as np

from train.unet_model import UNet, PretrainedUNet
from train.tiramisu_model import Tiramisu
from train.stats import evaluate
from train.train import _make_crops

import tensorflow as tf

from scipy import ndimage

import random
import keras

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import os

def main():
    train_images, test_images = preprocess()

    best_params, results = tune_tiramisu(train_images)

    with open("tuning.json", "w") as f:
        json.dump({
            "best_params": best_params,
            "results": [{"params": p, "score": float(s)} for p, s in results],
        }, f, indent=2)

def inspect(model, images, mult=16):
    for name, img, mask in images:
        h, w = mask.shape
        H, W = -(-h // mult) * mult, -(-w // mult) * mult
        padded = np.zeros((1, H, W, 3), np.float32)
        padded[0, :h, :w] = img
        prob = model(padded, training=False).numpy()[0, :h, :w, 0]

        waldo_peak = prob[mask == 1].max()
        labels, n = ndimage.label(prob > 0.1)
        blob_peaks = sorted([prob[labels == i].max() for i in range(1, n + 1)], reverse=True)
        rank = 1 + sum(p > waldo_peak for p in blob_peaks)
        print(f"{name}: Waldo peak {waldo_peak:.2f}, overall peak {prob.max():.2f}, "
              f"{n} blobs above 0.1, Waldo ranks #{rank}")


def predict_prob(model, img, mult=32, tile=512, overlap=64):
    '''Probability map for a full image, predicted in overlapping tiles to limit GPU memory.'''
    h, w = img.shape[:2]
    H, W = -(-h // mult) * mult, -(-w // mult) * mult
    padded = np.zeros((H, W, 3), np.float32)
    padded[:h, :w] = img
    prob = np.zeros((H, W), np.float32)

    th, tw = min(tile, H), min(tile, W)
    step_y, step_x = th - overlap, tw - overlap

    def starts(total, t, step):
        s = list(range(0, max(total - t, 0) + 1, step))
        if s[-1] + t < total:
            s.append(total - t)          # last tile flush with the edge
        return s

    for y in starts(H, th, step_y):
        for x in starts(W, tw, step_x):
            p = model(padded[None, y:y + th, x:x + tw], training=False).numpy()[0, ..., 0]
            prob[y:y + th, x:x + tw] = np.maximum(prob[y:y + th, x:x + tw], p)

    return prob[:h, :w]


def top_k_peaks(prob, k=3, radius=40):
    '''The k highest peaks at least `radius` pixels apart, as [(y, x, score)].'''
    p = prob.copy()
    peaks = []
    for _ in range(k):
        y, x = np.unravel_index(np.argmax(p), p.shape)
        peaks.append((int(y), int(x), float(prob[y, x])))
        p[max(y - radius, 0):y + radius, max(x - radius, 0):x + radius] = -1  # hide this spot
    return peaks


def show_prediction(model, name, img, mask=None, k=3, mult=16, zoom=100, save_path=None):
    '''
    Top row:    image with the top-k guesses (numbered) and true mask | probability heatmap
    Bottom row: zoom on each guess | zoom on the real Waldo
    '''
    prob = predict_prob(model, img, mult)
    peaks = top_k_peaks(prob, k)
    has_waldo = mask is not None and mask.any()
    hit_rank = next((i + 1 for i, (y, x, _) in enumerate(peaks) if has_waldo and mask[y, x]),
                    None)
    colors = ["cyan", "lime", "orange", "magenta", "white"]

    def crop(a, cy, cx):
        y0, x0 = max(cy - zoom, 0), max(cx - zoom, 0)
        return a[y0:cy + zoom, x0:cx + zoom], y0, x0

    fig = plt.figure(figsize=(4.5 * (k + 1), 12))
    grid = fig.add_gridspec(2, k + 1, height_ratios=[2, 1])

    # 1) image with numbered guesses and the true mask
    ax = fig.add_subplot(grid[0, :(k + 1) // 2 + (k + 1) % 2])
    ax.imshow(img.astype(np.uint8))
    for i, (y, x, s) in enumerate(peaks):
        c = colors[i % len(colors)]
        ax.add_patch(plt.Circle((x, y), 40, fill=False, color=c, linewidth=2))
        ax.text(x + 45, y, str(i + 1), color=c, fontsize=14, fontweight="bold")
    if has_waldo:
        ax.contour(mask, levels=[0.5], colors="yellow", linewidths=1.5)
        result = f"found by guess #{hit_rank}" if hit_rank else f"not in top {k}"
        ax.set_title(f"{name}: Waldo {prob[mask == 1].max():.2f}, {result}")
    else:
        ax.set_title(f"{name}: no Waldo mask")
    ax.axis("off")

    # 2) probability heatmap
    ax = fig.add_subplot(grid[0, (k + 1) // 2 + (k + 1) % 2:])
    im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
    if has_waldo:
        ax.contour(mask, levels=[0.5], colors="cyan", linewidths=1)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("Waldo probability (cyan = true mask)")
    ax.axis("off")

    # 3) one zoom per guess
    for i, (y, x, s) in enumerate(peaks):
        ax = fig.add_subplot(grid[1, i])
        c, y0, x0 = crop(img, y, x)
        ax.imshow(c.astype(np.uint8))
        ax.add_patch(plt.Circle((x - x0, y - y0), 20, fill=False,
                                color=colors[i % len(colors)], linewidth=2))
        correct = has_waldo and mask[y, x]
        ax.set_title(f"Guess #{i + 1}: {s:.2f}" + ("  ✓ WALDO" if correct else ""))
        ax.axis("off")

    # 4) zoom on the real Waldo
    ax = fig.add_subplot(grid[1, k])
    if has_waldo:
        ys, xs = np.nonzero(mask)
        wy, wx = int(ys.mean()), int(xs.mean())
        c, y0, x0 = crop(img, wy, wx)
        ax.imshow(c.astype(np.uint8))
        cm, _, _ = crop(mask, wy, wx)
        ax.contour(cm, levels=[0.5], colors="yellow", linewidths=1.5)
        ax.set_title("Real Waldo")
    else:
        ax.set_title("No Waldo mask")
    ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
        plt.close(fig)
    else:
        plt.show()
    return hit_rank





if __name__ == "__main__":
    random.seed(0); np.random.seed(0); tf.random.set_seed(0)
    #main()

    
    train_images, test_images = preprocess()

    print(len(train_images), "training images,", len(test_images), "test images")

    model = keras.models.load_model("/kaggle/input/datasets/jacobbarbulescu/waldo-finder-models/waldo_pretrained_unet.keras", compile=False)

    os.makedirs("output", exist_ok=True)
    os.makedirs("output/pre", exist_ok=True)
    os.makedirs("output/u", exist_ok=True)
    os.makedirs("output/t", exist_ok=True)

    for name, img, mask in test_images:
        show_prediction(model, name, img, mask, mult=32,
                        save_path=f"output/pre/pred_{name}.png")

    model = keras.models.load_model("/kaggle/input/datasets/jacobbarbulescu/waldo-finder-models/waldo_unet.keras", compile=False)
    
    for name, img, mask in test_images:
        show_prediction(model, name, img, mask, mult=16,
                        save_path=f"output/u/pred_{name}.png")


    model = keras.models.load_model("/kaggle/input/datasets/jacobbarbulescu/waldo-finder-models/waldo_tiramisu.keras", compile=False)
    
    for name, img, mask in test_images:
        show_prediction(model, name, img, mask, mult=32,
                        save_path=f"output/t/pred_{name}.png")