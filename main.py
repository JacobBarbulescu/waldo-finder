from train.train import tune, tune_pretrained, _augment_data
from preprocessing.make_labels import preprocess, show_overlay

import json

import numpy as np

from train.unet_model import UNet
from train.stats import evaluate
from train.train import _make_crops

import tensorflow as tf

from scipy import ndimage

import random
import keras

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def main():
    train_images, test_images = preprocess()

    best_params, results = tune_pretrained(train_images)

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
        labels, n = ndimage.label(prob > 0.5)
        blob_peaks = sorted([prob[labels == i].max() for i in range(1, n + 1)], reverse=True)
        rank = 1 + sum(p > waldo_peak for p in blob_peaks)
        print(f"{name}: Waldo peak {waldo_peak:.2f}, overall peak {prob.max():.2f}, "
              f"{n} blobs above 0.5, Waldo ranks #{rank}")


def predict_prob(model, img, mult=16):
    '''Full-image probability map, padded to a multiple of `mult` (16 scratch, 32 pretrained).'''
    h, w = img.shape[:2]
    H, W = -(-h // mult) * mult, -(-w // mult) * mult
    padded = np.zeros((1, H, W, 3), np.float32)
    padded[0, :h, :w] = img
    return model(padded, training=False).numpy()[0, :h, :w, 0]


def show_prediction(model, name, img, mask=None, mult=16, zoom=100, save_path=None):
    '''
    Top row:    image with predicted peak (cyan) and true mask (yellow) | probability heatmap
    Bottom row: zoom on the predicted peak | zoom on the real Waldo
    '''
    prob = predict_prob(model, img, mult)
    py, px = np.unravel_index(np.argmax(prob), prob.shape)
    has_waldo = mask is not None and mask.any()
    hit = has_waldo and bool(mask[py, px])

    def crop(a, cy, cx):
        y0, x0 = max(cy - zoom, 0), max(cx - zoom, 0)
        return a[y0:cy + zoom, x0:cx + zoom], y0, x0

    fig, axes = plt.subplots(2, 2, figsize=(16, 11),
                             gridspec_kw={"height_ratios": [2, 1]})

    # 1) image + predicted peak + true mask outline
    ax = axes[0, 0]
    ax.imshow(img.astype(np.uint8))
    ax.add_patch(plt.Circle((px, py), 40, fill=False, color="cyan", linewidth=2))
    if has_waldo:
        ax.contour(mask, levels=[0.5], colors="yellow", linewidths=1.5)
    title = f"{name}: peak {prob.max():.2f}"
    if has_waldo:
        title += f", Waldo {prob[mask == 1].max():.2f} -> {'HIT' if hit else 'MISS'}"
    ax.set_title(title)

    # 2) probability heatmap
    ax = axes[0, 1]
    im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
    if has_waldo:
        ax.contour(mask, levels=[0.5], colors="cyan", linewidths=1)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("Waldo probability (cyan = true mask)")

    # 3) zoom on the predicted peak
    ax = axes[1, 0]
    c, y0, x0 = crop(img, py, px)
    ax.imshow(c.astype(np.uint8))
    ax.add_patch(plt.Circle((px - x0, py - y0), 20, fill=False, color="cyan", linewidth=2))
    ax.set_title(f"Model's top pick ({prob[py, px]:.2f})")

    # 4) zoom on the real Waldo
    ax = axes[1, 1]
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

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
        plt.close(fig)
    else:
        plt.show()





if __name__ == "__main__":
    random.seed(0); np.random.seed(0); tf.random.set_seed(0)
    #main()

    
    train_images, test_images = preprocess()
    '''
    X, Y = _make_crops(_augment_data(train_images, np.random.default_rng(0)), np.random.default_rng(0))
    model = UNet(learning_rate=1e-3, base_filters=16, dropout=0.2).model
    history = model.fit(X, Y, epochs=25, batch_size=16, verbose=2)

    model.save("waldo_unet.keras")
    
    print("hit rate on TRAINING images:", evaluate(model, train_images))
    print("mean predicted prob on Waldo crops:", model.predict(X[Y.max(axis=(1,2,3)) > 0][:32], verbose=0).max(axis=(1,2,3)).mean())

    inspect(model, train_images)
    inspect(model, test_images)
    '''

    model = keras.models.load_model("waldo-finder/waldo_unet.keras", compile=False)

    for name, img, mask in train_images + test_images:
        show_prediction(model, name, img, mask, mult=16,
                        save_path=f"waldo-finder/output/pred_{name}.png")
