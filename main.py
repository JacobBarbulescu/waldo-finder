from train.train import tune, tune_pretrained, _augment_data
from preprocessing.make_labels import preprocess, show_overlay

import json

import numpy as np

from train.unet_model import UNet
from train.stats import evaluate
from train.train import _make_crops

from scipy import ndimage

import random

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

if __name__ == "__main__":
    #main()

    
    train_images, test_images = preprocess()

    X, Y = _make_crops(_augment_data(train_images, np.random.default_rng(0)), np.random.default_rng(0))
    model = UNet(learning_rate=1e-3, base_filters=16, dropout=0.2).model
    history = model.fit(X, Y, epochs=25, batch_size=16, verbose=2)

    model.save("waldo_unet.keras")
    '''
    print("hit rate on TRAINING images:", evaluate(model, train_images))
    print("mean predicted prob on Waldo crops:", model.predict(X[Y.max(axis=(1,2,3)) > 0][:32], verbose=0).max(axis=(1,2,3)).mean())

    inspect(model, train_images)
    inspect(model, test_images)
    '''