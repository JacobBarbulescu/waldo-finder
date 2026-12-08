from train.train import tune, tune_pretrained, full_train, _augment_data
from preprocessing.make_labels import preprocess, show_overlay

import json

import numpy as np

from train.unet_model import UNet
from train.stats import evaluate
from train.train import _make_crops

def main():
    train_images, test_images = preprocess()

    best_params, results = tune_pretrained(train_images)

    with open("tuning.json", "w") as f:
        json.dump({
            "best_params": best_params,
            "results": [{"params": p, "score": float(s)} for p, s in results],
        }, f, indent=2)

if __name__ == "__main__":
    main()

    '''
    train_images, test_images = preprocess()

    X, Y = _make_crops(_augment_data(train_images, np.random.default_rng(0)), np.random.default_rng(0))
    model = UNet(learning_rate=1e-3, base_filters=16, dropout=0.2).model
    history = model.fit(X, Y, epochs=25, batch_size=16, verbose=2)

    print("hit rate on TRAINING images:", evaluate(model, train_images))
    print("mean predicted prob on Waldo crops:", model.predict(X[Y.max(axis=(1,2,3)) > 0][:32], verbose=0).max(axis=(1,2,3)).mean())
    '''