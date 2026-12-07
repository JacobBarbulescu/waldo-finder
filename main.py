from train.train import tune, full_train, _augment_data
from preprocessing.make_labels import preprocess, show_overlay

import json

import numpy as np

def main():
    train_images, test_images = preprocess()

    best_params, results = tune(train_images, epochs=1)

    with open("output/tuning.json", "w") as f:
        json.dump({
            "best_params": best_params,
            "results": [{"params": p, "score": float(s)} for p, s in results],
        }, f, indent=2)

if __name__ == "__main__":
     main()