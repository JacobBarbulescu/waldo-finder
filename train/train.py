from preprocessing.make_labels import preprocess
from train.stats import print_model_scores, show_history, evaluate
from train.unet_model import UNet, PretrainedUNet
from train.tiramisu_model import Tiramisu

import numpy as np
from sklearn.model_selection import GroupKFold, ParameterSampler
import time
import keras
import os
import cv2

def _augment_data(images, rng, scale_range=(0.5, 2.0), min_size=256):
    '''
    Param:
        images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array.
        rng: numpy.random.Generator
        A random number generator.
        scale_range: (float, float)
        Range of random resize factors (Waldo's size varies a lot between books).
        min_size: int
        Smallest allowed height/width after resizing (must fit one crop).
    Return:
        augmented_images: [(str, np.ndarray, np.ndarray)]
        A list of tuples containing the image name, image array, and mask array after augmentation.

    Augments the dataset by randomly rescaling and flipping each image with its mask.
    '''
    augmented = []

    for name, img, mask in images:
        # Random rescale, but never smaller than one crop
        h, w = mask.shape
        s = rng.uniform(*scale_range)
        s = max(s, min_size / min(h, w))
        if s != 1.0:
            interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=interp)
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Horizontal flip
        if rng.random() < 0.5:
            img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()

        augmented.append((name, img, mask))

    return augmented


def _make_crops(images, rng, n_per_image=40, size=256, p_pos=0.5):
    '''Fixed-size crops so the images can be stacked; about half centered on Waldo.'''
    X, Y = [], []
    for _, img, mask in images:
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        for _ in range(n_per_image):
            if len(ys) and rng.random() < p_pos:
                i = rng.integers(len(ys))
                y = int(np.clip(ys[i] - rng.integers(size // 8, size - size // 8), 0, h - size))
                x = int(np.clip(xs[i] - rng.integers(size // 8, size - size // 8), 0, w - size))
            else:
                y, x = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
            X.append(img[y:y + size, x:x + size])
            Y.append(mask[y:y + size, x:x + size, None])
    return np.array(X, np.float32), np.array(Y, np.float32)

def _fit_pretrained(params, X, Y, frozen_epochs=10, finetune_epochs=15):
    unet = PretrainedUNet(**params)
    unet.model.fit(X, Y, epochs=frozen_epochs, batch_size=params["batch_size"], verbose=0)

    unet.unfreeze_encoder(params["learning_rate"] / 10)
    unet.model.fit(X, Y, epochs=finetune_epochs, batch_size=params["batch_size"], verbose=0)
    return unet.model

def tune(train_images, n_folds=4, n_trials=10, epochs=25):
    '''
    Param:
        train_images: [(str, np.ndarray, np.ndarray)]
    Return:
        best_params: dict
        results: [(dict, float)]
    '''
    param_space = {
        "learning_rate": [1e-3, 3e-4, 1e-4],
        "dropout": [0.1, 0.2, 0.3],
        "base_filters": [16, 32],
        "batch_size": [8, 16],
    }

    rng = np.random.default_rng(42)
    groups = [name for name, _, _ in train_images]
    kf = GroupKFold(n_splits=n_folds)

    best_score, best_params, results = -np.inf, None, []

    for params in ParameterSampler(param_space, n_iter=n_trials, random_state=42):
        start = time.time()
        print(f"Evaluating params: {params}")

        fold_scores = []

        for tr_idx, va_idx in kf.split(train_images, groups=groups):
            keras.backend.clear_session()
            print(f"Fold...")
            fold_train = [train_images[i] for i in tr_idx]
            fold_val = [train_images[i] for i in va_idx]

            X, Y = _make_crops(_augment_data(fold_train, rng), rng)
            model = UNet(**params).model
            model.fit(X, Y, epochs=epochs, batch_size=params["batch_size"], verbose=0)

            fold_scores.append(evaluate(model, fold_val))

        score = np.mean(fold_scores)
        results.append((params, score))
        print(f"{params} -> {score:.3f}, {time.time() - start:.1f}s")

        if score > best_score:
            best_score, best_params = score, params

    print(f"\nbest: {best_params} ({best_score:.3f})")
    return best_params, results

def tune_pretrained(train_images, n_folds=4, n_trials=10, epochs=25):
    '''
    Param:
        train_images: [(str, np.ndarray, np.ndarray)]
    Return:
        best_params: dict
        results: [(dict, float)]
    '''
    param_space = {
        "learning_rate": [1e-3, 3e-4, 1e-4],
        "dropout": [0.1, 0.2, 0.3],
        "batch_size": [8, 16],
    }

    rng = np.random.default_rng(42)
    groups = [name for name, _, _ in train_images]
    kf = GroupKFold(n_splits=n_folds)

    best_score, best_params, results = -np.inf, None, []

    for params in ParameterSampler(param_space, n_iter=n_trials, random_state=42):
        start = time.time()
        print(f"Evaluating params: {params}")

        fold_scores = []

        for tr_idx, va_idx in kf.split(train_images, groups=groups):
            keras.backend.clear_session()
            print(f"Fold...")
            fold_train = [train_images[i] for i in tr_idx]
            fold_val = [train_images[i] for i in va_idx]

            # Creates 4 randomly augmented copies of each training image to train the model
            X, Y = _make_crops(_augment_data(fold_train * 4, rng), rng, n_per_image=10)
            model = _fit_pretrained(params, X, Y,
                                   frozen_epochs=epochs // 2,
                                   finetune_epochs=epochs - epochs // 2)

            fold_scores.append(evaluate(model, fold_val, mult=32))

        score = np.mean(fold_scores)
        results.append((params, score))
        print(f"{params} -> {score:.3f}, {time.time() - start:.1f}s")

        if score > best_score:
            best_score, best_params = score, params

    print(f"\nbest: {best_params} ({best_score:.3f})")
    return best_params, results

def tune_tiramisu(train_images, n_folds=4, n_trials=10, epochs=25):
    '''
    Param:
        train_images: [(str, np.ndarray, np.ndarray)]
    Return:
        best_params: dict
        results: [(dict, float)]
    '''
    param_space = {
        "learning_rate": [1e-3, 3e-4, 1e-4],
        "dropout": [0.1, 0.2, 0.3],
        "batch_size": [4, 8],
    }

    rng = np.random.default_rng(42)
    groups = [name for name, _, _ in train_images]
    kf = GroupKFold(n_splits=n_folds)

    best_score, best_params, results = -np.inf, None, []

    for params in ParameterSampler(param_space, n_iter=n_trials, random_state=42):
        start = time.time()
        print(f"Evaluating params: {params}")

        fold_scores = []

        for tr_idx, va_idx in kf.split(train_images, groups=groups):
            keras.backend.clear_session()
            print(f"Fold...")
            fold_train = [train_images[i] for i in tr_idx]
            fold_val = [train_images[i] for i in va_idx]

            X, Y = _make_crops(_augment_data(fold_train, rng), rng)
            model = Tiramisu(**params).model
            model.fit(X, Y, epochs=epochs, batch_size=params["batch_size"], verbose=0)

            fold_scores.append(evaluate(model, fold_val, mult=32))

        score = np.mean(fold_scores)
        results.append((params, score))
        print(f"{params} -> {score:.3f}, {time.time() - start:.1f}s")

        if score > best_score:
            best_score, best_params = score, params

    print(f"\nbest: {best_params} ({best_score:.3f})")
    return best_params, results