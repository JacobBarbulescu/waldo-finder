import numpy as np
import keras

def print_model_scores(models):
    '''
    Param:
        models: [{"history": keras.History, "params": ()}]

    Prints the evaluation scores for each model in the histories list.
    '''
    for model in models:
        print(f"Model with params {model['params']}:")
        for metric, value in model['history'].history.items():
            print(f"  {metric}: {value[-1]}")
        print()

def show_history(history):
    '''
    Param:
        history: keras.History

    Displays the training history of the model.
    '''
    return

def evaluate(model, images, mult=16):
    '''
    Param:
        model: keras.Model
        images: [(str, np.ndarray, np.ndarray)]
    Return:
        hit_rate: float  (fraction of images where the top prediction is on Waldo)
    '''
    hits = []
    for name, img, mask in images:
        # If no Waldo in this section, skip it
        if not mask.any():
            continue
        h, w = mask.shape
        H, W = -(-h // mult) * mult, -(-w // mult) * mult   # round up to a multiple of 16
        padded = np.zeros((H, W, 3), np.float32)
        padded[:h, :w] = img

        prob = model.predict(padded[None], verbose=0)[0, :h, :w, 0]
        y, x = np.unravel_index(np.argmax(prob), prob.shape)
        hits.append(float(mask[y, x]))

    return float(np.mean(hits)) if hits else 0.0