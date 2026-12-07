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

def evaluate(model, test_images):
    '''
    Param:
        model: keras.Model
        test_images: [(str, np.ndarray, np.ndarray)]
    Return:
        scores: dict
        A dictionary containing the evaluation scores of the model on the test set.
    
    Evaluates the model on the test set and returns the evaluation scores.
    '''
    return