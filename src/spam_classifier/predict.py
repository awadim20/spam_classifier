from .training import load_model

def predict(texts, model_path):
    bundle = load_model(model_path)
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    X = vectorizer.transform(texts)
    return model.predict(X)
