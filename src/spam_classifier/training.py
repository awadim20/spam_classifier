from sklearn.linear_model import LogisticRegression
import joblib

def train_model(X, y):
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model

def save_model(model, vectorizer, path):
    joblib.dump({"model": model, "vectorizer": vectorizer}, path)

def load_model(path):
    return joblib.load(path)
