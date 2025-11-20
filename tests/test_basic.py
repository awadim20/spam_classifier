from spam_classifier.preprocessing import build_vectorizer, vectorize_data
from spam_classifier.training import train_model

def test_pipeline():
    texts = ["Win money now", "Meeting tomorrow at 10"]
    labels = [1, 0]
    vectorizer = build_vectorizer()
    X = vectorize_data(vectorizer, texts)
    model = train_model(X, labels)
    assert model is not None
