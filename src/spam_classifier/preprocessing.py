from sklearn.feature_extraction.text import TfidfVectorizer

def build_vectorizer():
    return TfidfVectorizer(stop_words="english", max_features=5000)

def vectorize_data(vectorizer, texts):
    return vectorizer.fit_transform(texts)
