# Representation 3: Word2Vec (skip-gram), book vector = average of its word vectors
import numpy as np
from gensim.models import Word2Vec
from common import evaluate, average_vector

VECTOR_SIZE = 100


def build_features(train_books, test_books):
    # Word2Vec is trained on the training books only
    sentences = [s for book in train_books for s in book]
    model = Word2Vec(sentences=sentences, vector_size=VECTOR_SIZE, window=5,
                     min_count=5, sg=1, workers=4, seed=42)
    X_train = np.array([average_vector(model, b, use_oov=False) for b in train_books])
    X_test = np.array([average_vector(model, b, use_oov=False) for b in test_books])
    return X_train, X_test


def main():
    evaluate("Word2Vec", build_features)


if __name__ == "__main__":
    main()
