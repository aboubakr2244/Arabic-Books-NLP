# Representation 4 (new): FastText = Word2Vec + character n-grams ("subwords")
#
# Why it answers the project requirements:
# - OOV: a word is the sum of its character n-grams (3 to 6 letters). A word never seen
#   in training (e.g. "والمعارك") still shares n-grams with known words ("المعركه", "معارك"),
#   so it gets a useful vector instead of being ignored like in Word2Vec.
# - Arabic: Arabic is very rich in morphology (prefixes و/ال/ب/ل..., suffixes ها/ون/ات...),
#   so the same word appears in many surface forms. N-grams capture these affixes and roots.
# - Not BERT, not contextual: static embeddings, same training as Word2Vec (fair comparison).
import numpy as np
from gensim.models import FastText
from common import evaluate, average_vector

VECTOR_SIZE = 100


def build_features(train_books, test_books):
    # FastText is trained on the training books only
    sentences = [s for book in train_books for s in book]
    model = FastText(sentences=sentences, vector_size=VECTOR_SIZE, window=5,
                     min_count=5, sg=1, min_n=3, max_n=6,
                     bucket=200000,        # number of n-gram buckets (default 2M uses 800 MB of RAM)
                     workers=4, seed=42)
    # use_oov=True : the words of the test books that are unknown get a vector from their n-grams
    X_train = np.array([average_vector(model, b, use_oov=True) for b in train_books])
    X_test = np.array([average_vector(model, b, use_oov=True) for b in test_books])
    return X_train, X_test


def main():
    evaluate("FastText", build_features)


if __name__ == "__main__":
    main()
