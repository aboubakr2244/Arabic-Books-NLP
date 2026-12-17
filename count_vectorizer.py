# Representation 1: Count Vectorization (Bag of Words / word counts)
from sklearn.feature_extraction.text import CountVectorizer
from common import evaluate, book_text


def build_features(train_books, test_books):
    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform([book_text(b) for b in train_books])   # vocabulary = training books
    X_test = vectorizer.transform([book_text(b) for b in test_books])
    return X_train, X_test


def main():
    evaluate("Count Vectorizer", build_features)


if __name__ == "__main__":
    main()
