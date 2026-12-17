# Representation 2: TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from common import evaluate, book_text


def build_features(train_books, test_books):
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform([book_text(b) for b in train_books])   # IDF learned on training books
    X_test = vectorizer.transform([book_text(b) for b in test_books])
    return X_train, X_test


def main():
    evaluate("TF-IDF", build_features)


if __name__ == "__main__":
    main()
