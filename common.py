# Code shared by all representations: data loading, the 5 classifiers of the article,
# and the evaluation protocol (same folds, same models, same metrics for everybody).
import os
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from config import *

# The 5 classifiers compared in the reference article
CLASSIFIERS = {
    "SVM": SVC(kernel="linear"),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}


def load_books():
    """Returns (books, labels, ids). A book is a list of sentences; a sentence is a list of words."""
    books, labels, ids = [], [], []
    for theme in sorted(os.listdir(CLEAN_DIR)):
        for name in sorted(os.listdir(os.path.join(CLEAN_DIR, theme))):
            with open(os.path.join(CLEAN_DIR, theme, name), encoding="utf-8") as f:
                books.append([line.split() for line in f if line.strip()])
            labels.append(theme)
            ids.append(name.replace(".txt", ""))
    return books, np.array(labels), ids


def book_text(book):
    """The whole book as one string (used by Count Vectorizer and TF-IDF)."""
    return " ".join(word for sentence in book for word in sentence)


def get_folds(labels):
    """Same 5 stratified folds for every representation."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(labels)), labels))


def average_vector(model, book, use_oov):
    """Vector of a book = average of the vectors of its words.
    use_oov=False : words unknown to the model are ignored (Word2Vec)
    use_oov=True  : unknown words get a vector built from their character n-grams (FastText)"""
    counts = Counter(word for sentence in book for word in sentence)
    vectors, weights = [], []
    for word, count in counts.items():
        if use_oov or word in model.wv.key_to_index:
            vectors.append(model.wv[word])
            weights.append(count)
    if not vectors:
        return np.zeros(model.vector_size)
    return np.average(vectors, axis=0, weights=weights)


def evaluate(representation, build_features):
    """5-fold stratified cross-validation of the 5 classifiers.
    build_features(train_books, test_books) -> (X_train, X_test); it is fitted on the
    training books only, so nothing from the test books leaks into the representation."""
    books, labels, _ = load_books()
    themes = sorted(set(labels))
    print(f"[{representation}] {len(books)} books, themes: {dict(pd.Series(labels).value_counts())}")

    scores = {name: [] for name in CLASSIFIERS}
    matrices = {name: np.zeros((len(themes), len(themes)), dtype=int) for name in CLASSIFIERS}

    for fold, (train_idx, test_idx) in enumerate(get_folds(labels), 1):
        X_train, X_test = build_features([books[i] for i in train_idx],
                                         [books[i] for i in test_idx])
        y_train, y_test = labels[train_idx], labels[test_idx]
        for name, classifier in CLASSIFIERS.items():
            pred = clone(classifier).fit(X_train, y_train).predict(X_test)
            scores[name].append([
                accuracy_score(y_test, pred),
                precision_score(y_test, pred, average="macro", zero_division=0),
                recall_score(y_test, pred, average="macro", zero_division=0),
                f1_score(y_test, pred, average="macro", zero_division=0),
            ])
            matrices[name] += confusion_matrix(y_test, pred, labels=themes)
        print(f"  fold {fold}/{N_FOLDS} done")

    rows, confusion_rows = [], []
    for name, s in scores.items():
        s = np.array(s)
        rows.append({"representation": representation, "classifier": name,
                     "accuracy": s[:, 0].mean(), "precision": s[:, 1].mean(),
                     "recall": s[:, 2].mean(), "f1": s[:, 3].mean(), "f1_std": s[:, 3].std()})
        for i, true_theme in enumerate(themes):
            for j, predicted_theme in enumerate(themes):
                confusion_rows.append({"representation": representation, "classifier": name,
                                       "true_theme": true_theme, "predicted_theme": predicted_theme,
                                       "count": int(matrices[name][i, j])})

    results = pd.DataFrame(rows).round(4)
    prefix = representation.lower().replace(" ", "_").replace("-", "_")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results.to_csv(os.path.join(RESULTS_DIR, f"{prefix}_results.csv"), index=False)
    pd.DataFrame(confusion_rows).to_csv(os.path.join(RESULTS_DIR, f"{prefix}_confusion.csv"), index=False)
    print(results.to_string(index=False))
    return results
