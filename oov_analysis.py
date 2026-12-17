# Measures the OOV problem on our corpus, with the same 5 folds as the evaluation.
#  - word OOV rate    : test words missing from the training vocabulary (a word model ignores them)
#  - subword OOV rate : test words that also have NO known character n-gram (cannot get any vector)
import os
from collections import Counter
import pandas as pd
from common import load_books, get_folds
from config import *

MIN_COUNT = 5        # same min_count as Word2Vec / FastText
MIN_N, MAX_N = 3, 6  # same n-gram sizes as FastText


def char_ngrams(word):
    w = f"<{word}>"
    return {w[i:i + n] for n in range(MIN_N, MAX_N + 1) for i in range(len(w) - n + 1)}


def main():
    books, labels, _ = load_books()
    rows = []
    for fold, (train_idx, test_idx) in enumerate(get_folds(labels), 1):
        counts = Counter(w for i in train_idx for s in books[i] for w in s)
        vocabulary = {w for w, c in counts.items() if c >= MIN_COUNT}
        known_ngrams = set()
        for w in vocabulary:
            known_ngrams |= char_ngrams(w)

        test_words = [w for i in test_idx for s in books[i] for w in s]
        oov = [w for w in test_words if w not in vocabulary]
        no_ngram = [w for w in oov if not (char_ngrams(w) & known_ngrams)]
        rows.append({"fold": fold,
                     "test_words": len(test_words),
                     "word_oov_rate": len(oov) / len(test_words),
                     "subword_oov_rate": len(no_ngram) / len(test_words)})

    report = pd.DataFrame(rows)
    mean = report.mean(numeric_only=True).to_dict()
    mean["fold"] = "mean"
    report = pd.concat([report, pd.DataFrame([mean])], ignore_index=True).round(4)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report.to_csv(os.path.join(RESULTS_DIR, "oov_report.csv"), index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
