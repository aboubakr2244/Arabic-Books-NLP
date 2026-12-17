# Arabic Book Thematic Classification (Hindawi / safahat.org)

Mini-project NLP, Master 2 HPC (USTHB). Compares Count Vectorizer, TF-IDF, Word2Vec and a
new OOV-robust representation (FastText) with the 5 classifiers of the reference article
(Sabri et al., 2022): SVM, Decision Tree, Random Forest, KNN, Logistic Regression.

## Run order

    py install 3.13
    py -3.13 -m venv .venv
    .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install --only-binary=:all: gensim

    <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    pip install -r requirements.txt
    python scrape_safahat.py      # all 8 themes -> data/raw/<theme>/<id>.txt + data/books.csv (needs internet, 1-2 h)
    python scrape_safahat.py 2    # OR only the 2 themes of student 2 (see table below)
    python clean_data.py          # -> data/clean/<theme>/<id>.txt (one sentence per line)
    python run_all.py             # -> results/*.csv  (all 4 representations + OOV report)
    streamlit run app.py          # user interface (corpus + results)

Quick test without scraping (fake books, results are meaningless):

    python make_sample_data.py
    DATA_DIR=data_sample RESULTS_DIR=results_sample python clean_data.py
    DATA_DIR=data_sample RESULTS_DIR=results_sample python run_all.py
    DATA_DIR=data_sample RESULTS_DIR=results_sample streamlit run app.py

You can also run one representation alone: `python count_vectorizer.py`, `python tfidf_classify.py`,
`python word2vec_classification.py`, `python fasttext_classification.py`.

## Files

| File                       | Role                                             | Owner     |
| -------------------------- | ------------------------------------------------ | --------- |
| config.py                  | themes, paths, number of books, folds, seed      | shared    |
| scrape_safahat.py          | collection of the corpus                         | shared    |
| clean_data.py              | the single Arabic preprocessing                  | shared    |
| common.py                  | data loading, 5 classifiers, evaluation protocol | shared    |
| count_vectorizer.py        | Count Vectorization                              | Student 1 |
| tfidf_classify.py          | TF-IDF                                           | Student 2 |
| word2vec_classification.py | Word2Vec (average of word vectors)               | Student 3 |
| fasttext_classification.py | new representation: FastText subwords            | Student 4 |
| oov_analysis.py            | OOV rate with and without subwords               | Student 4 |
| run_all.py, app.py         | run everything / user interface                  | shared    |

## Shared decisions

- Themes: 8 themes, 2 per student, 25 books each (the PDF: each student extracts at least
  2 themes, at least 25 books per theme). Slugs are those of https://www.safahat.org/books/.

  | Student | Themes (folder name = category on the site) |
  | ------- | ------------------------------------------- |
  | 1       | history (تاريخ), science (علوم)             |
  | 2       | philosophy (فلسفة), politics (سياسة)        |
  | 3       | novels (روايات), plays (مسرحيات)            |
  | 4       | criticism (نقد أدبي), poetry (شعر)          |

  Each student can collect only their themes with `python scrape_safahat.py <student number>`.
  To build the shared corpus, put all the `data/raw/<theme>/` folders in one `data/` folder and
  concatenate the `books.csv` files (same header), then run `clean_data.py` once.
  Check the printed `==> theme: N books` lines: every theme must reach 25.

- Text: first 10 chapters of each book (`MAX_CHAPTERS`), books under 5000 words are skipped,
  books that belong to two of our themes are skipped (ambiguous label).
- Preprocessing (same for everybody): remove diacritics and tatweel, unify alef (أإآ->ا),
  ى->ي, ة->ه, keep Arabic letters only, remove NLTK Arabic stopwords and 1-letter words.
  No stemming (it would hide the subword information used by the new representation).
- Protocol (same for everybody): 5-fold stratified cross-validation, random_state=42, every
  representation is fitted on the training folds only; metrics = accuracy and macro
  precision / recall / F1 (mean over folds, `f1_std` = std of F1).
- Result files: `results/<representation>_results.csv` with the columns
  representation, classifier, accuracy, precision, recall, f1, f1_std.

## New representation (Student 4): FastText

Options that satisfy the professor's constraints (no BERT, no contextual embeddings):

| Option                              | Advantage                                                                                                                                                                     | Drawback                                                  |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| **FastText** (chosen)               | direct fix of Word2Vec's OOV problem: unknown word = sum of its character n-grams; Arabic prefixes/suffixes are captured; same training as Word2Vec so the comparison is fair | slower to train; embeddings from a small corpus are noisy |
| TF-IDF on character n-grams         | very simple, no training                                                                                                                                                      | huge sparse vectors, no semantics                         |
| Arabic root/light stemming + TF-IDF | very Arabic-specific                                                                                                                                                          | stemmers make errors, unseen roots remain OOV             |

The choice must be confirmed by the group. To change it, only `fasttext_classification.py` changes.
`oov_analysis.py` measures the benefit: share of test words with no vector for a word model
(`word_oov_rate`) versus a subword model (`subword_oov_rate`).

## What was fixed when merging the 4 parts

1. Three incompatible datasets (3 chapters / book descriptions only / full text) -> one dataset.
2. Three different preprocessings (stemming or not, ة->ه or not) -> one `clean_data.py`.
3. Students 1-2 used Naive Bayes/LR/SVM and Student 3 added GaussianNB -> everybody uses the
   5 classifiers of the article.
4. Different protocols (pooled predictions vs mean of folds) -> one `evaluate()` in common.py.
5. Word2Vec: a book without any known word gave NaN -> returns a zero vector.
6. Scraper: re-running duplicated `books.csv`; ambiguous books got the label of the first theme
   crawled; possible endless loop at the end of a category; no User-Agent. All fixed.
7. FastText memory: default 2M n-gram buckets (800 MB) reduced to 200 000.
