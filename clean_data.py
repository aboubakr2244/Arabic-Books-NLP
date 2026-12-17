# Step 2: clean the raw books  ->  clean/<theme>/<book_id>.txt (one sentence per line)
# This is the ONE preprocessing used by every representation.
import os, re
import nltk
from nltk.corpus import stopwords
from config import *

nltk.download("stopwords", quiet=True)


def normalize(text):
    text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text)   # diacritics + tatweel
    text = re.sub(r"[أإآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


STOPWORDS = set(normalize(w) for w in stopwords.words("arabic"))


def preprocess_sentence(sentence):
    sentence = normalize(sentence)
    sentence = re.sub(r"[^\u0621-\u064A\s]", " ", sentence)   # keep Arabic letters only
    tokens = sentence.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def preprocess_book(text):
    sentences = re.split(r"[.!?؟؛\n]+", text)
    result = []
    for s in sentences:
        tokens = preprocess_sentence(s)
        if len(tokens) >= 3:
            result.append(tokens)
    return result


def main():
    for theme in sorted(os.listdir(RAW_DIR)):
        os.makedirs(os.path.join(CLEAN_DIR, theme), exist_ok=True)
        n_books, n_tokens = 0, 0
        for name in sorted(os.listdir(os.path.join(RAW_DIR, theme))):
            with open(os.path.join(RAW_DIR, theme, name), encoding="utf-8") as f:
                sentences = preprocess_book(f.read())
            with open(os.path.join(CLEAN_DIR, theme, name), "w", encoding="utf-8") as out:
                for tokens in sentences:
                    out.write(" ".join(tokens) + "\n")
            n_books += 1
            n_tokens += sum(len(s) for s in sentences)
        print(f"{theme}: {n_books} books, {n_tokens} tokens")


if __name__ == "__main__":
    main()
