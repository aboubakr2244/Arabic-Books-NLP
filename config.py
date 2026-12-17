import os

# Folder that contains raw/, clean/ and books.csv (change with: DATA_DIR=data_sample python ...)
DATA_DIR = os.environ.get("DATA_DIR", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")        # raw/<theme>/<book_id>.txt
CLEAN_DIR = os.path.join(DATA_DIR, "clean")    # clean/<theme>/<book_id>.txt (one sentence per line)
BOOKS_CSV = os.path.join(DATA_DIR, "books.csv")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")

# label (folder name)  ->  category slug on safahat.org   (8 themes = 2 per student)
THEMES = {
    "history": "history",              # تاريخ
    "science": "science",              # علوم
    "philosophy": "philosophy",        # فلسفة
    "politics": "politics",            # سياسة
    "novels": "novels",                # روايات
    "plays": "plays",                  # مسرحيات
    "criticism": "literary.criticism", # نقد أدبي
    "poetry": "poetry",                # شعر
}
# Themes of each student (python scrape_safahat.py <student number> collects only these)
STUDENTS = {
    1: ["history", "science"],
    2: ["philosophy", "politics"],
    3: ["novels", "plays"],
    4: ["criticism", "poetry"],
}
BOOKS_PER_THEME = 25   # the project requires at least 25
MAX_CHAPTERS = 10      # we keep the first chapters of each book (faster scraping and training)
MIN_WORDS = 5000       # ignore very short books
DELAY = 1              # seconds between two requests

# Evaluation protocol shared by ALL representations
N_FOLDS = 5
SEED = 42
