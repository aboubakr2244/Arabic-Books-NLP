# User interface: browse the corpus and visualise the results
# Run with:  streamlit run app.py
import glob, os
import pandas as pd
import streamlit as st
from config import *

st.set_page_config(page_title="Arabic book classification", layout="wide")
page = st.sidebar.radio("Page", ["Corpus", "Results"])

if page == "Corpus":
    st.title("Corpus (Hindawi / safahat.org)")
    if not os.path.exists(BOOKS_CSV):
        st.error(f"{BOOKS_CSV} not found. Run scrape_safahat.py first.")
        st.stop()
    books = pd.read_csv(BOOKS_CSV)

    c1, c2, c3 = st.columns(3)
    c1.metric("Books", len(books))
    c2.metric("Themes", books["theme"].nunique())
    c3.metric("Words", f"{books['n_words'].sum():,}")
    st.subheader("Books per theme")
    st.bar_chart(books.groupby("theme").size())

    theme = st.selectbox("Theme", ["all"] + sorted(books["theme"].unique()))
    shown = books if theme == "all" else books[books["theme"] == theme]
    st.dataframe(shown)

    titles = dict(zip(shown["book_id"], shown["title"]))
    book_id = st.selectbox("Open a book", list(titles), format_func=lambda i: f"{i} - {titles[i]}")
    theme_of_book = shown.loc[shown["book_id"] == book_id, "theme"].iloc[0]
    left, right = st.columns(2)
    for column, folder, label in [(left, RAW_DIR, "Raw text (start)"), (right, CLEAN_DIR, "Cleaned text (start)")]:
        path = os.path.join(folder, theme_of_book, f"{book_id}.txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                column.text_area(label, f.read()[:3000], height=300)

else:
    st.title("Results")
    files = [f for f in glob.glob(os.path.join(RESULTS_DIR, "*_results.csv")) if not f.endswith("all_results.csv")]
    if not files:
        st.error(f"No results in {RESULTS_DIR}/. Run run_all.py first.")
        st.stop()
    results = pd.concat((pd.read_csv(f) for f in sorted(files)), ignore_index=True)

    best = results.loc[results["f1"].idxmax()]
    st.success(f"Best: {best['representation']} + {best['classifier']} (F1 = {best['f1']:.3f})")
    st.dataframe(results.sort_values("f1", ascending=False))

    metric = st.selectbox("Metric", ["accuracy", "precision", "recall", "f1"], index=3)
    st.bar_chart(results.pivot(index="classifier", columns="representation", values=metric))

    st.subheader("Confusion matrix")
    confusion_files = glob.glob(os.path.join(RESULTS_DIR, "*_confusion.csv"))
    if confusion_files:
        confusion = pd.concat((pd.read_csv(f) for f in confusion_files), ignore_index=True)
        c1, c2 = st.columns(2)
        representation = c1.selectbox("Representation", sorted(confusion["representation"].unique()))
        classifier = c2.selectbox("Classifier", sorted(confusion["classifier"].unique()))
        part = confusion[(confusion["representation"] == representation) & (confusion["classifier"] == classifier)]
        st.dataframe(part.pivot(index="true_theme", columns="predicted_theme", values="count"))

    oov_path = os.path.join(RESULTS_DIR, "oov_report.csv")
    if os.path.exists(oov_path):
        st.subheader("OOV rates (test words without a vector)")
        st.dataframe(pd.read_csv(oov_path))
