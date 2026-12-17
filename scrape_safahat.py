# Step 1: collect books from safahat.org (run this on your own machine)
# Output: data/raw/<theme>/<book_id>.txt and data/books.csv
import os, re, time, csv
import requests
from bs4 import BeautifulSoup
from config import *

BASE = "https://www.safahat.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (student NLP project)"}


def get_soup(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.encoding = "utf-8"
    time.sleep(DELAY)
    return BeautifulSoup(r.text, "html.parser")


def get_book_ids(slug, page):
    """Book ids found on one page of a category listing."""
    url = f"{BASE}/books/categories/{slug}/"
    if page > 1:
        url += f"{page}/"
    soup = get_soup(url)
    ids = []
    for a in soup.find_all("a", href=True):
        m = re.search(r"/books/(\d{5,})/?$", a["href"])   # .../books/13808161/
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids


def get_book_info(book_id):
    """Returns (title, chapter numbers, themes of our corpus the book belongs to)."""
    soup = get_soup(f"{BASE}/books/{book_id}/")
    title = soup.find("title").text.split("|")[0].strip()
    chapters = set()
    for a in soup.find_all("a", href=True):
        m = re.search(rf"/books/{book_id}/(\d+)/?$", a["href"])   # .../books/ID/3/
        if m:
            chapters.add(int(m.group(1)))
    # The side menu links to every category once; a second link = the book is in that category
    themes = {label for label, slug in THEMES.items()
              if len(soup.find_all("a", href=re.compile(rf"/categories/{slug}/?$"))) > 1}
    return title, sorted(chapters)[:MAX_CHAPTERS], themes


def get_book_text(book_id, chapters):
    paragraphs = []
    for n in chapters:
        page = get_soup(f"{BASE}/books/{book_id}/{n}/")
        for p in page.find_all("p"):
            t = p.get_text(" ", strip=True)
            if t and "هنداوي" not in t:      # remove the footer sentences of the site
                paragraphs.append(t)
    return "\n".join(paragraphs)


def save_books_csv(rows):
    with open(BOOKS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["book_id", "title", "theme", "n_words"])
        writer.writerows(rows)


def main(selected=None):
    """Collects the themes in `selected` (default: all the themes of config.py)."""
    themes_to_scrape = {t: THEMES[t] for t in (selected or THEMES)}
    os.makedirs(DATA_DIR, exist_ok=True)
    rows = []
    if os.path.exists(BOOKS_CSV):     # keep the books of the themes we do not scrape now
        with open(BOOKS_CSV, encoding="utf-8") as f:
            rows = [r for r in list(csv.reader(f))[1:] if r[2] not in themes_to_scrape]
    seen = set()
    for theme, slug in themes_to_scrape.items():
        os.makedirs(os.path.join(RAW_DIR, theme), exist_ok=True)
        saved, page = 0, 1
        while saved < BOOKS_PER_THEME:
            ids = get_book_ids(slug, page)
            if not ids or all(i in seen for i in ids):   # end of the category
                print("No more books for", theme)
                break
            for book_id in ids:
                if saved >= BOOKS_PER_THEME:
                    break
                if book_id in seen:
                    continue
                seen.add(book_id)
                title, chapters, themes = get_book_info(book_id)
                if themes - {theme}:      # also in another of our themes -> ambiguous label
                    print("skip (several themes):", book_id, title)
                    continue
                path = os.path.join(RAW_DIR, theme, f"{book_id}.txt")
                if os.path.exists(path):  # already downloaded
                    with open(path, encoding="utf-8") as old:
                        text = old.read()
                else:
                    text = get_book_text(book_id, chapters)
                n_words = len(text.split())
                if n_words < MIN_WORDS:
                    print("skip (too short):", book_id, title)
                    continue
                with open(path, "w", encoding="utf-8") as out:
                    out.write(text)
                rows.append([book_id, title, theme, n_words])
                saved += 1
                print(f"[{theme}] {saved}/{BOOKS_PER_THEME} {title} ({n_words} words)")
            page += 1
        save_books_csv(rows)              # saved after each theme
        print(f"==> {theme}: {saved} books")


if __name__ == "__main__":
    import sys
    # python scrape_safahat.py        -> all 8 themes
    # python scrape_safahat.py 2      -> only the 2 themes of student 2
    student = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(STUDENTS[student] if student else None)
