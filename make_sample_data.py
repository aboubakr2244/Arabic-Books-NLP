# Only for TESTING the pipeline: creates fake Arabic books in data_sample/ (no scraping)
# Run the pipeline on it with:  DATA_DIR=data_sample RESULTS_DIR=results_sample python clean_data.py ...
import os, random, csv
random.seed(0)
words = {
 "history": "حرب دولة ملك جيش معركة فتح عصر حكم سلطان امبراطورية قائد مدينة قبيلة خليفة ثورة عهد غزو سلالة حضارة قلعة وزير شعب عاصمة".split(),
 "science": "ذرة طاقة خلية تجربة معادلة كوكب ضوء جزيء نظرية قوة حرارة كتلة مجرة نبات جينات اشعاع مختبر سرعة ضغط عنصر موجة كهرباء دماغ".split(),
 "philosophy": "عقل وجود حقيقة معرفة اخلاق فكر ميتافيزيقا حرية وعي منطق جوهر ذات مفهوم قيم لغة تأويل فيلسوف مثال شك علة جدل حدس سؤال".split(),
}
shared = "انسان حياة عالم مجتمع زمن فكرة سبب نتيجة مرحلة مجال موضوع اثر".split()
stop = "في من على إلى عن هذا التي الذي كان ثم قد لا ما هو هي كل بين".split()
prefixes = ["", "", "", "ال", "و", "ب", "ل", "وال"]   # Arabic clitics -> creates unseen word forms (OOV)
os.makedirs("data_sample/raw", exist_ok=True)
with open("data_sample/books.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["book_id", "title", "theme", "n_words"])
    n = 0
    for theme in words:
        os.makedirs(f"data_sample/raw/{theme}", exist_ok=True)
        others = [x for t in words if t != theme for x in words[t]]
        for b in range(30):
            n += 1
            lines = []
            for _ in range(400):
                sent = []
                for _ in range(10):
                    r = random.random()
                    word = (random.choice(words[theme]) if r < .35 else
                            random.choice(others) if r < .5 else
                            random.choice(shared) if r < .7 else random.choice(stop))
                    if word not in stop:
                        word = random.choice(prefixes) + word
                    sent.append(word)
                lines.append(" ".join(sent) + "ً .")
            open(f"data_sample/raw/{theme}/{1000+n}.txt", "w", encoding="utf-8").write("\n".join(lines) + " 123 abc")
            w.writerow([1000+n, f"book {n}", theme, 4000])
