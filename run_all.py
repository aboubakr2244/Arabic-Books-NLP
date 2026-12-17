# Step 3: evaluate the 4 representations with the same protocol and merge the results
import glob, os
import pandas as pd
import count_vectorizer, tfidf_classify, word2vec_classification, fasttext_classification, oov_analysis
from config import *

for module in [count_vectorizer, tfidf_classify, word2vec_classification, fasttext_classification]:
    module.main()
oov_analysis.main()

files = [f for f in glob.glob(os.path.join(RESULTS_DIR, "*_results.csv")) if not f.endswith("all_results.csv")]
all_results = pd.concat((pd.read_csv(f) for f in sorted(files)), ignore_index=True)
all_results.to_csv(os.path.join(RESULTS_DIR, "all_results.csv"), index=False)
print("\n=== ALL RESULTS ===")
print(all_results.to_string(index=False))
