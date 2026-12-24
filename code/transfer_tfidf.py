"""RQ3, TF-IDF: train on 2,000 records of one source, test on every source (description + CWE only).
Usage: python transfer_tfidf.py <first draw> <last draw>. Writes results/transfer/tfidf_<source>_s<draw>.npz (predicted indices)."""
import os, sys, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
from common import ROOT, load_rows

SOURCES = ["VulDB", "VulnCheck", "GitHub", "Other", "Mixture"]


def draw(train, source, seed):
    """Same draws as kaggle/k_transfer/run.py."""
    rng = np.random.default_rng([seed, SOURCES.index(source)])
    pool = lambda s: np.array([i for i, r in enumerate(train) if r["prov"] == s])
    if source == "Mixture":
        return np.concatenate([rng.permutation(pool(s))[:500] for s in SOURCES[:4]])
    return rng.permutation(pool(source))[:2000]


if __name__ == "__main__":
    rows = load_rows()
    train = [r for r in rows if r["split2"] == "train"]; test = [r for r in rows if r["split2"] == "test"]
    del rows
    text = lambda r: "CWE: %s\nDescription: %s" % (", ".join(r["cwe_input"]) or "unknown", r["description"])
    T = [text(r) for r in test]; out = os.path.join(ROOT, "results", "transfer"); os.makedirs(out, exist_ok=True)
    for seed in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        for source in SOURCES:
            f = os.path.join(out, "tfidf_%s_s%d.npz" % (source, seed))
            if os.path.exists(f):
                continue
            t0 = time.time(); ix = draw(train, source, seed); D = [text(train[i]) for i in ix]; Y = np.array([train[i]["y"] for i in ix])
            V = [TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32),
                 TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000, sublinear_tf=True, dtype=np.float32)]
            X = hstack([v.fit_transform(D) for v in V]).tocsr(); Z = hstack([v.transform(T) for v in V]).tocsr()
            P = np.zeros((len(T), 11), np.int8)
            for j in range(11):
                P[:, j] = Y[0, j] if len(set(Y[:, j])) == 1 else LogisticRegression(C=4, max_iter=300).fit(X, Y[:, j]).predict(Z)
            np.savez_compressed(f, train_ids=np.array([train[i]["id"] for i in ix]), test_ids=np.array([r["id"] for r in test]), pred=P)
            print(source, seed, X.shape, "%.0f s" % (time.time() - t0), flush=True)
