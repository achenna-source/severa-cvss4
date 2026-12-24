"""RQ3: transfer matrix between scoring sources, transfer loss and day-clustered intervals (PROTOCOL.md, addendum of 2026-12-24).
Usage: python transfer_analysis.py tfidf|deberta. Writes results/transfer_<model>.json."""
import collections, glob, json, os, re, sys
import numpy as np
from common import NAMES, ROOT, ScoreTable, load_rows, weakness

model = sys.argv[1]; G = ["VulDB", "VulnCheck", "GitHub", "Other"]; SRC = G + ["Mixture"]
T = ScoreTable(); rows = load_rows(); train = [r for r in rows if r["split2"] == "train"]; test = [r for r in rows if r["split2"] == "test"]
flat = lambda Y: np.asarray(Y, np.int64) @ T.radix
ids = np.array([r["id"] for r in test]); y = flat([r["y"] for r in test]); g = np.array([G.index(r["prov"]) for r in test])
day = np.unique([r["published"][:10] for r in test], return_inverse=True)[1]
R = {}; seeds = collections.defaultdict(list); dev_acc = {}; loss = {}; train_ids = {}
acc = {q: {s: 0 for s in SRC} for q in ("band", "exact", "mae", "metric")}; spread = {}
dev = [r for r in rows if r["split2"] == "dev"]; yd = flat([r["y"] for r in dev]); gd = np.array([G.index(r["prov"]) for r in dev])
for s in SRC:
    per = []
    files = sorted(glob.glob(os.path.join(ROOT, "results", "transfer", "%s_%s_s*.npz" % ("tfidf" if model == "tfidf" else "transfer", s))))
    for f in files:
        z = np.load(f); k = int(re.search(r"_s(\d+)\.npz", f)[1]); assert (z["test_ids"] == ids).all(); train_ids[s, k] = z["train_ids"]
        P = z["pred"] if model == "tfidf" else np.stack([z["test_" + m].argmax(1) for m in NAMES], 1)
        p = flat(P); b = (T.band[p] == T.band[y]).astype(float); seeds[s].append(k)
        acc["band"][s] = acc["band"][s] + b; acc["exact"][s] = acc["exact"][s] + (p == y); acc["mae"][s] = acc["mae"][s] + np.abs(T.score[p] - T.score[y])
        acc["metric"][s] = acc["metric"][s] + (P == np.array([r["y"] for r in test])).mean(1); per.append([100 * b[g == t].mean() for t in range(4)])
        if model != "tfidf":
            pd = flat(np.stack([z["dev_" + m].argmax(1) for m in NAMES], 1)); dev_acc["%s_%d" % (s, k)] = [round(100 * float((T.band[pd] == T.band[yd])[gd == t].mean()), 1) for t in range(4)]
            loss["%s_%d" % (s, k)] = [round(float(x), 3) for x in z["loss"][[0, -1]]]
    for q in acc:
        acc[q][s] = acc[q][s] / len(files)
    spread[s] = np.std(per, 0, ddof=1).round(1).tolist() if len(per) > 1 else None
R["draws"] = {s: len(v) for s, v in seeds.items()}; R["sd_over_draws"] = spread; R["dev_band"] = dev_acc; R["loss_first_last"] = loss
R["matrix"] = {q: {s: [round(float((1 if q == "mae" else 100) * acc[q][s][g == t].mean()), 2) for t in range(4)] for s in SRC} for q in acc}
ref = {}
for t, name in enumerate(G):
    tr = flat([r["y"] for r in train if r["prov"] == name]); mb = np.bincount(T.band[tr]).argmax(); v, c = np.unique(tr, return_counts=True); mv = v[c.argmax()]
    ref[name] = dict(n=int((g == t).sum()), majority_band=round(100 * float((T.band[y[g == t]] == mb).mean()), 1), majority_vector_exact=round(100 * float((y[g == t] == mv).mean()), 1))
R["reference"] = ref
rng = np.random.default_rng(0)


def losses(q, use, mask=None, n_boot=2000):
    """Transfer loss per target and overall; days resampled within each target."""
    mask = np.ones(len(y), bool) if mask is None else mask; A = {s: acc[q][G[s]] for s in use}; pt, bt = [], []
    for t in use:
        m = mask & (g == t); d = np.unique(day[m], return_inverse=True)[1]; n = np.bincount(d).astype(float)
        diff = A[t][m] - np.mean([A[s][m] for s in use if s != t], 0); S = np.bincount(d, weights=diff)
        J = rng.integers(0, len(n), (n_boot, len(n))); pt.append(diff.mean()); bt.append(S[J].sum(1) / n[J].sum(1))
    bt = np.array(bt); f = lambda x, b: [round(100 * float(x), 1)] + [round(100 * float(z), 1) for z in np.percentile(b, [2.5, 97.5])]
    return dict({G[t]: f(pt[i], bt[i]) for i, t in enumerate(use)}, overall=f(np.mean(pt), bt.mean(0)), n=int((mask & np.isin(g, use)).sum()))


R["loss_band"] = losses("band", [0, 1, 2, 3]); R["loss_exact"] = losses("exact", [0, 1, 2, 3])
R["loss_band_without_VulDB"] = losses("band", [1, 2, 3]); R["loss_exact_without_VulDB"] = losses("exact", [1, 2, 3])
first = lambda r: weakness(r["cwe_input"]) or "none"
C = {n: collections.Counter(first(r) for r in train if r["prov"] == n) for n in G}
R["shared_cwes"] = sorted(c for c in C["VulDB"] if all(C[n][c] >= 20 for n in G) and c != "none")
sh = np.array([first(r) in R["shared_cwes"] for r in test]); R["loss_band_shared_CWE"] = losses("band", [0, 1, 2, 3], sh)
R["shared_n"] = [int((sh & (g == t)).sum()) for t in range(4)]
# mixture against the in-source model
R["mixture_minus_in_source"] = {n: round(100 * float((acc["band"]["Mixture"] - acc["band"][n])[g == t].mean()), 1) for t, n in enumerate(G)}
if model != "tfidf":
    same = [np.array_equal(train_ids[s, k], np.load(os.path.join(ROOT, "results", "transfer", "tfidf_%s_s%d.npz" % (s, k)))["train_ids"]) for s, k in train_ids if os.path.exists(os.path.join(ROOT, "results", "transfer", "tfidf_%s_s%d.npz" % (s, k)))]
    R["same_draws_as_tfidf"] = [sum(same), len(same)]
json.dump(R, open(os.path.join(ROOT, "results", "transfer_%s.json" % model), "w"), indent=1)
for k, v in R.items():
    print(k, json.dumps(v))
