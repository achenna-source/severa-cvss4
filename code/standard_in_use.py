"""Section 3.1 of the paper: three properties of CVSS v4.0 in use.
1. Sensitivity of the score to one metric, over all 104,976 base vectors.
2. Value of the NVD field baseScore against the CVSS-B score of the same base metrics (Table 1).
3. Rounding of the Red Hat cvss library against FIRST's validation set (optional: --reference reference-scores.txt,
   from FIRSTdotorg/cvss-resources).
Writes results/standard_in_use.json."""
import argparse, ast, collections, csv, gzip, itertools, json, math, os
import numpy as np
import cvss.cvss4 as cvss4
from cvss import CVSS4
from common import METRICS, NAMES, ROOT, band_of, provenance

LIBRARY = cvss4.final_rounding


def score(vector, first=True):
    """Score of a vector with FIRST's rounding, or with the library's default rounding."""
    cvss4.final_rounding = (lambda x: math.floor(x * 10 + 0.5) / 10) if first else LIBRARY
    return float(CVSS4(vector).base_score)


def differs(a, b):
    return abs(a - b) > 1e-9


ap = argparse.ArgumentParser()
ap.add_argument("--reference")
args = ap.parse_args()
rows = json.load(open(os.path.join(ROOT, "data", "cvss4_score_table.json"), encoding="utf-8"))["rows"]
table = {r[0]: r[1] for r in rows}
out = {}

# ---- 1. sensitivity
card = [len(v) for _, v in METRICS]
s = np.array([r[1] for r in rows]).reshape(card)
b = np.vectorize(band_of)(s)
pairs = changed = 0
largest = 0.0
per_metric = {}
for ax, m in enumerate(NAMES):
    n = c = 0
    for i, j in itertools.combinations(range(card[ax]), 2):
        n += s.size // card[ax]
        c += int((np.take(b, i, ax) != np.take(b, j, ax)).sum())
        largest = max(largest, float(np.abs(np.take(s, i, ax) - np.take(s, j, ax)).max()))
    per_metric[m] = round(100 * c / n, 1)
    pairs += n; changed += c
out["sensitivity"] = dict(vectors=s.size, scores=len(np.unique(s)), macrovectors=len({r[3] for r in rows}), pairs=pairs,
                          band_change_pct=round(100 * changed / pairs, 1), largest_change=round(largest, 1),
                          band_change_pct_per_metric=per_metric)

# ---- 2. published base score against CVSS-B
groups = collections.defaultdict(collections.Counter)
full = collections.Counter()
drops = []
cache = {}
for r in csv.DictReader(gzip.open(os.path.join(ROOT, "data", "published_v40.csv.gz"), "rt", encoding="utf-8")):
    p = dict(x.split(":") for x in r["vector"].split("/")[1:])
    base = "CVSS:4.0/" + "/".join("%s:%s" % (m, p[m]) for m in NAMES)
    pub, b_score = float(r["nvd_base_score"]), table[base]
    for g in (provenance(r["cna"]), "All"):
        t = groups[g]
        t["records"] += 1
        t["exploit_maturity_set"] += "E" in p
        t["score_differs"] += differs(pub, b_score)
        t["band_differs"] += band_of(pub) != band_of(b_score)
    if differs(pub, b_score):
        if r["vector"] not in cache:
            cache[r["vector"]] = (score(r["vector"]), score(r["vector"], first=False))
        with_first, with_library = cache[r["vector"]]
        if not differs(pub, with_first):
            full["equal_to_full_vector_score"] += 1
            drops.append(b_score - pub)
        elif not differs(pub, with_library):
            full["equal_to_library_rounding_only"] += 1
        else:
            full["unexplained"] += 1
out["published_scores"] = dict(groups={g: dict(t) for g, t in groups.items()}, explanation=dict(full),
                               median_drop=round(float(np.median(drops)), 1), smallest_drop=round(min(drops), 1))

# ---- 3. rounding
base_diff = sum(differs(score(v, first=False), t) for v, t in table.items())
out["rounding"] = dict(base_space_scores_changed=base_diff)
if args.reference:
    n = lib = first = 0
    for line in open(args.reference, encoding="utf-8"):
        if not line.startswith("{"):
            continue
        d = ast.literal_eval(line)
        if d["score"] == "error" or not {x.split(":")[0] for x in d["vector"].split("/")[1:]} <= set(NAMES):
            continue
        n += 1
        lib += differs(score(d["vector"], first=False), float(d["score"]))
        first += differs(score(d["vector"]), float(d["score"]))
    out["rounding"].update(reference_base_vectors=n, library_differs=lib, first_rounding_differs=first)

json.dump(out, open(os.path.join(ROOT, "results", "standard_in_use.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
