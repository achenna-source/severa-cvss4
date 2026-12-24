"""Post hoc: the comparisons H4 to H6 with other outcomes (impact metrics, score, band cut at 6.5), with the same strata, weights and intervals."""
import json, os
import conventions as K
from common import ROOT
T, rows = K.T, K.rows
imp = lambda r: any(m + ":H" in r["label_vector"] for m in ("VC", "VI", "VA"))
OUT = {"High or Critical": lambda r: r["hi"], "any High impact": imp, "score of at least 6.5": lambda r: float(T.score[T.flat(r["y"])]) >= 6.45,
       "score (points x 100)": lambda r: float(T.score[T.flat(r["y"])])}
SETS = {"H4": (K.M4, K.ssvc, K.day), "H5": (rows, K.prod, K.prod), "H6": (rows, lambda r: r["nvd"], K.day)}
keep = [r["hi"] for r in rows]; res = {}
for o, f in OUT.items():
    v = [f(r) for r in rows]
    for r, x in zip(rows, v): r["hi"] = x
    for h, a in SETS.items(): res["%s|%s" % (h, o)] = K.compare(*a); print(h, o, res["%s|%s" % (h, o)], flush=True)
    for r, x in zip(rows, keep): r["hi"] = x
json.dump(res, open(os.path.join(ROOT, "results", "conventions_outcomes.json"), "w"), indent=1)
