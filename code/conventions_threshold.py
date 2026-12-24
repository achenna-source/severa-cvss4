"""Post hoc: is the band difference a threshold effect? Score differences in points, and share of records just below 7.0."""
import collections, json, os
import numpy as np
import conventions_check as C
S, R, X = C.S, C.R, C.X
v0 = "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:L/VI:L/VA:L/SC:N/SI:N/SA:N"; print("LLL sans privilege: v4.0", S[v0], "| v3.1", C.sc("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:L"))
g = collections.defaultdict(list)
for r in R: g[C.name(r)].append(S[r["label_vector"]])
for k, v in g.items(): v = np.array(v); print(k, "score 6.9: %.1f%% | 6.5 a 6.9: %.1f%% | mediane %.1f" % (100 * np.mean(np.isclose(v, 6.9)), 100 * np.mean((v >= 6.5) & (v < 6.95)), np.median(v)))
def d(rows, key, f):
    a, b = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        k = key(r)
        if k: (a if C.vd(r) else b)[k].append(f(r))
    K = [k for k in a if k in b]; n = sum(len(a[k]) for k in K); return round(sum(len(a[k]) * (np.mean(b[k]) - np.mean(a[k])) for k in K) / n, 2)
key4 = lambda r: (C.w(r), C.s(r)["technicalImpact"], C.s(r)["automatable"]) if "technicalImpact" in C.s(r) and "automatable" in C.s(r) else None
A = [r for r in C.M if C.w(r) in C.ok]
for nm, rows, k in (("H4", A, key4), ("H5", R, C.prod), ("H6", R, C.nvd)):
    print(nm, "ecart de score (points CVSS)", d(rows, k, lambda r: S[r["label_vector"]]), "| High si seuil 6.5:", round(100 * d(rows, k, lambda r: S[r["label_vector"]] >= 6.5)), "| impact VC,VI ou VA High:", round(100 * d(rows, k, lambda r: any(m + ":H" in r["label_vector"] for m in ("VC", "VI", "VA")))))
