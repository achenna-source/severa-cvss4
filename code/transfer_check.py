"""Independent recomputation of the RQ3 losses per seed, and description of the impact metrics by source and CWE."""
import collections, json, os
import numpy as np
from common import ROOT
P = lambda *a: os.path.join(ROOT, *a); O = {"AV": "NALP", "AC": "LH", "AT": "NP", "PR": "NLH", "UI": "NPA"}
CNA = {"cna@vuldb.com": "VulDB", "disclosure@vulncheck.com": "VulnCheck", "security-advisories@github.com": "GitHub"}
S = {r[0]: r[1] for r in json.load(open(P("data", "cvss4_score_table.json")))["rows"]}
band = lambda v: sum(S[v] >= x for x in (0.1, 4, 7, 9))
rows = {r["id"]: r for r in map(json.loads, open(P("data", "splits.jsonl"), encoding="utf-8"))}; G = ["VulDB", "VulnCheck", "GitHub", "Other"]
M = ["AV", "AC", "AT", "PR", "UI", "VC", "VI", "VA", "SC", "SI", "SA"]
for k in (1, 2, 3):
    A = {}
    for s in G:
        z = np.load(P("results", "transfer", "transfer_%s_s%d.npz" % (s, k))); ix = [z["test_" + m].argmax(1) for m in M]; c = collections.defaultdict(list)
        for i, cve in enumerate(z["test_ids"]):
            r = rows[str(cve)]; v = "CVSS:4.0/" + "/".join("%s:%s" % (m, O.get(m, "HLN")[ix[j][i]]) for j, m in enumerate(M))
            c[CNA.get(r["cna"], "Other")].append(band(v) == band(r["label_vector"]))
        for t in G: A[s, t] = 100 * np.mean(c[t])
    l = lambda U: np.mean([A[t, t] - np.mean([A[s, t] for s in U if s != t]) for t in U])
    print("graine", k, "perte 4 sources %.1f | sans VulDB %.1f" % (l(G), l(G[1:])))
f = lambda r, V: tuple(dict(x.split(":") for x in r[V].split("/")[1:])[m] for m in (("VC", "VI", "VA") if V == "label_vector" else ("C", "I", "A")))
for cwe in (None, "CWE-79", "CWE-89", "CWE-22", "CWE-78"):
    o = {}
    for t in G:
        R = [r for r in rows.values() if CNA.get(r["cna"], "Other") == t and (cwe is None or cwe in r["cwe_input"][:1])]; W = [r for r in R if r["v31_input"]]
        o[t] = (len(R), "v4 LLL %.0f%%" % (100 * np.mean([f(r, "label_vector") == ("L", "L", "L") for r in R])), "v3.1 LLL %.0f%%" % (100 * np.mean([f(r, "v31_input") == ("L", "L", "L") for r in W])) if W else "-", "bande mediane %d" % np.median([band(r["label_vector"]) for r in R]))
    print(cwe or "tous", o)
