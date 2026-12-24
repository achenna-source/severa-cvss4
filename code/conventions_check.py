"""Independent recomputation of H4, H5 and H6 (plain loops), and paired v3.1 comparison: same CVE rated by its CNA and by the NVD (post hoc)."""
import collections, json, os, random
from cvss import CVSS3
from common import ROOT, weakness
P = lambda *a: os.path.join(ROOT, *a); S = {r[0]: r[1] for r in json.load(open(P("data", "cvss4_score_table.json")))["rows"]}
X = {d["id"]: d for d in map(json.loads, open(P("data", "context.jsonl"), encoding="utf-8"))}; R = [json.loads(l) for l in open(P("data", "splits.jsonl"), encoding="utf-8")]
vd = lambda r: r["cna"] == "cna@vuldb.com"; hi = lambda r: S[r["label_vector"]] >= 7; w = lambda r: weakness(r["cwe_input"]); SEEN = {"CWE-79", "CWE-89", "CWE-22", "CWE-78"}; M = [r for r in R if not SEEN & set(r["cwe_input"] or [])]; nvd = lambda r: X[r["id"]]["v31_other"].get("nvd@nist.gov")
def diff(rows, key):
    a, b = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        k = key(r)
        if k: (a if vd(r) else b)[k].append(hi(r))
    K = [k for k in a if k in b]; n = sum(len(a[k]) for k in K)
    return round(100 * sum(len(a[k]) * (sum(b[k]) / len(b[k]) - sum(a[k]) / len(a[k])) for k in K) / n, 1), len(K), n
ca, cb = (collections.Counter(w(r) for r in M if vd(r) == q) for q in (True, False)); ok = {k for k in ca if k and ca[k] >= 20 and cb[k] >= 20}
s = lambda r: X[r["id"]]["ssvc"]
print("H4", diff([r for r in M if w(r) in ok], lambda r: (w(r), s(r)["technicalImpact"], s(r)["automatable"]) if "technicalImpact" in s(r) and "automatable" in s(r) else None))
def prod(r):
    for v, p in X[r["id"]]["affected"]:
        if p and p not in ("n/a", "unknown"): return v, p
print("H5", diff(R, prod)); print("H6", diff(R, nvd))
name = lambda r: {"cna@vuldb.com": "VulDB", "disclosure@vulncheck.com": "VulnCheck", "security-advisories@github.com": "GitHub"}.get(r["cna"], "Other")
f = collections.defaultdict(list); cache = {}
def sc(v):
    if v not in cache: cache[v] = float(CVSS3(v).base_score)
    return cache[v]
for r in R:
    if r["v31_input"] and nvd(r): f[name(r)].append((sc(r["v31_input"]), sc(nvd(r)), S[r["label_vector"]]))
for k, v in f.items():
    n = len(v); d = sorted(a - b for a, b, _ in v)
    print("meme CVE, v3.1", k, n, "High+ CNA %.1f%% | High+ NVD %.1f%% | CNA plus bas %.1f%% | plus haut %.1f%% | egal %.1f%% | ecart median %.1f" % (100 * sum(a >= 7 for a, b, _ in v) / n, 100 * sum(b >= 7 for a, b, _ in v) / n, 100 * sum(x < 0 for x in d) / n, 100 * sum(x > 0 for x in d) / n, 100 * sum(x == 0 for x in d) / n, d[n // 2]))
n = collections.Counter((name(r), r["published"][:4]) for r in R if nvd(r)); t = collections.Counter((name(r), r["published"][:4]) for r in R)
print("part avec avis NVD v3.1 par an", {k: round(100 * n[k] / t[k]) for k in sorted(t)})
m = collections.Counter(r["published"][:7] for r in R if nvd(r)); q = collections.Counter(r["published"][:7] for r in R); print({k: round(100 * m[k] / q[k]) for k in sorted(q) if k >= "2026"})
