"""RQ1 (content of the published score over time) and RQ2 (agreement between CNAs at equal v3.1 vector).
Writes results/sources_rq1_rq2.json. Protocol: PROTOCOL.md, addendum of 2026-12-24."""
import collections, csv, gzip, itertools, json, os, time
import numpy as np
from common import NAMES, ROOT, ScoreTable, band_of, load_rows

T = ScoreTable(); rows = load_rows(); by_id = {r["id"]: r for r in rows}
for r in rows:
    r["k"] = T.flat(r["y"]); r["b"] = int(T.band[r["k"]])
out = {}
# ---------------- RQ1
month = collections.defaultdict(collections.Counter); same = collections.defaultdict(collections.Counter); values = collections.Counter()
for p in csv.DictReader(gzip.open(os.path.join(ROOT, "data", "published_v40.csv.gz"), "rt", encoding="utf-8")):
    r = by_id[p["id"]]; e = dict(x.split(":") for x in p["vector"].split("/")[1:]).get("E", "X"); pb = band_of(float(p["nvd_base_score"]))
    c = month[r["published"][:7], r["prov"]]; c["n"] += 1; c["E"] += e != "X"; c["band"] += pb != r["b"]
    values[r["prov"], e] += 1; same[r["k"]][pb] += 1
pairs = lambda n: n * (n - 1) / 2
multi = [c for c in same.values() if len(c) > 1]
out["rq1"] = dict(
    monthly={"%s|%s" % k: dict(v) for k, v in sorted(month.items())}, E_values={"%s|%s" % k: v for k, v in sorted(values.items())},
    base_vectors=len(same), base_vectors_several_bands=len(multi), records_on_them=sum(sum(c.values()) for c in multi),
    prob_same_vector_other_band=1 - sum(pairs(m) for c in same.values() for m in c.values()) / sum(pairs(sum(c.values())) for c in same.values()))
M = sorted({k[0] for k in month if k[0] >= "2025-01"})
out["rq1"]["all_2025_on"] = {m: {q: sum(month[m, g][q] for g in ("VulDB", "VulnCheck", "GitHub", "Other")) for q in ("n", "E", "band")} for m in M}

# ---------------- RQ2
W = [r for r in rows if r["v31_input"]]; cnas = sorted({r["cna"] for r in W}); cid = {c: i for i, c in enumerate(cnas)}
MIN = 5


def build(excluded=(), key=lambda r: r["v31_input"], collapse=False):
    S = collections.defaultdict(list); seen = set()
    for r in W:
        if r["cna"] in excluded:
            continue
        s = key(r)
        if collapse:
            q = (s, r["cna"], r["published"][:10], r["k"])
            if q in seen:
                continue
            seen.add(q)
        S[s].append((cid[r["cna"]], r["k"], r["b"]) + tuple(r["y"]))
    res = []
    for s in S.values():
        a = np.array(s); n = collections.Counter(a[:, 0]); a = a[np.isin(a[:, 0], [c for c, m in n.items() if m >= MIN])]
        if len(set(a[:, 0])) > 1:
            res.append(a)
    return res


def excess(strata, col, rng=None):
    """{(a, b): [within, between]} averaged over strata; labels permuted inside strata when rng is given."""
    P = collections.defaultdict(list)
    for a in strata:
        c = rng.permutation(a[:, 0]) if rng is not None else a[:, 0]
        u, ci = np.unique(c, return_inverse=True); v, vi = np.unique(a[:, col], return_inverse=True)
        N = np.bincount(ci * len(v) + vi, minlength=len(u) * len(v)).reshape(len(u), len(v)).astype(float)
        n = N.sum(1); G = N @ N.T; w = (np.diag(G) - n) / (n * (n - 1)); B = G / np.outer(n, n)
        for i, j in itertools.combinations(range(len(u)), 2):
            P[u[i], u[j]].append(((w[i] + w[j]) / 2, B[i, j]))
    return {k: np.mean(x, 0) for k, x in P.items()}


def summary(strata, col, n_perm, seed=0, n_boot=2000):
    E = excess(strata, col); K = np.array(list(E)); V = np.array(list(E.values())); d = V[:, 0] - V[:, 1]
    rng = np.random.default_rng(seed); u = np.unique(K); ia, ib = np.searchsorted(u, K[:, 0]), np.searchsorted(u, K[:, 1]); bs = []
    for _ in range(n_boot):
        m = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)); w = m[ia] * m[ib]
        if w.sum():
            bs.append((w * d).sum() / w.sum())
    r = dict(cnas=len(u), pairs=len(d), strata=len(strata), records=int(sum(map(len, strata))), within=100 * V[:, 0].mean(), between=100 * V[:, 1].mean(),
             excess=100 * d.mean(), ci=[100 * float(x) for x in np.percentile(bs, [2.5, 97.5])])
    if n_perm:
        z = np.array([np.mean([x[0] - x[1] for x in excess(strata, col, rng).values()]) for _ in range(n_perm)])
        r.update(p=float((1 + (z >= d.mean()).sum()) / (1 + n_perm)), null_mean=100 * float(z.mean()), n_perm=n_perm)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


VD, VC = "cna@vuldb.com", "disclosure@vulncheck.com"; t0 = time.time(); rq2 = {}
main = build((VD,))
for name, col in (("exact vector", 1), ("band", 2)):
    rq2["primary|" + name] = summary(main, col, 1000)
    print(name, rq2["primary|" + name], "%.0f s" % (time.time() - t0), flush=True)
rq2["metrics"] = {m: summary(main, 3 + j, 0) for j, m in enumerate(NAMES)}
for label, st in (("all CNAs", build()), ("without VulDB and VulnCheck", build((VD, VC))),
                  ("without VulDB, v3.1 and CWE", build((VD,), lambda r: (r["v31_input"], tuple(sorted(r["cwe_input"]))))),
                  ("without VulDB, same-day copies collapsed", build((VD,), collapse=True))):
    for name, col in (("exact vector", 1), ("band", 2)):
        rq2["%s|%s" % (label, name)] = summary(st, col, 200); print(label, name, rq2["%s|%s" % (label, name)], flush=True)
E = excess(main, 1); top = sorted(E.items(), key=lambda x: x[1][1] - x[1][0])[:8]
rq2["largest"] = [[cnas[a], cnas[b], round(float(w), 3), round(float(x), 3)] for (a, b), (w, x) in top]
out["rq2"] = rq2
json.dump(out, open(os.path.join(ROOT, "results", "sources_rq1_rq2.json"), "w"), indent=1, default=float)
print({m: (round(v["excess"], 1), [round(x, 1) for x in v["ci"]]) for m, v in rq2["metrics"].items()}); print(rq2["largest"])
q = out["rq1"]; print({k: v for k, v in q.items() if k not in ("monthly", "all_2025_on")}); print({m: (v["n"], round(100 * v["E"] / v["n"], 1), round(100 * v["band"] / v["n"], 1)) for m, v in q["all_2025_on"].items()})
