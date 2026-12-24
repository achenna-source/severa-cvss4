"""Scoring conventions of the CNAs at equal weakness, CISA assessment, product or NVD vector (PROTOCOL.md, second addendum of 2026-12-24)."""
import collections, json, os
import numpy as np
from common import ROOT, ScoreTable, load_rows, weakness

T = ScoreTable(); X = {d["id"]: d for d in map(json.loads, open(os.path.join(ROOT, "data", "context.jsonl"), encoding="utf-8"))}
SEEN = {"CWE-79", "CWE-89", "CWE-22", "CWE-78"}; rows = load_rows(); rng = np.random.default_rng(0); out = {}
for r in rows:
    d = X[r["id"]]; r["hi"] = int(T.band[T.flat(r["y"])]) >= 3; r["vd"] = r["prov"] == "VulDB"; r["w"] = weakness(r["cwe_input"]); r["seen"] = bool(SEEN & set(r["cwe_input"] or []))
    r["tech"], r["auto"] = d["ssvc"].get("technicalImpact"), d["ssvc"].get("automatable"); r["nvd"] = d["v31_other"].get("nvd@nist.gov")
    a = [tuple(x) for x in d["affected"] if x[1] and x[1] not in ("n/a", "unknown")]; r["prod"] = a[0] if a else None; r["day"] = r["published"][:10]


def compare(R, key, cluster, floor=1, n_boot=2000):
    """Other sources minus VulDB, standardised to VulDB records; clusters resampled."""
    S = collections.defaultdict(list)
    for r in R:
        k = key(r)
        if k is not None:
            S[k].append(r)
    S = [s for s in S.values() if min(sum(r["vd"] for r in s), sum(not r["vd"] for r in s)) >= floor]
    if not S:
        return None
    si = np.array([i for i, s in enumerate(S) for _ in s]); F = [r for s in S for r in s]; v = np.array([r["vd"] for r in F]); h = np.array([r["hi"] for r in F], float)
    ci = np.unique([str(cluster(r)) for r in F], return_inverse=True)[1]; K = len(S)

    def stat(w):
        a = np.bincount(si, w * v, K); b = np.bincount(si, w * ~v, K); ok = (a > 0) & (b > 0)
        x = np.bincount(si, w * v * h, K)[ok].sum() / a[ok].sum(); y = (a[ok] * np.bincount(si, w * ~v * h, K)[ok] / b[ok]).sum() / a[ok].sum()
        return 100 * x, 100 * y, 100 * (y - x)
    p = stat(np.ones(len(F))); n = ci.max() + 1
    bs = [stat(np.bincount(rng.integers(0, n, n), minlength=n)[ci].astype(float))[2] for _ in range(n_boot)]
    return dict(strata=K, vuldb=int(v.sum()), others=int((~v).sum()), rate_vuldb=round(p[0], 1), rate_others=round(p[1], 1), difference=round(p[2], 1), ci=[round(float(q), 1) for q in np.percentile(bs, [2.5, 97.5])])


main = [r for r in rows if not r["seen"]]          # no record that lists one of the four weaknesses examined beforehand
cw = {b: collections.Counter(r["w"] for r in rows if r["vd"] == b) for b in (True, False)}; cm = {b: collections.Counter(r["w"] for r in main if r["vd"] == b) for b in (True, False)}
twenty = lambda c: {w for w in c[True] if w and c[True][w] >= 20 and c[False][w] >= 20}; ok = twenty(cw); okm = twenty(cm)
ssvc = lambda r: (r["w"], r["tech"], r["auto"]) if r["tech"] and r["auto"] else None
day = lambda r: r["day"]; prod = lambda r: r["prod"]; quarter = lambda r: "%s-%d" % (r["day"][:4], (int(r["day"][5:7]) - 1) // 3); half = lambda r: "%s-%d" % (r["day"][:4], int(r["day"][5:7]) > 6)
plus = lambda f, g: lambda r: (f(r), g(r)) if f(r) else None; M4 = [r for r in main if r["w"] in okm]
if __name__ == "__main__":
    out["H4"] = compare(M4, ssvc, day)
    out["H4 weakness only"] = compare(M4, lambda r: r["w"], day)
    out["H4 with exploitation"] = compare(M4, plus(ssvc, lambda r: X[r["id"]]["ssvc"].get("exploitation")), day)
    out["H4 with quarter"] = compare(M4, plus(ssvc, quarter), day)
    out["H4 with half-year"] = compare(M4, plus(ssvc, half), day)
    out["H4 same list of weaknesses"] = compare([r for r in main if r["cwe_input"]], lambda r: (tuple(sorted(r["cwe_input"])), r["tech"], r["auto"]) if r["tech"] and r["auto"] else None, day)
    out["H4 one weakness listed"] = compare([r for r in M4 if len(r["cwe_input"]) == 1], ssvc, day)
    out["H4 all weaknesses"] = compare([r for r in rows if r["w"] in ok], ssvc, day)
    out["H4 records listing a weakness seen before"] = compare([r for r in rows if r["seen"]], ssvc, day)
    out["H5"] = compare(rows, prod, prod); out["H5 with weakness"] = compare(rows, lambda r: r["prod"] and r["w"] and (r["prod"], r["w"]), prod)
    out["H5 with half-year"] = compare(rows, plus(prod, half), prod)
    nv = lambda r: r["nvd"]; out["H6"] = compare(rows, nv, day); out["H6 with weakness"] = compare(rows, lambda r: r["nvd"] and r["w"] and (r["nvd"], r["w"]), day)
    out["H6 with quarter"] = compare(rows, plus(nv, quarter), day); out["H6 until 2025"] = compare([r for r in rows if r["day"] < "2026"], nv, day); out["H6 in 2026"] = compare([r for r in rows if r["day"] >= "2026"], nv, day)
    for k, v in out.items(): print(k, v)
    out["per_weakness"] = {w: compare([r for r in rows if r["w"] == w], ssvc, day, n_boot=300) for w in sorted(ok, key=lambda w: (-cw[True][w], w))}
    print("CWE:", len(ok), "difference > 0:", sum(v["difference"] > 0 for v in out["per_weakness"].values() if v))
    for w, v in list(out["per_weakness"].items())[:16]: print("  ", w, v)

    # ---- H7: all records, then one record per CNA, day, stratum and band
    def h7(R):
        n = collections.Counter(r["cna"] for r in R); big = sorted(c for c in n if n[c] >= 100); names = {c: i for i, c in enumerate(big)}
        st = np.unique([str(ssvc(r)) for r in R], return_inverse=True)[1]; c = np.array([names.get(r["cna"], len(big)) for r in R]); h = np.array([r["hi"] for r in R], float); K, C = st.max() + 1, len(big) + 1
        order = np.argsort(st, kind="stable"); st, c, h = st[order], c[order], h[order]

        def shifts(c):
            N = np.bincount(st * C + c, minlength=K * C).reshape(K, C).astype(float); H = np.bincount(st * C + c, h, K * C).reshape(K, C); rest = N.sum(1, keepdims=True) - N
            with np.errstate(invalid="ignore", divide="ignore"):
                E = (H.sum(1, keepdims=True) - H) / rest
            u = rest > 0; M = np.where(u, N, 0); return 100 * (np.where(u, H, 0).sum(0) - np.where(u, M * np.nan_to_num(E), 0).sum(0))[:-1] / M.sum(0)[:-1], M.sum(0)[:-1]
        s, m = shifts(c); z = []
        for _ in range(1000):
            j = np.lexsort((rng.random(len(c)), st)); z.append(np.var(shifts(c[j])[0], ddof=1))
        v = np.var(s, ddof=1)
        return dict(cnas=len(big), records=int(m.sum()), sd=round(float(v ** .5), 1), sd_null=round(float(np.mean(z)) ** .5, 1), sd_excess=round(float(max(0, v - np.mean(z))) ** .5, 1), p=round((1 + int((np.array(z) >= v).sum())) / 1001, 4)), sorted([[b, int(m[i]), round(float(s[i]), 1)] for b, i in names.items()], key=lambda x: x[2])
    R = [r for r in rows if not r["vd"] and ssvc(r)]; out["H7"], out["H7_shifts"] = h7(R); u = {(r["cna"], r["day"], ssvc(r), r["hi"]): r for r in R}
    out["H7 same-day copies collapsed"], _ = h7(list(u.values())); print("H7", out["H7"], out["H7 same-day copies collapsed"]); print(out["H7_shifts"])
    json.dump(out, open(os.path.join(ROOT, "results", "conventions.json"), "w"), indent=1)
