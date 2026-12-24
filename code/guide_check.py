"""Post hoc: do the records follow VulDB's public scoring guide (copy archived 2026-04-06), and how much of the differences H4 to H6 lies in the classes for which it excludes a High impact?
A CWE counts only if every class of the guide that lists it fixes the same three values. Weakness: most specific CWE of the record (common.weakness)."""
import collections, json, os
import conventions as K
from common import ROOT
G = [("Cross-site scripting", [79, 80, 81, 87], "NLN"), ("Cross-site request forgery", [352], "NLN"), ("Session fixation", [384], "LLL"), ("XML attacks", [611, 776], "LLL"), ("SQL injection", [89], "LLL"),
     ("Unrestricted file upload", [434], "LLL"), ("Open redirect", [601], "NLN"), ("Search path", [426, 427, 428], "HHH"), ("Certificate handling", [295, 297, 298, 299], "NLN"),
     ("Information disclosure", [125, 200, 203, 255, 256, 260, 307, 310, 311, 312, 316, 317, 318, 326, 327, 330, 331, 332, 335, 338, 343, 425, 494, 532, 538, 552, 916], "LNN"),
     ("Information disclosure", [319, 614, 1004], "LNN"), ("Information disclosure", [261, *range(326, 341)], "LNN"), ("open", [287, 288, 289, 290, 291, 294, 295, 297, 306, 384, 521, 798], "XXX"),
     ("open", [264, 269, 284, 77, 78, 119, 120, 121, 122, 134, 787, *range(20, 40)], "XXX"), ("open", [125, 369, 399, 400, 401, 404, 476, 789, 833, 834, 835, 911, 1333], "NNX")]
val = collections.defaultdict(set); name = {}
for k, cs, v in G:
    for c in cs: val["CWE-%d" % c].add(v); name["CWE-%d" % c] = k
fixed = {c: (name[c], next(iter(v))) for c, v in val.items() if len(v) == 1 and "X" not in next(iter(v))}
nohigh = {c for c, (_, v) in fixed.items() if "H" not in v} | {"CWE-74", "CWE-93", "CWE-1021"}
imp = lambda r: "".join(dict(x.split(":") for x in r["label_vector"].split("/")[1:])[m] for m in ("VC", "VI", "VA"))
T = collections.defaultdict(lambda: collections.defaultdict(collections.Counter)); out = dict(classes=collections.defaultdict(set))
for r in K.rows:
    s = "VulDB" if r["vd"] else "Others"; i = imp(r); f = fixed.get(r["w"])
    def add(k, m): T[k][s]["n"] += 1; T[k][s]["match"] += m; T[k][s]["high"] += "H" in i
    if f:
        out["classes"][f[0]].add(r["w"]); add(f[0], i == f[1]); add("All classes", i == f[1])
        if f[0] != "Cross-site scripting": add("All classes but cross-site scripting", i == f[1])
    if r["w"] in nohigh: add("Classes without High impact", "H" not in i)
    add("Rule: no High confidentiality alone (HNN)", i != "HNN"); add("Rule: no Low and High together", not ("L" in i and "H" in i)); add("Rule: no High integrity alone (NHN)", i != "NHN")
out["classes"] = {k: sorted(v, key=lambda c: int(c[4:])) for k, v in out["classes"].items()}
out["table"] = {k: {s: dict(n=c["n"], match=round(100 * c["match"] / c["n"], 1), any_high=round(100 * c["high"] / c["n"], 1)) for s, c in t.items()} for k, t in T.items()}
for k, t in out["table"].items(): print(k, t)
print(out["classes"])
for h, R, key in (("H4", K.M4, K.ssvc), ("H5", K.rows, K.prod), ("H6", K.rows, lambda r: r["nvd"])):     # the standardised difference is a mean over VulDB records, hence additive over classes
    S = collections.defaultdict(lambda: ([], []))
    for r in R:
        k = key(r)
        if k is not None: S[k][r["vd"]].append(r)
    A = {True: [0, 0.0], False: [0, 0.0]}
    for o, v in S.values():
        if o and v:
            q = sum(r["hi"] for r in o) / len(o)
            for r in v: a = A[r["w"] in nohigh]; a[0] += 1; a[1] += q - r["hi"]
    n = A[True][0] + A[False][0]; d = A[True][1] + A[False][1]
    out[h] = dict(share_of_records=round(100 * A[True][0] / n, 1), share_of_difference=round(100 * A[True][1] / d, 1), gap_inside=round(100 * A[True][1] / A[True][0], 1), gap_outside=round(100 * A[False][1] / A[False][0], 1)); print(h, out[h])
# exceptions: classes in which VulDB is not lower; network devices recognised by vendor
DEV = "tenda d-link dlink totolink utt tp-link linksys netgear wavlink h3c trendnet edimax belkin comfast draytek ruijie cudy zyxel asus lb-link b-link intelbras mercury fast gl.inet".split()
for w in ("CWE-119", "CWE-120", "CWE-121", "CWE-426", "CWE-427"):
    v = [r for r in K.rows if r["vd"] and r["w"] == w]; k = [r for r in v if any(a[0].lower().replace("d link", "d-link").replace("tp link", "tp-link").replace("lb link", "lb-link").split(" ")[0] in DEV for a in K.X[r["id"]]["affected"] if a[0])]
    out["devices " + w] = [len(v), len(k)]; print(w, len(v), "network devices", len(k), collections.Counter(a[0] for r in v if r not in k for a in K.X[r["id"]]["affected"]).most_common(6))
isdev = lambda r: any(a[0].lower().replace("d link", "d-link").replace("tp link", "tp-link").replace("lb link", "lb-link").split(" ")[0] in DEV for a in K.X[r["id"]]["affected"] if a[0])
MEM = {"CWE-%d" % c for c in (119, 120, 121, 122, 787)}; CMD = {"CWE-77", "CWE-78"}; out["central_rule"] = {}
for lab, f in (("all", lambda r: True), ("memory corruption", lambda r: r["w"] in MEM), ("command injection", lambda r: r["w"] in CMD)):
    for s in (True, False):
        for d in (True, False):
            v = ["H" in imp(r) for r in K.rows if r["vd"] == s and f(r) and isdev(r) == d]; out["central_rule"]["%s|%s|%s" % (lab, "VulDB" if s else "Others", "network devices" if d else "other products")] = [len(v), round(100 * sum(v) / len(v), 1)]
print(json.dumps(out["central_rule"], indent=0))
json.dump(out, open(os.path.join(ROOT, "results", "guide_check.json"), "w"), indent=1)
