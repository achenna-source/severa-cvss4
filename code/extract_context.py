"""Context of the benchmark records from the raw NVD snapshot: affected vendor and product, second v3.1 assessment, SSVC decision points of CISA.
Usage: python extract_context.py <part> <parts>. Writes data/context_<part>.jsonl."""
import glob, json, os, sys
from common import ROOT
part, parts = int(sys.argv[1]), int(sys.argv[2])
ids = {json.loads(l)["id"] for l in open(os.path.join(ROOT, "data", "splits.jsonl"), encoding="utf-8")}
norm = lambda s: " ".join(str(s or "").lower().replace("-", " ").replace("_", " ").split())
with open(os.path.join(ROOT, "data", "context_%d.jsonl" % part), "w", encoding="utf-8", newline="\n") as out:
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "raw_nvd", "*.json")))[part::parts]:
        for z in json.load(open(f, encoding="utf-8"))["vulnerabilities"]:
            c = z["cve"]
            if c["id"] not in ids:
                continue
            own = c["sourceIdentifier"]
            aff = sorted({(norm(a.get("vendor")), norm(a.get("product"))) for s in c.get("affected", []) if s.get("source") == own for a in s.get("affectedData", [])})
            v31 = {m["source"]: m["cvssData"]["vectorString"] for m in c["metrics"].get("cvssMetricV31", []) if m["source"] != own}
            ss = [m["ssvcData"] for m in c["metrics"].get("ssvcV203", [])]
            opt = {k: v for d in ss[:1] for o in d.get("options", []) for k, v in o.items()}
            out.write(json.dumps(dict(id=c["id"], affected=aff[:20], v31_other=v31, ssvc=opt)) + "\n")
