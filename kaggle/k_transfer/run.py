"""RQ3: DeBERTa-v3-base trained on 2,000 records of one source, tested on every source (description + CWE only)."""
import glob, json, math, os, subprocess, sys, time
import numpy as np
METRICS = [("AV", "NALP"), ("AC", "LH"), ("AT", "NP"), ("PR", "NLH"), ("UI", "NPA"),
           ("VC", "HLN"), ("VI", "HLN"), ("VA", "HLN"), ("SC", "HLN"), ("SI", "HLN"), ("SA", "HLN")]
SOURCES = ["VulDB", "VulnCheck", "GitHub", "Other", "Mixture"]
CNA = {"cna@vuldb.com": "VulDB", "disclosure@vulncheck.com": "VulnCheck", "security-advisories@github.com": "GitHub"}


def draw(train, source, seed):
    """Same function in code/transfer_tfidf.py: indices of 2,000 training records."""
    rng = np.random.default_rng([seed, SOURCES.index(source)])
    pool = lambda s: np.array([i for i, r in enumerate(train) if CNA.get(r["cna"], "Other") == s])
    if source == "Mixture":
        return np.concatenate([rng.permutation(pool(s))[:500] for s in SOURCES[:4]])
    return rng.permutation(pool(source))[:2000]


def worker(gpu, jobs):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import random, torch, torch.nn as nn
    from transformers import AutoModel, AutoTokenizer
    path = sorted(glob.glob("/kaggle/input/**/splits.jsonl", recursive=True))[0]
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    train = [r for r in rows if r["split"] == "train" and r["published"][:10] < "2026-03-01"]
    dev = [r for r in rows if r["split"] == "train" and r["published"][:10] >= "2026-03-01"]
    test = [r for r in rows if r["split"] == "test"]
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    text = lambda r: "CWE: %s\nDescription: %s" % (", ".join(r.get("cwe_input", [])) or "unknown", r["description"])
    enc = {n: [tok(text(r), truncation=True, max_length=384)["input_ids"] for r in s] for n, s in (("train", train), ("dev", dev), ("test", test))}
    lab = []
    for r in train:
        p = dict(x.split(":") for x in r["label_vector"].split("/")[1:]); lab.append([v.index(p[m]) for m, v in METRICS])
    lab = torch.tensor(lab)

    def batch(s, ix):
        L = max(len(enc[s][i]) for i in ix)
        ids = torch.full((len(ix), L), tok.pad_token_id); att = torch.zeros((len(ix), L), dtype=torch.long)
        for k, i in enumerate(ix):
            n = len(enc[s][i]); ids[k, :n] = torch.tensor(enc[s][i]); att[k, :n] = 1
        return ids.cuda(), att.cuda()

    for source, seed in jobs:
        t0 = time.time(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        ix = draw(train, source, seed)
        base = AutoModel.from_pretrained("microsoft/deberta-v3-base", torch_dtype=torch.float32).float().cuda()
        drop = nn.Dropout(0.1); heads = nn.ModuleList([nn.Linear(base.config.hidden_size, len(v)) for _, v in METRICS]).cuda()
        params = list(base.parameters()) + list(heads.parameters())
        opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01); EP, BS = 10, 16
        total = EP * math.ceil(len(ix) / BS); scaler = torch.amp.GradScaler("cuda"); ce = nn.CrossEntropyLoss()
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1 - s / total))
        fwd = lambda ids, att: base(input_ids=ids, attention_mask=att).last_hidden_state[:, 0].float()
        losses = []; base.train(); drop.train()
        for ep in range(EP):
            perm = np.random.permutation(ix); run = []
            for b in range(0, len(perm), BS):
                j = perm[b:b + BS]; ids, att = batch("train", j); y = lab[j].cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    h = drop(fwd(ids, att)); loss = sum(ce(hd(h).float(), y[:, k]) for k, hd in enumerate(heads)) / len(METRICS)
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); run.append(loss.item())
            losses.append(float(np.mean(run)))
        base.eval(); drop.eval(); out = {}
        for s, S in (("dev", dev), ("test", test)):
            order = np.argsort([len(e) for e in enc[s]]); P = [np.zeros((len(S), len(v)), np.float16) for _, v in METRICS]
            with torch.no_grad():
                for b in range(0, len(order), 64):
                    j = order[b:b + 64]; ids, att = batch(s, j)
                    with torch.autocast("cuda", dtype=torch.float16):
                        h = fwd(ids, att); lg = [hd(h).float() for hd in heads]
                    for k in range(11):
                        P[k][j] = torch.softmax(lg[k], -1).cpu().numpy()
            out.update({"%s_%s" % (s, m): P[k] for k, (m, _) in enumerate(METRICS)})
        np.savez_compressed("/kaggle/working/transfer_%s_s%d.npz" % (source, seed), train_ids=np.array([train[i]["id"] for i in ix]),
                            dev_ids=np.array([r["id"] for r in dev]), test_ids=np.array([r["id"] for r in test]), loss=np.array(losses), **out)
        print(source, seed, "loss", [round(x, 3) for x in losses], "min %.1f" % ((time.time() - t0) / 60), flush=True)
        del base, heads, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "worker":
        worker(int(sys.argv[2]), json.loads(sys.argv[3])); sys.exit()
    import torch
    n = torch.cuda.device_count(); print("GPU", n, torch.cuda.get_device_name(0), flush=True)
    jobs = [(s, k) for k in (1, 2, 3) for s in SOURCES]
    src = os.path.abspath(__file__) if "__file__" in globals() and os.path.exists(__file__) else sys.argv[0]
    ps = [subprocess.Popen([sys.executable, src, "worker", str(g), json.dumps(jobs[g::n])]) for g in range(n)]
    codes = [p.wait() for p in ps]; print("exit", codes); assert not any(codes)
