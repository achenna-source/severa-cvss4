"""Figures 1 to 4 of the empirical study: published scores over time, weaknesses, CNA shifts, transfer matrix."""
import collections, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as fs
from common import ROOT
fs.apply(); OUT = os.path.join(ROOT, "figures", "out_emse"); R = os.path.join(ROOT, "results")
S = json.load(open(os.path.join(R, "sources_rq1_rq2.json"))); C = json.load(open(os.path.join(R, "conventions.json"))); N = json.load(open(os.path.join(ROOT, "data", "cna_names.json"), encoding="utf-8"))
GR = ("VulDB", "VulnCheck", "GitHub", "Other"); LAB = {"Other": "Other CNAs"}


def save(fig, name):
    for e in ("pdf", "png"): fig.savefig(os.path.join(OUT, name + "." + e), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---- 1
M = S["rq1"]["monthly"]; mo = ["%d-%02d" % (y, m) for y in (2025, 2026) for m in range(1, 13)][:23]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.27, width_ratios=[1.35, 1]))
for g in GR[::-1]:
    xs = [i for i, m in enumerate(mo) if M.get(m + "|" + g, {"n": 0})["n"] >= 20]
    a.plot(xs, [100 * M[mo[i] + "|" + g]["E"] / M[mo[i] + "|" + g]["n"] for i in xs], color=fs.GROUP_COLOR[g] if g != "Other" else "#8C8C8C", lw=1.7, marker="o", ms=2.8, label=LAB.get(g, g))
a.set_ylim(-3, 103); a.set_xticks([0, 6, 12, 18]); a.set_xticklabels(["Jan 2025", "Jul 2025", "Jan 2026", "Jul 2026"]); a.set_ylabel("Records with Exploit Maturity (%)"); a.yaxis.grid(True); a.set_axisbelow(True)
fs.title(a, "Threat metric in the published vector"); h, l = a.get_legend_handles_labels(); a.legend(h[::-1], l[::-1], loc="center right", bbox_to_anchor=(1.0, 0.63), fontsize=7.6)
SO = [52, 58, 60, 36, 29, 25, 23, 12, 10, 6, 1]
b.bar(range(11), SO, color=["#8C8C8C" if i < 3 else fs.ACCENT for i in range(11)], width=0.72)
for i, v in enumerate(SO): b.text(i, v + 1.2, str(v), ha="center", fontsize=7.2)
b.axvline(2.5, color=fs.MUTED, lw=0.8, ls=(0, (3, 2))); b.text(2.75, 66, "NVD stops routine scoring\nof CNA-scored records", fontsize=7.2, color=fs.MUTED, va="top")
b.set_ylim(0, 68); b.set_xticks(range(11)); b.set_xticklabels(list("JFMAMJJASON")); b.set_xlabel("Month of publication, 2026"); b.set_ylabel("Records with an NVD v3.1 vector (%)"); fs.title(b, "Second opinion of the NVD")
fs.panel_label(a, "a", -0.15, 1.02); fs.panel_label(b, "b", -0.21, 1.02); save(fig, "fig1_published")

# ---- 2
W = [(w, v) for w, v in C["per_weakness"].items() if v and v["vuldb"] >= 50]; W.sort(key=lambda x: x[1]["difference"])
NM = {"CWE-74": "Injection", "CWE-119": "Memory bounds", "CWE-79": "Cross-site scripting", "CWE-266": "Privilege assignment", "CWE-89": "SQL injection", "CWE-77": "Command injection", "CWE-22": "Path traversal", "CWE-284": "Access control", "CWE-918": "Server-side request forgery", "CWE-404": "Resource shutdown", "CWE-287": "Authentication", "CWE-200": "Information exposure", "CWE-285": "Authorization", "CWE-20": "Input validation", "CWE-352": "Cross-site request forgery", "CWE-400": "Resource consumption", "CWE-120": "Buffer copy", "CWE-434": "File upload", "CWE-862": "Missing authorization", "CWE-259": "Hard-coded password", "CWE-601": "Open redirect"}
NM.update({"CWE-321": "Hard-coded key", "CWE-259": "Hard-coded password", "CWE-121": "Stack buffer overflow", "CWE-122": "Heap buffer overflow", "CWE-78": "OS command injection", "CWE-94": "Code injection", "CWE-306": "Missing authentication", "CWE-125": "Out-of-bounds read", "CWE-476": "Null pointer dereference", "CWE-787": "Out-of-bounds write", "CWE-416": "Use after free", "CWE-798": "Hard-coded credentials", "CWE-639": "User-controlled key", "CWE-863": "Incorrect authorization", "CWE-502": "Deserialization", "CWE-269": "Privilege management", "CWE-190": "Integer overflow", "CWE-617": "Reachable assertion", "CWE-1333": "Regular expression complexity", "CWE-73": "File name control", "CWE-770": "Unlimited allocation", "CWE-345": "Data authenticity", "CWE-347": "Signature verification", "CWE-330": "Weak randomness", "CWE-255": "Credentials management", "CWE-672": "Use after expiration", "CWE-311": "Missing encryption", "CWE-312": "Cleartext storage", "CWE-319": "Cleartext transmission", "CWE-522": "Weak credential protection", "CWE-307": "Authentication attempts", "CWE-276": "Default permissions", "CWE-362": "Race condition", "CWE-835": "Infinite loop", "CWE-369": "Divide by zero", "CWE-203": "Observable discrepancy", "CWE-1321": "Prototype pollution", "CWE-280": "Permission handling", "CWE-134": "Format string", "CWE-295": "Certificate validation", "CWE-640": "Password recovery"})
fig, ax = plt.subplots(figsize=(7.2, 5.6))
for i, (w, v) in enumerate(W):
    ax.plot([v["rate_vuldb"], v["rate_others"]], [i, i], color="#C9C9C9", lw=2.2, zorder=1, solid_capstyle="round")
    ax.plot(v["rate_vuldb"], i, "o", ms=6, color=fs.GROUP_COLOR["VulDB"], zorder=3); ax.plot(v["rate_others"], i, "D", ms=5, color=fs.ACCENT, zorder=3)
ax.set_yticks(range(len(W))); ax.set_yticklabels(["%s (%s)" % (NM[w], w[4:]) for w, _ in W], fontsize=7.8); ax.set_xlim(-2, 100); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlabel("Records in the High or Critical band (%)")
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=6, color=fs.GROUP_COLOR["VulDB"], label="VulDB"), Line2D([], [], ls="", marker="D", ms=5, color=fs.ACCENT, label="Other sources, standardised")], loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=2)
save(fig, "fig2_weakness")

# ---- 3
SH = {"Advanced Micro Devices Inc.": "AMD", "QNAP Systems, Inc.": "QNAP", "Cybersecurity and Infrastructure Security Agency (CISA) U.S. Civilian Government": "CISA", "Lenovo Group Ltd.": "Lenovo", "Palo Alto Networks, Inc.": "Palo Alto Networks", "Google Inc.": "Google", "Schneider Electric SE": "Schneider Electric", "Nozomi Networks Inc.": "Nozomi Networks", "AMZN": "Amazon", "Joomla! Project": "Joomla", "Brocade Communications Systems, LLC": "Brocade", "TPLink": "TP-Link", "Siemens AG": "Siemens", "GitHub, Inc.": "GitHub", "Apache Software Foundation": "Apache", "Spanish National Cybersecurity Institute, S.A. (INCIBE)": "INCIBE", "Switzerland Government Common Vulnerability Program": "Swiss government", "Arista Networks, Inc.": "Arista", "WatchGuard Technologies, Inc.": "WatchGuard", "Asea Brown Boveri Ltd. (ABB)": "ABB", "MongoDB, Inc.": "MongoDB", "F5 Networks": "F5", "Indian Computer Emergency Response Team (CERT-In)": "CERT-In", "Juniper Networks, Inc.": "Juniper", "Intel Corporation": "Intel", "wikimedia-foundation": "Wikimedia", "wolfSSL Inc.": "wolfSSL", "Liferay Inc.": "Liferay", "EEF": "Erlang Ecosystem Foundation"}
H = [(SH.get(N[a], N[a]), n, x) for a, n, x in C["H7_shifts"]]; json.dump(H, open(os.path.join(R, "h7_named.json"), "w"), indent=0)
fig, ax = plt.subplots(figsize=(7.2, 3.1)); sd = C["H7"]["sd_null"]; ax.axhspan(-2 * sd, 2 * sd, color="#EEF0F2", lw=0)
ax.text(0, 2 * sd + 0.8, "range expected from chance (two standard deviations)", fontsize=7.2, color=fs.MUTED)
ax.bar(range(len(H)), [x for _, _, x in H], color=[fs.ACCENT if abs(x) > 2 * sd else "#8C8C8C" for _, _, x in H], width=0.7, zorder=2); ax.axhline(0, color=fs.AXIS, lw=0.7)
ax.set_xticks(range(len(H))); ax.set_xticklabels([n for n, _, _ in H], rotation=90, fontsize=6.9); ax.set_xlim(-0.7, len(H) - 0.3); ax.set_ylabel("Shift in High or Critical (points)"); ax.yaxis.grid(True); ax.set_axisbelow(True); save(fig, "fig3_shifts")

# ---- 4
D = json.load(open(os.path.join(R, "transfer_deberta.json"))); K = GR + ("Mixture",); Z = np.array([D["matrix"]["band"][k] for k in K] + [[D["reference"][g]["majority_band"] for g in GR]])
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("v", ["#FFFFFF", "#F3CDBB", "#B4441C"]); fig, ax = plt.subplots(figsize=(4.9, 3.1)); ax.imshow(Z, cmap=cm, vmin=10, vmax=100, aspect="auto")
for i in range(6):
    for j in range(4): ax.text(j, i, "%.1f" % Z[i, j], ha="center", va="center", fontsize=8.6, fontfamily=fs.TEXT_M if i == j else fs.TEXT, color="white" if Z[i, j] > 70 else fs.INK)
BOX = [plt.Rectangle((i - 0.49, i - 0.49), 0.98, 0.98, fill=False, ec=fs.INK, lw=1.3, zorder=5) for i in range(4)]
ax.axhline(3.53, color="white", lw=3); ax.axhline(4.5, color="white", lw=3); [ax.add_patch(p) for p in BOX]; ax.set_xticks(range(4)); ax.set_xticklabels([LAB.get(g, g) for g in GR]); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top"); ax.set_xlabel("Scored by (test records)")
ax.set_yticks(range(6)); ax.set_yticklabels(["VulDB", "VulnCheck", "GitHub", "Other CNAs", "Equal mixture", "Most frequent band"]); ax.set_ylabel("Trained on"); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
save(fig, "fig4_transfer"); print([h for h in H])
