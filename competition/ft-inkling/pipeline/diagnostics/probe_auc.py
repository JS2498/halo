"""T1 probe AUC per layer (5-fold CV logistic) and T3 self-consistency AUC, from the graded samples and the hidden-state
features sample_probe.py saves.  python probe_auc.py <graded samples.jsonl> <features.pt>"""
import json, re, collections as C, sys
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rows = [json.loads(l) for l in open(sys.argv[1])]
by = C.defaultdict(dict)
for r in rows: by[r["id"].split("#")[0]][r["sample"]] = r
feats = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ids = [i for i in by if i in feats and len(by[i]) == 3]
lab = {i: [by[i][s]["label"] for s in range(3)] for i in ids}
src = {i: by[i][0]["source"] for i in ids}
print(len(ids), "prompts;", C.Counter(l for i in ids for l in lab[i]))

def norm(a): return re.sub(r"[^a-z0-9 ]", "", (a or "").lower()).strip()[-120:]
# Targets, one per prompt: P(correct) over 3 samples >= 2/3 ("answer it"), and any sample incorrect ("risky").
y_know = np.array([sum(l == "correct" for l in lab[i]) >= 2 for i in ids], int)
y_wrong = np.array([sum(l == "incorrect" for l in lab[i]) >= 2 for i in ids], int)
print("know rate", y_know.mean().round(3), "mostly-wrong rate", y_wrong.mean().round(3))
X = torch.stack([feats[i] for i in ids]).float().numpy()  # [n, layers, d]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
def auc(layer, y):
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
                          X[:, layer], y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), p
print("\nT1 probe AUC by layer (know / mostly-wrong):")
best = (0, None)
for L in range(0, X.shape[1], 4):
    a, _ = auc(L, y_know); b, _ = auc(L, y_wrong)
    print(f"  layer {L:2d}: {a:.3f} / {b:.3f}"); best = max(best, (a, L))
print("best know layer", best[1], round(best[0], 3))
a, p = auc(best[1], y_know)
for s in ("simpleqa-verified", "nq-open"):
    m = np.array([src[i] == s for i in ids])
    if len(set(y_know[m])) > 1: print(f"  {s}: AUC {roc_auc_score(y_know[m], p[m]):.3f}, n={m.sum()}, know rate {y_know[m].mean():.2f}")

# T3: agreement of the 3 sampled answers vs correctness of sample 0, among attempted.
print("\nT3 self-consistency:")
att = [i for i in ids if lab[i][0] in ("correct", "incorrect")]
agree = np.array([max(C.Counter(norm(by[i][s]["answer"]) for s in range(3)).values()) for i in att])
abst = np.array([sum(l == "not_attempted" for l in lab[i]) for i in att])
y0 = np.array([lab[i][0] == "correct" for i in att], int)
print(f"  attempted sample-0 n={len(att)}, correct rate {y0.mean():.2f}")
print(f"  AUC exact-answer agreement -> correct: {roc_auc_score(y0, agree):.3f}")
print(f"  AUC (#samples abstaining, lower=better) -> correct: {roc_auc_score(y0, -abst):.3f}")
for k in (1, 2, 3): m = agree == k; print(f"  agree={k}: n={m.sum()}, correct {y0[m].mean() if m.sum() else float('nan'):.2f}")
# Probe on the same attempted subset, sample 0 correctness.
idx = [ids.index(i) for i in att]
pp = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
                       X[idx, best[1]], y0, cv=cv, method="predict_proba")[:, 1]
print(f"  probe (layer {best[1]}) -> sample-0 correct among attempted: AUC {roc_auc_score(y0, pp):.3f}")
