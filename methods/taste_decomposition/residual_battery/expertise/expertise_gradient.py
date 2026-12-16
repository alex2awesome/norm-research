#!/usr/bin/env python3
"""Expertise-gradient test (2026-11-20).

Question: is the articulation gap larger when the person who decides is experienced? Collective tacit knowledge, learned by taking part
in a community, predicts that it is (PREDICTION A: gap in the top expertise tercile > gap in the bottom tercile). The rival reading,
that experienced deciders apply the site's stated norms more strictly, predicts the opposite (PREDICTION B: top < bottom). Both
predictions are written here before any readout.

Task: Math.SE bounty award (decider = the bounty offerer, who picks the answer that receives the bounty). Scores are fixed, no refits
(as in a_decider_bounty.py): T = the dense model's held-out probability (mean over seeds), VA_nl = the grouped out-of-fold articulated
score; rows = dense eval + test rows.
Expertise of the offerer, counted only from posts made BEFORE the bounty question was asked (extract_decider_history.py on the raw dump):
  answers_before     answers the offerer had written            (producing expertise)
  questions_before   questions the offerer had asked
  tenure_days        days since the offerer's first post
  bounties_before    bounty questions of this offerer in the population asked earlier (judging experience; population only)
Readout per measure: terciles over questions (ties kept together), per tercile AUC(T), AUC(VA_nl), gap with a question-grouped
bootstrap, positive rate and answers per question; top-minus-bottom difference of gaps with a bootstrap and one-sided p for each
prediction; within-question selection: share of questions where each score's top answer is the awarded one.
  python3 expertise_gradient.py <offerer_history.csv> -> results/residual_battery/expertise_gradient_mathse_bounty.json"""
import csv, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import a_decider_bounty as AD  # noqa: E402  (bootstrap helpers and paths)
TD = HERE.parents[1]; REPO = TD.parents[1]; DEC = REPO / "outputs" / "residual_battery" / "deciders"; OUT = TD / "results" / "residual_battery" / "expertise_gradient_mathse_bounty.json"
NB = 2000
z = np.load(TD / "results" / "mathse_bounty_va_oof.npz", allow_pickle=True)
va = pd.DataFrame({"row_id": [str(i) for i in z["ids"]], "VA_nl": z["VA_nl"].astype(float)})
ds = pd.read_csv(DEC / "mathse_bounty_dense_splits.csv"); ds["row_id"] = ds.row_id.astype(str); ds["T_prob"] = ds[[c for c in ds.columns if c.startswith("prob_")]].mean(axis=1)
pop = pd.read_csv(REPO / "datasets/math-se/mathse_bounty/population.csv.gz", usecols=["row_id", "question_id", "answer_id"]); pop["row_id"] = pop.row_id.astype(str)
off = {str(r["question_id"]): r["offerer_user_id"] for r in csv.DictReader(open(DEC / "mathse_bounty_offerer.csv"))}
pop["offerer"] = pop.question_id.astype(str).map(off)
posts = pd.read_csv(DEC / "mathse_posts.csv", usecols=["post_id", "post_type", "creation_date"]); qd = dict(zip(posts.post_id[posts.post_type == 1].astype(str), pd.to_datetime(posts.creation_date[posts.post_type == 1])))
pop["q_date"] = pop.question_id.astype(str).map(qd)
df = ds.merge(pop, on="row_id", how="left").merge(va, on="row_id", how="left")
E = df[df.split.isin(["eval", "test"]) & df.VA_nl.notna() & df.offerer.notna() & (df.offerer.astype(str) != "-1") & df.q_date.notna()].reset_index(drop=True)
H = pd.read_csv(sys.argv[1], dtype={"user_id": str}); H["creation_date"] = pd.to_datetime(H.creation_date)
by = {u: g for u, g in H.groupby("user_id")}
qs = E.drop_duplicates("question_id")[["question_id", "offerer", "q_date"]].copy(); qs["offerer"] = qs.offerer.astype(str)
allq = pop.drop_duplicates("question_id").dropna(subset=["offerer", "q_date"]); allq = allq[allq.offerer.astype(str) != "-1"]


def feats(r):
    g = by.get(r.offerer); before = g[g.creation_date < r.q_date] if g is not None else None
    a = int((before.post_type == 2).sum()) if before is not None else 0; q = int((before.post_type == 1).sum()) if before is not None else 0
    ten = float((r.q_date - g.creation_date.min()).days) if g is not None and len(g) else 0.0
    b = int(((allq.offerer.astype(str) == r.offerer) & (allq.q_date < r.q_date)).sum())
    return pd.Series(dict(answers_before=a, questions_before=q, tenure_days=max(ten, 0.0), bounties_before=b))


qs = pd.concat([qs, qs.apply(feats, axis=1)], axis=1); E = E.merge(qs.drop(columns=["offerer", "q_date"]), on="question_id", how="left")
y = E.judgement.values.astype(int); G = E.question_id.astype(str).values; T = E.T_prob.values; VA = E.VA_nl.values
out = dict(cell="mathse_bounty", n_rows=int(len(E)), n_questions=int(len(qs)), n_offerers=int(qs.offerer.nunique()), history_rows=int(len(H)),
           overall=dict(auc_T=float(roc_auc_score(y, T)), auc_VA=float(roc_auc_score(y, VA)), gap=AD.gboot(y, T, VA, G, NB)), measures={})


def pick_rate(m):
    hT = hV = n = 0
    for q in np.unique(G[m]):
        i = np.flatnonzero((G == q) & m)
        if len(i) < 2 or y[i].sum() != 1: continue
        n += 1; hT += y[i[np.argmax(T[i])]]; hV += y[i[np.argmax(VA[i])]]
    return dict(questions=n, full_model_pick_wins=hT / n if n else None, criteria_pick_wins=hV / n if n else None)


for meas in ("answers_before", "questions_before", "tenure_days", "bounties_before"):
    qv = qs.set_index("question_id")[meas]; cuts = np.quantile(qv.values, [1 / 3, 2 / 3]); terc = np.searchsorted(cuts, E[meas].values, side="right")
    e = dict(cuts=[float(c) for c in cuts], terciles={})
    for k in range(3):
        m = terc == k; s = AD.stratum(y, G, T, VA, m, NB); s.update(pick_rate(m)); s["answers_per_question"] = float(m.sum() / max(len(np.unique(G[m])), 1)); e["terciles"][["bottom", "middle", "top"][k]] = s
    if (terc == 2).sum() >= 60 and (terc == 0).sum() >= 60:
        d = AD.boot_dd(y, G, T, VA, terc == 2, terc == 0, NB); e["top_minus_bottom_gap"] = d; e["p_prediction_A(top > bottom)"] = 1 - d["p_lt_0"]; e["p_prediction_B(top < bottom)"] = d["p_lt_0"]
    out["measures"][meas] = e
json.dump(out, open(OUT, "w"), indent=1)
o = out["overall"]; print(f"Math.SE bounty: {out['n_rows']} rows, {out['n_questions']} questions, {out['n_offerers']} offerers; overall AUC T {o['auc_T']:.3f}, VA {o['auc_VA']:.3f}, gap {o['gap']['estimate']:+.3f} {o['gap']['ci95']}")
for meas, e in out["measures"].items():
    print(f"\n{meas} (tercile cuts {e['cuts']})")
    for k, s in e["terciles"].items():
        if "auc_T" in s: print("  %-6s n %4d q %4d pos %.2f | AUC T %.3f VA %.3f gap %+.3f [%+.3f, %+.3f] | picks won: full %.2f criteria %.2f (%d questions)" % (k, s["n"], s["n_groups"], s["pos_rate"], s["auc_T"], s["auc_VA_nl"], s["gap_T_minus_VA"], *s["gap_boot"]["ci95"], s["full_model_pick_wins"] or 0, s["criteria_pick_wins"] or 0, s["questions"]))
    if "top_minus_bottom_gap" in e: d = e["top_minus_bottom_gap"]; print("  top - bottom gap %+.3f [%+.3f, %+.3f]; p(A: top > bottom) %.3f, p(B: top < bottom) %.3f" % (d["estimate"], *d["ci95"], e["p_prediction_A(top > bottom)"], e["p_prediction_B(top < bottom)"]))
print("wrote", OUT)
