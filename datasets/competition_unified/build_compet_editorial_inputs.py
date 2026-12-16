#!/usr/bin/env python3
"""Competition editorial-approach (task compet_editorial, paper master table row "Competition editorial-approach"):
inputs of the task's NEW dense model (Llama-3.1-8B LoRA, recipe of record) for the generated-text test.

Population (AtCoder; as built in 2026-06 / 2026-08, read, not changed):
  outputs/v2_analysis/dense_ceiling/cell_ac_l1.parquet    2,495 accepted AtCoder submissions on 1,033 problems, each paired
                                                           with an editorial; label = the "L1" relabel (Claude Sonnet, strict
                                                           R4 prompt: does the submission follow the editorial's core
                                                           algorithmic idea, 1 / 0); text = candidate_code (the submission's
                                                           raw `code` from competition_unified/candidates.parquet)
  methods/taste_decomposition/code_competitions/va/cc_population.csv   the 999 rows (634 problems) that carry the
                                                           articulated bank (35 Gemma-4-31B criteria, 2026-09-29); the paper's
                                                           row is fitted on them (V .743 / VA .734 / T .724 ModernBERT)
  language = candidate_lang of outputs/v2_analysis/comp_fourplatform_cells/union_bank_input.parquet (cpp / python)

Split (by problem = canonical_pid; the dense model never sees a submission of a held-out problem):
  held-out problems H = the shortest prefix of the 634 bank problems in sha256("compet_editorial-heldout|" + canonical_pid)
  order whose bank rows reach the trainer's held-out share (FIXED_EVAL_FRACTION + FIXED_TEST_FRACTION of train + held-out,
  read from methods/dense/train_reward_model.py); eval = H problems at even positions of that order, test = odd positions
  train   = every L1 row whose problem is not in H (bank and non-bank rows)
  eval/test hold the BANK rows of H only; the non-bank rows of H problems are left out of the dense data (keeping them
  in eval/test would break the trainer's fixed 80/10/10 split check; putting them in train would leak the held-out
  problems)

Writes (never overwrites a file whose content differs; an identical file is kept):
  compet_editorial/dense_standard/data.csv              id, text, judgement, group, language, bank   (train + eval + test)
  compet_editorial/dense_standard/split/{train,eval,test}.csv   the same columns
  compet_editorial/compet_editorial_inputs_stats.json   counts and rules

  python3 build_compet_editorial_inputs.py [--check]    (CPU, laptop; --check builds in memory and compares with disk)
"""
from __future__ import annotations

import argparse, hashlib, io, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
L1 = REPO / "outputs/v2_analysis/dense_ceiling/cell_ac_l1.parquet"
LANG = REPO / "outputs/v2_analysis/comp_fourplatform_cells/union_bank_input.parquet"
POP = REPO / "methods/taste_decomposition/code_competitions/va/cc_population.csv"
TRAINER = REPO / "methods/dense/train_reward_model.py"
OUT = HERE / "compet_editorial"; DENSE = OUT / "dense_standard"; STATS = OUT / "compet_editorial_inputs_stats.json"
SALT = "compet_editorial-heldout|"
SPLITS = ("train", "eval", "test")
COLS = ["id", "text", "judgement", "group", "language", "bank"]
H = lambda s: hashlib.sha256(s.encode()).hexdigest()


def trainer_split_rule():
    """the trainer's fixed split fractions and tolerance, read by name"""
    sys.path.insert(0, str(REPO / "methods/taste_decomposition/rung2/pools_ext"))
    from score_bank_ext import names_from
    return names_from(TRAINER, ["FIXED_TRAIN_FRACTION", "FIXED_EVAL_FRACTION", "FIXED_TEST_FRACTION", "SPLIT_FRACTION_ATOL"], extra={"os": os})


def load():
    d = pd.read_parquet(L1)
    assert len(d) == 2495 and d.pair_id.is_unique and set(d.label.astype(str)) == {"0", "1"}
    lang = pd.read_parquet(LANG, columns=["pair_id", "platform", "candidate_lang", "candidate_text", "label"])
    lang = lang[lang.platform == "ac"].set_index("pair_id")
    assert set(lang.index) == set(d.pair_id) and (lang.loc[d.pair_id, "candidate_text"].values == d.candidate_code.values).all()
    assert (lang.loc[d.pair_id, "label"].astype(int).values == d.label.astype(int).values).all()
    pop = pd.read_csv(POP, dtype=str, keep_default_na=False)
    assert len(pop) == 999 and set(pop.id) <= set(d.pair_id)
    out = pd.DataFrame(dict(id=d.pair_id.astype(str), text=d.candidate_code.astype(str), judgement=d.label.astype(int),
                            group=d.canonical_pid.astype(str), language=lang.loc[d.pair_id, "candidate_lang"].astype(str).values,
                            bank=d.pair_id.isin(set(pop.id)).astype(int)))
    pp = pop.set_index("id"); b = out[out.bank == 1].set_index("id")
    assert (b.loc[pp.index, "text"] == pp.text).all() and (b.loc[pp.index, "judgement"].astype(str) == pp.judgement).all()
    assert (b.loc[pp.index, "group"] == pp.group).all() and (b.loc[pp.index, "language"] == pp.language).all()
    return out


def split(d, rule):
    share = rule["FIXED_EVAL_FRACTION"] + rule["FIXED_TEST_FRACTION"]
    probs = sorted(d[d.bank == 1].group.unique(), key=lambda g: H(SALT + g))
    nb = d[d.bank == 1].groupby("group").size(); nall = d.groupby("group").size(); tot = len(d)
    held = train = 0
    for k, g in enumerate(probs, 1):
        held += int(nb[g]); train = tot - int(nall[probs[:k]].sum())
        if held >= share * (held + train):
            break
    hp = probs[:k]; ev, te = set(hp[0::2]), set(hp[1::2])
    s = pd.Series("drop", index=d.index)
    s[~d.group.isin(set(hp))] = "train"
    s[d.group.isin(ev) & (d.bank == 1)] = "eval"
    s[d.group.isin(te) & (d.bank == 1)] = "test"
    return s, hp


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def put(path, data, check=False):
    if path.exists():
        assert path.read_bytes() == data, f"{path} exists with different content: not overwritten (build into a new name)"
        return "identical, kept"
    if check:
        return "missing"
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    return "written"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    rule = trainer_split_rule(); d = load(); s, hp = split(d, rule)
    fr = {k: d[s == k][COLS].reset_index(drop=True) for k in SPLITS}
    data = pd.concat([fr[k] for k in SPLITS], ignore_index=True)
    n = len(data); obs = {k: len(fr[k]) / n for k in SPLITS}
    want = {"train": rule["FIXED_TRAIN_FRACTION"], "eval": rule["FIXED_EVAL_FRACTION"], "test": rule["FIXED_TEST_FRACTION"]}
    ok = {k: bool(np.isclose(obs[k], want[k], atol=rule["SPLIT_FRACTION_ATOL"])) for k in SPLITS}
    gs = {k: set(fr[k].group) for k in SPLITS}
    assert not (gs["train"] & gs["eval"]) and not (gs["train"] & gs["test"]) and not (gs["eval"] & gs["test"]), "a problem is in two splits"
    assert all(ok.values()), f"split fractions {obs} fail the trainer's check {want} +- {rule['SPLIT_FRACTION_ATOL']}"
    # the trainer reads every split with pandas defaults: every text and label must come back unchanged
    rt = {k: pd.read_csv(io.BytesIO(csv_bytes(fr[k]))) for k in SPLITS}
    same = {k: int(sum(str(x) == y for x, y in zip(rt[k].text, fr[k].text))) for k in SPLITS}
    assert all(same[k] == len(fr[k]) for k in SPLITS) and all((rt[k].judgement.values == fr[k].judgement.values).all() for k in SPLITS), same
    c = lambda x: dict(rows=int(len(x)), pos=int(x.judgement.sum()), neg=int((x.judgement == 0).sum()), problems=int(x.group.nunique()),
                       bank_rows=int(x.bank.sum()), cpp=int((x.language == "cpp").sum()), python=int((x.language == "python").sum()))
    stats = dict(source=dict(l1=str(L1.relative_to(REPO)), language=str(LANG.relative_to(REPO)), bank_rows=str(POP.relative_to(REPO))),
                 population=c(d), bank=c(d[d.bank == 1]), split={k: c(fr[k]) for k in SPLITS}, dropped_nonbank_rows_of_heldout_problems=c(d[s == "drop"]),
                 heldout_problems=len(hp), fractions={k: round(obs[k], 4) for k in SPLITS}, trainer_rule=want | dict(atol=rule["SPLIT_FRACTION_ATOL"]),
                 heldout_rule=f"shortest prefix of the 634 bank problems in sha256('{SALT}' + canonical_pid) order with bank rows >= "
                              f"{rule['FIXED_EVAL_FRACTION'] + rule['FIXED_TEST_FRACTION']:.2f} of (train + held-out); eval = even positions, test = odd",
                 csv_roundtrip_identical=same)
    print(json.dumps(stats, indent=1))
    res = {DENSE / "data.csv": put(DENSE / "data.csv", csv_bytes(data), a.check), STATS: put(STATS, (json.dumps(stats, indent=1) + "\n").encode(), a.check)}
    for k in SPLITS:
        res[DENSE / "split" / f"{k}.csv"] = put(DENSE / "split" / f"{k}.csv", csv_bytes(fr[k]), a.check)
    for k, v in res.items():
        print(f"  {v:16s} {k.relative_to(REPO)}")


if __name__ == "__main__":
    main()
