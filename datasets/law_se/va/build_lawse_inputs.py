#!/usr/bin/env python3
"""Law Stack Exchange, accepted and well-voted answer (Law & policy, task law_se): inputs of the judge and of the dense model, built
from the frozen balanced set datasets/law_se/built/law_se_balanced.csv.gz (3,606 rows; split = md5(question_id) % 80/10/10 by
splits.split_of; membership is not changed).

  built text = "Question: <title>\\n\\n<question body>\\n\\nAnswer: <answer>" (build_law_se_pool.write_pool._make_text; the bodies are
               HTML-stripped and whitespace-collapsed, so the two separators are the only newlines of a row)
  label      = judgement: 1 = accepted by the asker and score >= 3; 0 = not accepted and score <= 1 (the manifest's neg_max fallback)
  group      = question_id (all answers of a question sit on one side of the split)

title / question body / answer are recovered from the built text by its two separators, and the recovery is checked by executing
write_pool's own nested _make_text on them (every row must reproduce `text`). tags = question_tags as stored ("a|b|c").

Writes (never overwrites a file whose content differs; an identical file is left as it is):
  va/lawse_population.csv.gz        judge population = EVERY row (train, eval and test; the set is balanced and small, so nothing is
                                    sampled): id (= answer_id), question_id, split, label, title, tags, q_body, answer; built row order
  va/lawse_population_stats.json    counts
  dense_standard/data.csv           id, text, judgement, group: every row. text = the so_accepted "qtrunc" view (pools_ext/t2_qa.qtrunc,
                                    unchanged): the judge context of score_so_votes_bank.build_so_votes (title, tags, char-truncated
                                    question body, char-truncated answer), with the question body token-cut so that the whole string
                                    fits 1,024 Llama-3.1 tokens (the body is dropped when the answer alone fills the window)
  dense_standard/split/{train,eval,test}.csv   the same columns, one file per frozen split

  python3 build_lawse_inputs.py [--check]      (--check: build in memory and compare with the files on disk; writes nothing)
"""
from __future__ import annotations

import argparse, ast, gzip, io, json, sys, types
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LAW = HERE.parent
REPO = LAW.parents[1]
BUILT = LAW / "built/law_se_balanced.csv.gz"
POOL_BUILDER = LAW / "build_law_se_pool.py"
DENSE = LAW / "dense_standard"
POP = HERE / "lawse_population.csv.gz"
STATS = HERE / "lawse_population_stats.json"
SPLITS = ("train", "eval", "test")
Q_PREFIX, Q_SEP, A_SEP = "Question: ", "\n\n", "\n\nAnswer: "        # the layout of write_pool._make_text, checked on every row below
WINDOW = 1024                                                         # dense max_length of record (run_dense_train.sh)


def nested(path, outer, inner, ns):
    """the function `inner` defined inside the top-level function `outer` of `path`, executed from source"""
    tree = ast.parse(Path(path).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    node = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == inner)
    ns = dict(ns); exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns[inner]


def load_built():
    d = pd.read_csv(BUILT, dtype=str, keep_default_na=False)
    assert d.answer_id.is_unique and set(d.judgement) == {"0", "1"} and set(d.split) == set(SPLITS)
    sys.path.insert(0, str(LAW))
    from splits import split_of
    assert (d.question_id.map(split_of) == d.split).all(), "split column differs from splits.split_of(question_id)"
    assert (d.groupby("question_id").split.nunique() == 1).all()
    return d


def recover(d):
    """(title, q_body, answer) of every row from the built text; checked against write_pool._make_text executed from source"""
    assert (d.text.str.count("\n") == 4).all(), "a row whose text has other newlines than the two separators"
    out = []
    for t in d.text:
        q, a = t.split(A_SEP, 1)
        assert q.startswith(Q_PREFIX)
        title, body = q[len(Q_PREFIX):].split(Q_SEP, 1)
        out.append((title, body, a))
    rec = pd.DataFrame(out, columns=["title", "q_body", "answer"], index=d.index)
    qs_map = {int(r.question_id): dict(title=x.title, body_stripped=x.q_body) for r, x in zip(d.itertuples(), rec.itertuples())}
    make_text = nested(POOL_BUILDER, "write_pool", "_make_text", {"qs_map": qs_map})
    bad = sum(make_text(types.SimpleNamespace(question_id=r.question_id, answer_text=x.answer)) != r.text for r, x in zip(d.itertuples(), rec.itertuples()))
    return rec, bad


def dense_texts(pop):
    """-> (qtrunc texts, number of rows whose question body was token-cut, number whose body was dropped)"""
    sys.path.insert(0, str(REPO / "methods/taste_decomposition/rung2/pools_ext"))
    import t2_qa
    ctx = t2_qa._once("so_judge", t2_qa._so_judge)["ctx_so"]
    items = [dict(question=r.title, tags=r.tags, q_body=r.q_body, answer=r.answer) for r in pop.itertuples()]
    texts = [t2_qa.qtrunc(it, WINDOW) for it in items]
    dropped = sum(t2_qa.QT_DROPPED in t for t in texts)
    return texts, sum(t != ctx(it) for t, it in zip(texts, items)) - dropped, dropped


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def put(path, data, gz=False, check=False):
    """write `data` (bytes) to path unless the file exists; an existing file must hold the same content"""
    if path.exists():
        old = gzip.decompress(path.read_bytes()) if gz else path.read_bytes()
        assert old == data, f"{path} exists with different content: not overwritten (build into a new name)"
        return "identical, kept"
    if check:
        return "missing"
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
            z.write(data)
        data = buf.getvalue()
    path.write_bytes(data)
    return "written"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    d = load_built()
    rec, bad = recover(d)
    print(f"[render] write_pool._make_text reproduces `text` on {len(d) - bad} of {len(d)} rows")
    assert bad == 0
    pop = pd.DataFrame(dict(id=d.answer_id, question_id=d.question_id, split=d.split, label=d.judgement.astype(int), title=rec.title,
                            tags=d.question_tags, q_body=rec.q_body, answer=rec.answer))
    texts, n_cut, n_drop = dense_texts(pop)
    data = pd.DataFrame(dict(id=pop.id, text=texts, judgement=pop.label, group=pop.question_id))
    sp = {s: data[pop.split.values == s] for s in SPLITS}
    held = pop[pop.split.isin(["eval", "test"])]
    c = lambda x, y="label", g="question_id": dict(rows=int(len(x)), pos=int((x[y] == 1).sum()), questions=int(x[g].nunique()))
    cd = lambda x: c(x, "judgement", "group")
    stats = dict(
        source=str(BUILT.relative_to(REPO)), population=dict(total=c(pop), **{s: c(pop[pop.split == s]) for s in SPLITS}, heldout=c(held)),
        dense=dict(data=cd(data), **{s: cd(sp[s]) for s in SPLITS}, fractions={s: round(len(sp[s]) / len(data), 4) for s in SPLITS},
                   view=f"t2_qa.qtrunc (the so_accepted rule), window {WINDOW} Llama-3.1 tokens",
                   rows_question_body_token_cut=int(n_cut), rows_question_body_omitted=int(n_drop)),
        answer_chars=dict(median=int(pop.answer.str.len().median()), max=int(pop.answer.str.len().max()), over_5000=int((pop.answer.str.len() > 5000).sum())),
        q_body_chars=dict(median=int(pop.q_body.str.len().median()), max=int(pop.q_body.str.len().max()), over_2400=int((pop.q_body.str.len() > 2400).sum())))
    print(json.dumps(stats, indent=1))
    res = {POP: put(POP, csv_bytes(pop), gz=True, check=a.check),
           STATS: put(STATS, (json.dumps(stats, indent=1) + "\n").encode(), check=a.check),
           DENSE / "data.csv": put(DENSE / "data.csv", csv_bytes(data), check=a.check)}
    for s in SPLITS:
        res[DENSE / "split" / f"{s}.csv"] = put(DENSE / "split" / f"{s}.csv", csv_bytes(sp[s]), check=a.check)
    for k, v in res.items():
        print(f"  {v:16s} {k}")


if __name__ == "__main__":
    main()
