#!/usr/bin/env python3
"""Stage the runnable judge package for Hugging Face (sk3, CPU). Adapters are hard-linked, nothing large is copied twice.

  <out>/
    README.md                     model card, written here from README_release_template.md and the staged numbers
    tasks.json                    one row per task: field, outcome, sizes, held-out AUCs, input fields, adapters
    judge.py  run_judge.sh        the pipeline; it detects the package by tasks.json + repo/ next to it
    requirements-judge.txt  requirements-dense.txt
    repo/                         the project files the pipeline reads (task registry, each task's judge prompt code, criteria,
                                  feature code), at their project paths. The list comes from a traced run (logs/trace_*.txt).
    tasks/<task>/dense/<run>/     adapter_config.json, adapter_model.safetensors   (Llama-3.1-8B LoRA reward model)
    tasks/<task>/heads.joblib     v, va_full, va_top (15 gradient-boosting models each, scikit-learn 1.8.0)
    tasks/<task>/frame.npz        held-out human rows: feature and criterion scores, label, group, id (no text)
    tasks/<task>/frame.meta.json  column sources, criteria with their judge blocks
    tasks/<task>/metrics.json     held-out AUCs of the heads, criterion ranking
    tasks/<task>/fusion.json      stack weights, reference distributions, AUCs on the reference rows
    tasks/<task>/check.json       reference rows recomputed by this pipeline against the stored scores
    tasks/<task>/examples.jsonl   four short human rows (two per label) and expected.jsonl, their scores: the self-test

  python stage_release.py [--out DIR] [--tasks a,b] [--exclude patent_outcome] [--no-examples reedsy_contest]
A task is staged only if it has heads, fusion, a check file and expected example scores. Reference texts (refs/) are never staged.
"""
from __future__ import annotations

import argparse, json, os, re, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = Path(os.environ.get("NR_REPO", HERE.parents[2]))
REPO_ID = "alex2awesome/CreativePreferences-judges"
NAMES = json.load(open(HERE / "task_names.json"))      # task key -> name, label meaning (from datasets/creativepreferences_release/manifest.json)
ORDER = ["Coding", "Math", "Law & policy", "Academia", "Journalism", "Fiction", "Humor"]
DATA_EXT = (".csv", ".gz", ".parquet", ".jsonl", ".npz", ".npy", ".pkl", ".joblib", ".tsv", ".zip")
# never packaged: tables that hold human-written text (populations, splits, pools, generated candidates), stored predictions, the withdrawn patent task's data
DENY = re.compile(r"(population[^/]*\.csv(\.gz)?$|/split/[^/]+\.csv$|/preds_[^/]+\.csv$|/pools_[^/]+\.json$|/candidates_[^/]+\.csv$|/codex_out_[^/]+\.jsonl$|^datasets/patents/|\.parquet$)")
# six registry modules recompute a stored AUC from those tables while a task is loaded. In the packaged copies that call is skipped (JUDGE_PKG is set by judge.py).
# example rows that are not packaged: a signature or a named person in a public comment (found by reading the rows, 2026-12-10);
# rows with an e-mail address or a phone number are dropped by pattern
EXAMPLE_DROP = {"nc_agree": {"NOAA-NMFS-2017-0135-0014"}, "nc_outcome": {"NOAA-NMFS-2017-0135-0014", "NOAA-NMFS-2017-0016-0033"}, "nc_responded": {"NOAA-NMFS-2015-0114-0007"}}
PERSONAL = re.compile(r"([\w.+-]+@[\w-]+\.[\w.]+|(?<!\d)(?:\+?1[ -.])?\(?\d{3}\)?[ -.]\d{3}[ -.]\d{4}(?!\d))")
PATCH = {"t2_compet.py": "_registered_auc", "t2_lawse.py": "_registered_auc", "t2_patents.py": "_registered_auc", "t2_lawacad.py": "registered_auc",
         "t2_reedsy.py": "registered_auc", "t2_wpextra.py": "registered_auc"}


def run_name(d):
    m = re.search(r"rm_out_(seed\d+)", d) or re.search(r"/(seed\d+)/", d)
    return m.group(1) if m else "run"


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def f3(x):
    return "" if x is None or x != x else (f"{x:.3f}"[1:] if 0 <= x < 1 else f"{x:.3f}")


def closure(out, max_mb):
    """project files read by the traced runs -> <out>/repo/<project path>; returns (copied, held back)"""
    seen = set()
    for f in sorted((HERE / "logs").glob("trace_*.txt")):
        seen |= {l.strip() for l in open(f) if l.strip()}
    root = str(REPO) + "/"; mine = str(HERE) + "/"; ok, held, denied, patched = [], [], [], []
    pyc = str(HERE / "pycache_empty")                     # a module loaded from cached bytecode is traced as its .pyc under PYTHONPYCACHEPREFIX: map it back to the source
    seen |= {re.sub(r"\.cpython-\d+(\.opt-\d)?\.pyc$", ".py", p[len(pyc):]) for p in seen if p.startswith(pyc + "/") and p.endswith(".pyc")}
    for p in sorted(seen):
        if not p.startswith(root) or p.startswith(mine) or "__pycache__" in p or not os.path.isfile(p):
            continue
        rel = p[len(root):]; mb = os.path.getsize(p) / 2 ** 20
        if DENY.search(rel):
            denied.append((rel, round(mb, 2))); continue
        if mb > max_mb:
            held.append((rel, round(mb, 1))); continue
        dst = out / "repo" / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst); ok.append((rel, round(mb, 3)))
        if os.path.basename(rel) in PATCH and "/rung2/pools_ext/" in "/" + rel:
            fn = PATCH[os.path.basename(rel)]; src = dst.read_text()
            src2, n = re.subn(r"(?<!def )(?<![\w.])%s\(\)" % fn, '(None if __import__("os").environ.get("JUDGE_PKG") else %s())' % fn, src)
            assert n >= 1, f"{rel}: no call of {fn}() to guard"
            dst.write_text(src2); patched.append((rel, n))
    return ok, held, denied, patched


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "release")); ap.add_argument("--tasks", default="")
    ap.add_argument("--exclude", default="patent_outcome"); ap.add_argument("--no-examples", default=""); ap.add_argument("--max-mb", type=float, default=20)
    a = ap.parse_args(); OUT = Path(a.out); excl = set(a.exclude.split(",")); noex = set(a.no_examples.split(",")); rows = []
    todo = a.tasks.split(",") if a.tasks else sorted(p.name[:-len(".metrics.json")] for p in (HERE / "heads").glob("*.metrics.json"))
    for t in todo:
        src = dict(heads=HERE / "heads" / f"{t}.joblib", frame=HERE / "frames" / f"{t}.npz", meta=HERE / "frames" / f"{t}.meta.json", metrics=HERE / "heads" / f"{t}.metrics.json",
                   fusion=HERE / "fusion" / f"{t}.json", check=HERE / "a_check" / f"{t}.check.json", examples=HERE / "examples" / f"{t}.jsonl", expected=HERE / "examples" / f"{t}.expected.jsonl")
        missing = [k for k, p in src.items() if not p.exists()]
        if t in excl or missing:
            print(f"not staged: {t}" + (" (excluded)" if t in excl else f" (missing {missing})")); continue
        M = json.load(open(src["meta"])); R = json.load(open(src["metrics"])); Fz = json.load(open(src["fusion"])); C = json.load(open(src["check"])); out = OUT / "tasks" / t; runs, used = [], {}
        Cf = HERE / "a_check_full" / f"{t}.check.json"; Cf = json.load(open(Cf)) if Cf.exists() else {}
        for d in M["dense"]["dirs"]:
            rn = run_name(d); used[rn] = used.get(rn, 0) + 1; rn = rn if used[rn] == 1 else f"{rn}_{used[rn]}"; sd = REPO / d
            assert json.load(open(sd / "adapter_config.json"))["base_model_name_or_path"] == "meta-llama/Llama-3.1-8B", d
            for fn in ("adapter_config.json", "adapter_model.safetensors"):
                link(sd / fn, out / "dense" / rn / fn)
            runs.append(rn)
        for k, dst in (("heads", "heads.joblib"), ("frame", "frame.npz"), ("meta", "frame.meta.json"), ("metrics", "metrics.json"), ("fusion", "fusion.json"), ("check", "check.json")):
            link(src[k], out / dst)
        for dst in ("examples.jsonl", "expected.jsonl"):
            if (out / dst).exists():
                (out / dst).unlink()
        n_ex = 0
        if t not in noex:
            rows_ = [json.loads(l) for l in open(src["examples"])]; drop = set(EXAMPLE_DROP.get(t, ())) | {str(r["id"]) for r in rows_ if PERSONAL.search(json.dumps({k: x for k, x in r.items() if k != "v_exec"}))}
            keep = [r for r in rows_ if str(r["id"]) not in drop]; exp = [json.loads(l) for l in open(src["expected"])]; n_ex = len(keep)
            assert [str(r["id"]) for r in rows_] == [str(r["id"]) for r in exp], f"{t}: expected scores are not the example rows'"
            (out / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep)); (out / "expected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in exp if str(r["id"]) not in drop))
            if drop:
                print(f"{t}: {len(drop)} example row(s) not packaged: {sorted(drop)}")
        N = NAMES[t]
        rows.append(dict(task=t, field=M["domain"], name=N["name"], label=N["label"], scores_flipped=M["flip"], dataset_slug=N["release_slug"], in_paper_table=N["in_paper_table"],
                         n_heldout=M["n"], n_reference=Fz["n_refs"], input_fields=M["fields"], has_examples=n_ex > 0, n_examples=n_ex, n_V=M["nV"], n_criteria=sum(c["in_frame"] for c in M["criteria"]),
                         k=R["k"], max_model_len=M["max_model_len"], dense_runs=runs, dense_max_length=M["dense"]["max_length"],
                         auc_v=R["v"]["auc"], auc_va_full=R["va_full"]["auc"], auc_va_top=R["va_top_nested"]["auc"], auc_t_registered=M["dense"]["registered_auc"],
                         fused_variant_full=Fz["modes"]["full"]["variant"], fused_variant_top=Fz["modes"]["top"]["variant"], n_reference_groups=Fz["n_groups"],
                         auc_t_reference=Fz["modes"]["full"]["auc_held_half"]["t"], auc_va_full_reference=Fz["modes"]["full"]["auc_held_half"]["va"],
                         auc_va_top_reference=Fz["modes"]["top"]["auc_held_half"]["va"], auc_fused_full_reference=Fz["modes"]["full"]["auc_held_half"]["fused"],
                         auc_fused_top_reference=Fz["modes"]["top"]["auc_held_half"]["fused"],
                         check=dict(judge_equal_frac_top=C.get("judge_equal_frac"), judge_equal_frac_full=Cf.get("judge_equal_frac"), dense_max_abs_diff=(C.get("dense") or {}).get("max_abs_diff"),
                                    dense_corr=(C.get("dense") or {}).get("corr"))))
    rows.sort(key=lambda r: (ORDER.index(r["field"]) if r["field"] in ORDER else 99, r["task"]))
    shutil.rmtree(OUT / "repo", ignore_errors=True); ok, held, denied, patched = closure(OUT, a.max_mb)
    shutil.copy2(HERE / "judge.py", OUT / "judge.py"); shutil.copy2(HERE / "pkg_run_judge.sh", OUT / "run_judge.sh")
    for fn in ("requirements-judge.txt", "requirements-dense.txt"):
        shutil.copy2(HERE / f"pkg_{fn}", OUT / fn)
    json.dump(rows, open(OUT / "tasks.json", "w"), indent=1)
    json.dump(dict(copied=ok, held_back_over_max_mb=held, denied=denied, patched=patched), open(HERE / "logs" / "closure.json", "w"), indent=1)
    k = rows[0]["k"] if rows else 20
    tab = [f"| task | field | outcome | held-out rows | V | VA, full bank | VA, top {k} | reference rows | T | VA, full | fused, full | fused, top {k} | fusion |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        tab.append(f"| `{r['task']}` | {r['field']} | {r['name']}{'' if r['in_paper_table'] else ' †'} | {r['n_heldout']:,} | {f3(r['auc_v'])} | {f3(r['auc_va_full'])} | {f3(r['auc_va_top'])} | "
                   f"{r['n_reference']} | {f3(r['auc_t_reference'])} | {f3(r['auc_va_full_reference'])} | {f3(r['auc_fused_full_reference'])} | {f3(r['auc_fused_top_reference'])} | {r['fused_variant_full']} |")
    lab = ["| task | label (1 / 0) | input fields |", "|---|---|---|"] + [f"| `{r['task']}` | {r['label']}{' **Scores are flipped: higher = not removed.**' if r['scores_flipped'] else ''} | {', '.join('`%s`' % f for f in r['input_fields'])} |" for r in rows]
    tpl = HERE / "README_release_template.md"
    if tpl.exists():
        card = tpl.read_text().replace("{{TABLE}}", "\n".join(tab)).replace("{{LABELS}}", "\n".join(lab)).replace("{{N_TASKS}}", str(len(rows))).replace("{{K}}", str(k)) \
            .replace("{{N_ADAPTERS}}", str(sum(len(r["dense_runs"]) for r in rows))).replace("{{REPO_ID}}", REPO_ID).replace("{{N_NOEX}}", ", ".join(f"`{t}`" for t in sorted(noex)))
        ex = json.loads(open(OUT / "tasks" / "so_bounty" / "expected.jsonl").readline()) if (OUT / "tasks" / "so_bounty" / "expected.jsonl").exists() else {}
        if ex:
            ex["id"] = "a1"; ex["criteria"] = dict(list(ex["criteria"].items())[:3])
        card = card.replace("{{EXAMPLE_LINE}}", json.dumps(ex))
        (OUT / "README.md").write_text(card)
    data = [(r, m) for r, m in ok if r.endswith(DATA_EXT)]
    print("\n".join(tab)); print(f"STAGED {len(rows)} tasks, {sum(len(r['dense_runs']) for r in rows)} adapters -> {OUT}")
    print(f"closure: {len(ok)} files, {sum(m for _, m in ok):.1f} MB; data-like files {len(data)} ({sum(m for _, m in data):.1f} MB); held back (> {a.max_mb} MB): {held}")
    print(f"denied (human-text tables, predictions): {len(denied)} files, {sum(m for _, m in denied):.1f} MB; patched modules: {patched}")


if __name__ == "__main__":
    main()
