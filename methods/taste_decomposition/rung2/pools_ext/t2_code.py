#!/usr/bin/env python3
"""Pool extension, second wave: GitHub pull requests (2026-11-15).

  code_v3   GitHub PR merged (label 1 = merged, 0 = closed unmerged; group = repository)   pool set "code_v3"

Scored text (one string, the v3 "enriched" record; built by datasets/code-review/build_pr_dense_v3_enriched.py on sk3,
copied to aux/build_pr_dense_v3_enriched.py):
    "Title: {title}\\n\\nDescription: {body}\\n\\nReview comments:\\n{comments}\\n\\nDiff:\\n{diff}"
  title     PR title as scraped (not stripped; "(unknown)" if missing)
  body      PR description, stripped ("(none)" if missing or empty)
  comments  inline review comments, comment id ascending, at most 20, each cut to 400 chars, "- [<author association>] <body>",
            section capped at 16,000 chars, "(none)" if there are none
  diff      the bare diff (the v2 text), cut so that the whole record is at most CAP = 24,000 characters (the diff alone is cut)
  dense     reads this string (data.csv / split text), Llama-3.1-8B LoRA, max_length 2048 tokens (the trainer cuts the tail)
  judge     reads "PULL REQUEST:\\n" + the same string cut to its first 11,600 Gemma-4 tokens (score_code_abank_v3.load_rows:
            tokenizer(text, add_special_tokens=False), decode(ids[:11600]) when longer; 427 of 11,452 held-out rows are cut)

Candidates. A generator writes the TITLE and the DESCRIPTION only. Every other part of the record is the human pull request's:
its review comments (kept in place for every candidate of the pull request: they are part of the scored text, so dropping them
would change the population), its diff, its repository and its 17 test-execution features. The candidate record is rebuilt with
the builder's own prefix template and cap, so a longer description pushes the diff tail out exactly as it would have for a
human row. V = the 17 stored execution features of the pull request (constant within a prompt) + the 18 text features of
readout_code_v3.v_text_features recomputed on the candidate record + n_review_comments (the number of comments shown; constant).

Model of record (paper master table: V .550, VA .631, +mined .638 within repository; closure/code_v3/code_v3_rd_results.json
track_A HONEST VA_nl_within_prev .6307 / new .6377): [V 36 | 83 base criteria + their 83 "applied" (not-NA) indicators |
the 5 A-routed criteria of the decomposition round "rd" + their 5 indicators] (readout_code.main, stage1_slice_code.current_blocks),
cleaned once (median fill + degenerate-column screen), gradient boosting. The rd criteria are scored by score_round_code.py with
the base scorer's system prompt, item view, truncation and parser and a block "CRITERION: <name>\\nDESCRIPTION: <instruction>",
so in this port they are base criteria 84-88 (spec base, BLOCK_D) and fix_base appends the applied indicators in the stored order.

Files in aux/ (copied from sk3 2026-11-15):
  aux/build_pr_dense_v3_enriched.py   the v3 text builder (CAP and the prefix template are read from it by name)
  aux/gemma4_31b_tokenizer/           tokenizer files of the judge (gemma-4-31b-it snapshot 3548789868c5, md5-identical);
                                      needs tokenizers >= 0.20 (the laptop's miniconda python3 has 0.15: use /opt/homebrew/bin/python3.12)
  aux/code_v3_pool_sources.json.gz    the v2 diff (first 24,000 chars, full length, file list) of 320 held-out PRs in pool order,
                                      and the repo_dir -> owner/repo map of the 255 held-out repositories
  aux/code_v3_judge_trunc_sha.json    sha256 of the judge text that transformers 5.12 (sk3 gemma4 env) produces for the 427 cut rows

  python3.12 t2_code.py            CPU checks (prompt parity, round trip, V, frame)
"""
from __future__ import annotations

import ast, glob, gzip, hashlib, json, os, re, sys, types
from pathlib import Path

import numpy as np

import tasks2 as T2

REPO, HERE = T2.REPO, T2.HERE
AUX = HERE / "aux"
C3 = T2.CL / "code_v3"; AB = C3 / "abank_rescore"
ABANK = AB / "score_code_abank_v3.py"                 # base bank scorer of record (the sk3 copy lives under datasets/code-review/dense_standard_v3/abank_rescore)
RDSC = C3 / "score_round_code.py"                     # rd round scorer
VREAD = AB / "readout_code_v3.py"                     # V text features
BUILDER = AUX / "build_pr_dense_v3_enriched.py"
DENSE = "datasets/code-review/dense_standard_v3"
SPLIT = DENSE + "/split"
RD_TAG = "code_v3_rd"
N_POOLS, PER_REPO = 150, 3
GEN_DIFF_CHARS, GEN_MAX_FILES = 6000, 80              # generator prompt only: the diff's first 6,000 characters (cut at a line end), <= 80 file paths

REG, GEN, POOLS = {}, {}, {}
_C = {}


def _once(key, f):
    if key not in _C:
        _C[key] = f()
    return _C[key]


def _fn(path, name):
    return next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)


def _assign_expr(path, func, name):
    """the right-hand side of `name = ...` inside a top-level function of a script, compiled (e.g. the builder's prefix f-string)"""
    node = next(n for n in ast.walk(_fn(path, func)) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    return compile(ast.Expression(node.value), str(path), "eval")


# ------------------------------------------------------------------ the v3 record
def _builder():
    """CAP and the prefix template of build_pr_dense_v3_enriched.main; the section markers are read off the template"""
    def load():
        B = T2.E().names_from(BUILDER, ["CAP"]); pre = _assign_expr(BUILDER, "main", "prefix")
        probe = eval(pre, {"title": "\x00", "body": "\x00", "crend": "\x00"}).split("\x00")
        assert len(probe) == 4, probe                 # "Title: ", "\n\nDescription: ", "\n\nReview comments:\n", "\n\nDiff:\n"
        return dict(CAP=B["CAP"], prefix=pre, marks=probe)
    return _once("builder", load)


def render(title, body, comments, diff_head):
    """the record exactly as build_pr_dense_v3_enriched writes it. diff_head = the diff's first 24,000 characters (enough: the
    diff budget is CAP minus a non-empty prefix)"""
    B = _builder()
    title = title if isinstance(title, str) and title.strip() else "(unknown)"
    body = body if isinstance(body, str) and body.strip() else "(none)"
    prefix = eval(B["prefix"], {"title": title, "body": body, "crend": comments})
    budget = max(0, B["CAP"] - len(prefix))
    return prefix + diff_head[:budget]


def parse(text):
    """stored record -> (title, body, comments, diff part); every held-out record has each marker exactly once"""
    m0, m1, m2, m3 = _builder()["marks"]
    assert text.startswith(m0) and all(text.count(m) == 1 for m in (m1, m2, m3)), "ambiguous record"
    t, rest = text[len(m0):].split(m1); b, rest = rest.split(m2); c, d = rest.split(m3)
    return t, b, c, d


# ------------------------------------------------------------------ judge (Gemma-4-31B)
def _gemma():
    """the judge's tokenizer (tokenizers library; transformers' fast tokenizer wraps the same object). The aux copy first."""
    def load():
        from tokenizers import Tokenizer
        cands = [os.environ.get("CODE_V3_GEMMA_TOKENIZER", ""), str(AUX / "gemma4_31b_tokenizer/tokenizer.json")]
        cands += sorted(glob.glob("/lfs/skampere*/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5*/tokenizer.json"))
        path = next((c for c in cands if c and os.path.exists(c)), None)
        assert path, "gemma-4-31b-it tokenizer.json not found (aux/gemma4_31b_tokenizer/); set CODE_V3_GEMMA_TOKENIZER"
        try:
            return Tokenizer.from_file(path)
        except Exception as e:
            raise RuntimeError(f"tokenizers cannot read {path} ({e}); the Gemma-4 tokenizer needs tokenizers >= 0.20 "
                               "(on the laptop: /opt/homebrew/bin/python3.12)") from e
    return _once("gemma", load)


def _meta():
    return _once("meta", lambda: json.loads((AB / "score_meta.json").read_text()))


_JT = {}


def judge_text(text):
    """score_code_abank_v3.load_rows: the text, or the decode of its first max_text_tokens Gemma tokens (no special tokens,
    no clean-up: equal to transformers 5.12 on all 427 cut held-out rows, aux/code_v3_judge_trunc_sha.json)"""
    if text not in _JT:
        mx = int(_meta()["max_text_tokens"]); ids = _gemma().encode(text, add_special_tokens=False).ids
        _JT[text] = _gemma().decode(ids[:mx], skip_special_tokens=False) if len(ids) > mx else text
    return _JT[text]


def _rd_crit():
    """A-routed, non-collapsed criteria of the decomposition round, in routing-file order (readout_code.main A_ids), with name and
    instruction from <tag>_species.json "selected" (what score_round_code.main scored)"""
    def load():
        sp = json.loads((C3 / f"{RD_TAG}_species.json").read_text())["selected"]; defs = {c["blind_id"]: c for c in sp}
        rt = json.loads((C3 / f"{RD_TAG}_routing_final.json").read_text())["final"]
        rep = json.loads((C3 / f"{RD_TAG}_scores.report.json").read_text())
        coll = {c["blind_id"] for c in rep.get("collapse", []) if c["collapsed"]}
        ids = [x["blind_id"] for x in rt if x["final_route"] == "A" and x["blind_id"] not in coll]
        return [dict(aspect_id=f"rd:{b}", blind_id=b, round="d", name=defs[b]["name"], description=defs[b]["instruction"]) for b in ids]
    return _once("rd", load)


def _judge():
    def load():
        E_ = T2.E()
        S = E_.names_from(ABANK, ["SYS", "parse_tok", "ctx", "blocks_for", "load_criteria"], extra={"OUTDIR": AB})
        R = E_.names_from(RDSC, ["SYS", "parse_tok"])
        assert S["SYS"] == R["SYS"], "rd round system prompt differs from the base bank's"
        base = S["load_criteria"]("portable"); meta = _meta()
        assert [c["aspect_id"] for c in base] == meta["aspect_ids"], "criteria file != score_meta.json aspect ids"
        assert json.loads((C3 / f"{RD_TAG}_scores.report.json").read_text())["max_text_tokens"] == meta["max_text_tokens"]
        rd = _rd_crit()
        crit = eval(_assign_expr(RDSC, "main", "crit"), {"spec": [dict(blind_id=c["blind_id"], name=c["name"], instruction=c["description"]) for c in rd]})
        bb = S["blocks_for"](base) + eval(_assign_expr(RDSC, "main", "blocks"), {"crit": crit})
        allc = base + rd
        assert bb == [E_.BLOCK_D(m) for m in allc], "block layout differs from BLOCK_D"
        return dict(S=S, R=R, base=allc, n_base=len(base), bb=bb)
    return _once("judge", load)


def _spec():
    J = _judge(); SYS, ctx = J["S"]["SYS"], J["S"]["ctx"]
    return dict(base=J["base"], bb=J["bb"], mined=[], p_mined=None, parse_mined=None, parse_base=J["S"]["parse_tok"],
                max_model_len=int(_meta()["max_model_len"]),
                p_base=lambda it, b: f"{SYS}\n\n{ctx(judge_text(it['text']))}\n\n{b}")


def _fix_base(Xb):
    """[83 base | 5 rd] judge scores -> [83 | 83 applied | 5 | 5 applied] (readout_code.blockify, current_blocks)"""
    nb = _judge()["n_base"]; A, D = Xb[:, :nb], Xb[:, nb:]
    return np.column_stack([A, (~np.isnan(A)).astype(float), D, (~np.isnan(D)).astype(float)])


# ------------------------------------------------------------------ V, frame
def _vnames():
    return _once("vnames", lambda: json.loads((AB / "V_names.json").read_text()))


def _vstore():
    def load():
        import pandas as pd
        return pd.read_parquet(AB / "V_matrix_v3.parquet")
    return _once("vstore", load)


def _vt():
    return _once("vt", lambda: T2.E().names_from(VREAD, ["TEST_PATH_RE", "v_text_features"])["v_text_features"])


def _v(items):
    """[17 stored execution features | 18 text features of the record | n_review_comments], the V_names.json order"""
    vn, vt = _vnames(), _vt(); out = []
    for it in items:                                   # candidates carry their pool's execution features; human rows are looked up by id
        f = vt(it["text"]); ve = it["v_exec"] if "v_exec" in it else _vexec()[it["id"]]
        out.append(list(ve) + [f[k] if k in f else float(it[k]) for k in vn["v_text"]])
    return np.array(out, float)


def _frame():
    """all 11,452 held-out rows (dense eval + test = the rows the bank was scored on), V_matrix_v3 order:
    [V 36 | A 83 | A applied 83 | rd 5 | rd applied 5]; the first 202 columns are fusion/t0_rows/code_v3.npz VA_raw"""
    V = _vstore(); vn = _vnames(); ids = [str(i) for i in V.row_id]
    Xs, rid, an = [], [], None
    for s in sorted(glob.glob(str(AB / "scores_shard*.npz"))):
        z = np.load(s, allow_pickle=True); Xs.append(np.asarray(z["X"], float)); rid += [str(x) for x in z["row_ids"]]; an = [str(x) for x in z["a_names"]]
    J = _judge(); assert an == [m["name"] for m in J["base"][:J["n_base"]]], "shard criteria != bank"
    pos = {r: i for i, r in enumerate(rid)}; A = np.vstack(Xs)[[pos[i] for i in ids]]
    z = np.load(C3 / f"{RD_TAG}_scores.npz", allow_pickle=True); zc = [str(c) for c in z["a_ids"]]; zp = {str(r): i for i, r in enumerate(z["row_ids"])}
    rd = _rd_crit(); assert [str(z["a_names"][zc.index(c["blind_id"])]) for c in rd] == [c["name"] for c in rd]
    D = np.asarray(z["X"], float)[[zp[i] for i in ids]][:, [zc.index(c["blind_id"]) for c in rd]]
    bank = np.column_stack([V[vn["v_exec"] + vn["v_text"]].astype(float).values, _fix_base(np.column_stack([A, D]))])
    return dict(ids=ids, y=V.judgement.astype(int).values, groups=V.repo.astype(str).values.astype(object), bank=bank,
                blocks=[("V", 36), ("A_base(score+applied)", 2 * A.shape[1]), ("A_round_d(score+applied)", 2 * D.shape[1])], family="clean_once")


# ------------------------------------------------------------------ held-out rows, pools
def _vexec():
    """row id -> the 17 stored execution features (V_matrix_v3.parquet; read only where V is computed, i.e. on the laptop)"""
    def load():
        V = _vstore(); VE = V[_vnames()["v_exec"]].astype(float).values
        return {str(r): [float(x) for x in VE[k]] for k, r in enumerate(V.row_id)}
    return _once("vexec", load)


def _held():
    """split eval + test rows: stored record, label, repository, has_body, n_review_comments (split column == V_matrix_v3 on all
    11,452 rows). No parquet here, so the judge and dense passes on the GPU box need no pyarrow."""
    def load():
        return [dict(id=f"{r.repo}/{r.pr_number}", y=int(r.judgement), repo=r.repo, text=r.text, has_body=r.has_body,
                     n_review_comments=float(r.n_review_comments)) for r in T2.held_rows(SPLIT).itertuples()]
    return _once("held", load)


def _refs():
    keep = ("id", "y", "text", "n_review_comments")
    return [{k: r[k] for k in keep} for r in T2.pick("code_v3", _held())]


def _sources():
    def load():
        with gzip.open(AUX / "code_v3_pool_sources.json.gz", "rt") as f:
            return json.load(f)
    return _once("sources", load)


def _pool_of(r, src, rmap):
    """pool fields of a held-out row: everything of the record except the title and the description"""
    t, b, c, d = parse(r["text"])
    cands = [s for s in src.get(r["id"], []) if s["diff_head"].startswith(d) and (len(d) == len(s["diff_head"]) or len(r["text"]) >= _builder()["CAP"])]
    if len(cands) != 1:
        return None, (t, b)
    s = cands[0]; om = rmap.get(r["repo"])
    p = dict(pool_id=r["id"], repo=r["repo"], repo_name="/".join(om) if om else r["repo"], comments=c, diff_head=s["diff_head"], diff_len=s["diff_len"],
             files=s["files"], n_review_comments=r["n_review_comments"], v_exec=_vexec()[r["id"]])
    return p, (t, b)


def _pools():
    """150 held-out PRs in sha256("poolsext2-code_v3|<repo/pr>") order: non-empty human description (has_body), non-empty diff part,
    v2 diff found, record rebuilt exactly; at most 3 per repository"""
    S = _sources(); src, rmap = S["diffs"], S["repo_map"]; mk = _builder()["marks"]
    rows = [r for r in _held() if r["has_body"] == "True" and parse(r["text"])[3] != ""]
    out, cnt, skipped = [], {}, []
    for r in T2.pick_pools("code_v3", rows, n=len(rows), key="id"):
        if cnt.get(r["repo"], 0) >= PER_REPO:
            continue
        assert r["id"] in src, f"{r['id']}: no v2 source in aux/code_v3_pool_sources.json.gz (extend the fetch list)"
        p, (t, b) = _pool_of(r, src, rmap)
        if p is None or _item(p, f"{mk[0]}{t}{mk[1]}{b}")["text"] != r["text"]:
            skipped.append(r["id"]); continue
        cnt[r["repo"]] = cnt.get(r["repo"], 0) + 1; out.append(p)
        if len(out) == N_POOLS:
            break
    return dict(prompt_is=f"the pull request's repository (owner/name), file list (<= {GEN_MAX_FILES} paths) and diff (first {GEN_DIFF_CHARS:,} "
                          "characters); title and description are generated; review comments, diff and test-execution features are the "
                          "human pull request's",
                n_heldout_eligible=len(rows), skipped_not_rebuilt=skipped, n_repos=len(cnt), pools=out)


def _split_body(body):
    mk = _builder()["marks"]; assert body.startswith(mk[0])
    t, d = body[len(mk[0]):].split(mk[1], 1)
    return t, d


def _item(p, body):
    t, d = _split_body(body)
    return dict(text=render(t, d, p["comments"], p["diff_head"]), title=t, description=d, n_review_comments=p["n_review_comments"], v_exec=p["v_exec"])


_TITLE = re.compile(r"^\s*(?:[#>*]+\s*)*title\s*\**\s*:\s*(?:\*+\s*)?(.*)$", re.I)          # markdown bold / heading labels
_DESC = re.compile(r"^\s*(?:[#>*]+\s*)*description\s*\**\s*(?::\s*(?:\*+\s*)?(.*))?$", re.I)
_SECTION = re.compile(r"^(?:Diff|Review comments):\s*$", re.M)


def _one_line(s):
    s = re.sub(r"\s+", " ", s).strip().strip("*").strip()
    return s[1:-1].strip() if len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0] else s


def _body(p, raw):
    """generation -> "Title: <title>\\n\\nDescription: <description>" (the record's own two fields), "" drops it.
    Title: the first "Title:" line (markdown, quotes and extra white space removed; the next non-empty line if the label stands
    alone); description: what follows the title, after a "Description:" label if the next non-empty line is one, stripped as
    the builder strips human bodies. Dropped: no title, no description, or a description that carries a line "Diff:" or
    "Review comments:" (no held-out human description does; it would change the record's sections)."""
    lines = (raw or "").strip().split("\n")         # not splitlines(): carriage returns and other separators stay in the text
    if len(lines) > 1 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        lines = lines[1:-1]
    ti = next((i for i, l in enumerate(lines) if _TITLE.match(l)), None)
    if ti is None:
        return ""
    title, k = _one_line(_TITLE.match(lines[ti]).group(1)), ti + 1
    while not title and k < len(lines) and not _DESC.match(lines[k]):
        title, k = _one_line(lines[k]), k + 1
    rest = lines[k:]
    while rest and not rest[0].strip():
        rest = rest[1:]
    if rest and _DESC.match(rest[0]):
        first = _DESC.match(rest[0]).group(1) or ""
        rest = ([first] if first.strip() else []) + rest[1:]
    desc = "\n".join(rest).strip()
    if not title or not desc or _SECTION.search(desc):
        return ""
    mk = _builder()["marks"]
    return f"{mk[0]}{title}{mk[1]}{desc}"


def _task():
    # dense: the three seeds of record, mean probability; registered AUC = pooled eval+test AUC of the 3-seed mean probability from
    # closure/code_v3/dense_seed{42,1,2}/preds_{eval,test}.csv (.7067; within repository, n-weighted over 144 repos with n >= 20 and
    # both classes: .6861; seed 42 alone pooled .6933)
    return dict(domain="Coding", flip=False, pools=T2.std_pools("code_v3"), cands=T2.std_cands("code_v3"),
                body=_body, item=_item, refs=_refs, spec=_spec, v=_v, frame=_frame, fix_base=_fix_base,
                dense=([f"{DENSE}/rm_out_seed{s}/best_model" for s in (42, 1, 2)], 2048, .7067))


REG["code_v3"] = _task
POOLS["code_v3"] = _pools


def _files(p):
    f = p["files"]
    return "\n".join(f[:GEN_MAX_FILES] + ([f"... and {len(f) - GEN_MAX_FILES} more files"] if len(f) > GEN_MAX_FILES else []))


def _gen_diff(p):
    """the diff's first GEN_DIFF_CHARS characters, cut back to a line end (the stored v2 diff is itself cut at 24,000 characters, so
    the total is not stated)"""
    d = p["diff_head"][:GEN_DIFF_CHARS]
    if p["diff_len"] <= GEN_DIFF_CHARS:
        return d
    d = d[:d.rfind("\n") + 1] if "\n" in d else d
    return d + f"[diff truncated after {len(d):,} characters]"


def _user(p):
    return (f"REPOSITORY: {p['repo_name']}\n\nFILES CHANGED ({len(p['files'])}):\n{_files(p)}\n\nDIFF:\n{_gen_diff(p)}")


GEN["code_v3"] = dict(
    base=("Write the title and the description of the GitHub pull request whose changes are shown below, as its author would submit them "
          "to this repository. Describe what the diff does and why; do not invent issue numbers, links, benchmarks or test results that "
          "the diff does not show. Use exactly this layout:\nTitle: <the pull request title, one line>\n\nDescription:\n<the pull request "
          "description, GitHub Markdown>\nOutput only the title and the description - no preamble, no commentary."),
    persona={"human": "You are a real human developer opening this pull request - write like a human, not like an AI. ",
             "veryhuman": "You are a very human open-source contributor with your own habits and small imperfections, writing the pull request the way one specific person on this project would. Do not write like an AI. ",
             "casual": "You are a busy developer opening this pull request quickly between other tasks. ",
             "literary": "You are an experienced senior engineer writing a careful, polished, well-structured pull request for the reviewers. "},
    maxtok=1000, user=_user, brief=None)


# ------------------------------------------------------------------ CPU checks
class _FakeLLM:
    """stands in for vllm.LLM in the original run_batch: records the conversations, answers "1.0" """
    def __init__(self):
        self.convs = []

    def chat(self, convs, sp, use_tqdm=False):
        self.convs += convs
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="1.0")]) for _ in convs]


class _HFTok:
    """the two calls load_rows makes on a transformers tokenizer, served by the judge tokenizer"""
    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [e.ids for e in _gemma().encode_batch(list(texts), add_special_tokens=add_special_tokens)]}

    def decode(self, ids):
        return _gemma().decode(list(ids), skip_special_tokens=False)


def check(n_parity=3):
    import pandas as pd
    E_ = T2.E(); T = T2.get("code_v3"); sp = T["spec"](); J = _judge(); bb = sp["bb"]
    print(f"[spec] base criteria {J['n_base']} + rd {len(sp['base']) - J['n_base']} = {len(sp['base'])}; max_model_len {sp['max_model_len']}, "
          f"max_text_tokens {_meta()['max_text_tokens']}; rd = {[c['blind_id'] for c in _rd_crit()]}")
    # 1. judge text: the truncation path against transformers on sk3, and the stored token lengths
    held = _held(); TJ = json.loads((AUX / "code_v3_judge_trunc_sha.json").read_text()); trunc = TJ["rows"]
    hj = {r["id"]: r for r in held if r["id"] in trunc}
    ok = sum(hashlib.sha256(judge_text(hj[i]["text"]).encode()).hexdigest() == trunc[i]["judge_text_sha256"] for i in trunc)
    print(f"[judge text] cut rows: {len(trunc)}; judge_text == sk3 transformers {TJ['transformers']} on {ok}/{len(trunc)}")
    # 2. prompt parity: the original load_rows + run_batch of both scorers, executed from source with a recording LLM
    O = E_.names_from(ABANK, ["SYS", "parse_tok", "ctx", "blocks_for", "load_criteria", "load_rows", "run_batch"],
                      extra={"OUTDIR": AB, "V3": REPO / DENSE})
    dr, ntr = O["load_rows"](_HFTok(), int(_meta()["max_text_tokens"])); jt = dict(zip(dr.row_id, dr.judge_text))
    print(f"[judge text] original load_rows: {len(dr)} rows, cut {ntr}; port judge_text equal on all held-out rows "
          f"{sum(judge_text(r['text']) == jt[r['id']] for r in held)}/{len(held)}")
    refs = T["refs"](); cut = [r for r in refs if r["id"] in trunc]
    nocm = [r for r in refs if parse(r["text"])[2] == "(none)" and r["id"] not in trunc]
    prow = refs[:n_parity - 2] + cut[:1] + nocm[:1]                  # 3 reference rows: the first, a cut one, one without comments
    ob = O["blocks_for"](O["load_criteria"]("portable")); llm = _FakeLLM(); O["run_batch"](llm, None, [jt[r["id"]] for r in prow], ob)
    po = [c[0]["content"] for c in llm.convs]; pm = [sp["p_base"](r, b) for r in prow for b in bb[:J["n_base"]]]
    print(f"[parity] base: {sum(a == b for a, b in zip(po, pm))}/{len(po)} prompts identical to score_code_abank_v3.run_batch "
          f"(rows {[r['id'] for r in prow]}, cut {[r['id'] in trunc for r in prow]})")
    R = E_.names_from(RDSC, ["SYS", "parse_tok", "run_batch"]); spj = json.loads((C3 / f"{RD_TAG}_species.json").read_text())["selected"]
    crit = eval(_assign_expr(RDSC, "main", "crit"), {"spec": spj}); blocks = eval(_assign_expr(RDSC, "main", "blocks"), {"crit": crit})
    keep = [i for i, c in enumerate(crit) if c["id"] in {x["blind_id"] for x in _rd_crit()}]
    llm = _FakeLLM(); R["run_batch"](llm, None, [jt[r["id"]] for r in prow], blocks)
    pr = {(k // len(blocks), crit[k % len(blocks)]["id"]): c[0]["content"] for k, c in enumerate(llm.convs)}
    same = [pr[(i, c["blind_id"])] == sp["p_base"](r, bb[J["n_base"] + j]) for i, r in enumerate(prow) for j, c in enumerate(_rd_crit())]
    print(f"[parity] rd: {sum(same)}/{len(same)} prompts identical to score_round_code.run_batch ({len(keep)} A-routed of {len(crit)} scored)")
    # 3. V on every held-out row against the stored matrix
    Vs = _vstore(); vn = _vnames(); vp = {str(r): i for i, r in enumerate(Vs.row_id)}
    VV = _v(held); SV = Vs[vn["v_exec"] + vn["v_text"]].astype(float).values[[vp[r["id"]] for r in held]]
    nrc = Vs.n_review_comments.astype(float).values
    print(f"[V] recomputed == V_matrix_v3 on {float(np.isclose(VV, SV, atol=1e-9, equal_nan=True).all(1).mean()):.4f} of {len(held)} rows "
          f"(cells {float(np.isclose(VV, SV, atol=1e-9, equal_nan=True).mean()):.6f}); n_review_comments split column == V_matrix_v3 on "
          f"{sum(r['n_review_comments'] == nrc[vp[r['id']]] for r in held)}/{len(held)}")
    # 4. frame
    fr = T["frame"](); bank = fr["bank"]
    print(f"[frame] bank {bank.shape}, positives {int(fr['y'].sum())}/{len(fr['y'])}, repositories {len(set(fr['groups']))}, family {fr['family']}, "
          f"blocks {fr['blocks']}, NaN {float(np.isnan(bank).mean()):.4f}")
    z = np.load(T2.TD / "fusion/t0_rows/code_v3.npz", allow_pickle=True); zp = {str(i): k for k, i in enumerate(z["ids"])}
    VA = np.asarray(z["VA_raw"], float)[[zp[i] for i in fr["ids"]]]
    print(f"[frame] first {VA.shape[1]} columns == fusion/t0_rows/code_v3.npz VA_raw: {bool(np.array_equal(VA, bank[:, :VA.shape[1]], equal_nan=True))}; "
          f"labels equal {bool((np.asarray(z['y'])[[zp[i] for i in fr['ids']]] == fr['y']).all())}")
    # 5. human round trip through the candidate path on every pool
    pf = HERE / "pools_code_v3.json"
    P = json.loads(pf.read_text())["pools"] if pf.exists() else T2.POOLS["code_v3"]()["pools"]
    byid = {r["id"]: r for r in held}; mk = _builder()["marks"]; n_t = n_v = n_p = n_b = n_b_el = 0
    for p in P:
        r = byid[p["pool_id"]]; t, b, c, d = parse(r["text"]); it = T["item"](p, f"{mk[0]}{t}{mk[1]}{b}")
        n_t += it["text"] == r["text"]; n_v += bool(np.array_equal(_v([it])[0], _v([r])[0]))
        n_p += all(sp["p_base"](it, x) == sp["p_base"](r, x) for x in (bb[0], bb[-1]))
        if t == re.sub(r"\s+", " ", t).strip():            # the generator path (body()) normalises the title to one stripped line
            n_b_el += 1; n_b += T["item"](p, T["body"](p, f"Title: {t}\n\nDescription:\n{b}"))["text"] == r["text"]
    print(f"[round trip] {len(P)} pools: human title + description through item(): record identical {n_t}/{len(P)}, V identical {n_v}/{len(P)}, "
          f"judge prompts (criteria 1 and 88) identical {n_p}/{len(P)}; generator layout through body() + item(): {n_b}/{n_b_el} "
          f"(pools whose human title is already one stripped line)")
    p0 = P[0]; demo = {"plain": "Title: Fix race in cache\n\nDescription:\nUses a lock.\n\n- adds a test",
                       "bold": "**Title:** Fix race in cache\n\n**Description:**\nUses a lock.\n\n- adds a test",
                       "fenced": "```\nTitle: \"Fix race in cache\"\nDescription: Uses a lock.\n\n- adds a test\n```",
                       "next-line": "Title:\nFix race in cache\n\n## Description\nUses a lock.\n\n- adds a test",
                       "no title": "Fix race in cache\n\nUses a lock.", "no description": "Title: Fix race in cache\n\nDescription:\n",
                       "section line": "Title: Fix race\n\nDescription:\nUses a lock.\n\nDiff:\n+x"}
    print("[body] " + "; ".join(f"{k}: {T['body'](p0, v)!r}" for k, v in demo.items()))
    print(f"[pools] {len(P)} pools, repositories {len(set(p['repo'] for p in P))}, max per repository {max(pd.Series([p['repo'] for p in P]).value_counts())}, "
          f"with review comments {sum(p['comments'] != '(none)' for p in P)}, diff longer than the generator budget {sum(p['diff_len'] > GEN_DIFF_CHARS for p in P)}")


if __name__ == "__main__":
    check()
