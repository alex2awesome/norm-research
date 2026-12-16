# Porting a task into the pool extension (second wave, 2026-11-11)

Goal: score NEWLY GENERATED texts with a task's articulated model (hand-coded V features + judge
criteria + gradient-boosting head) and its dense model (Llama-3.1-8B LoRA), exactly as the task's
human rows were scored. One module per field (`t2_<group>.py`) fills three dicts that `tasks2.py`
merges. The worked example is `_jokes_removal` in `tasks2.py`; read it first.

## What a module defines

```python
import tasks2 as T2          # helpers: T2.E() (score_bank_ext), T2.jl, T2.mod, T2.load_shards, T2.shard_frame,
                             # T2.fusion_frame, T2.held_rows, T2.pick, T2.pick_pools, T2.std_pools, T2.std_cands, T2.REPO, T2.TD, T2.CL, T2.HERE
REG   = {"<task key>": builder}          # builder() -> entry dict (fields below); built lazily
GEN   = {"<poolset>": {...}}             # how candidates of a pool set are generated
POOLS = {"<poolset>": builder}           # builder() -> dict(prompt_is="...", pools=[...])
```
A *pool set* is a set of prompts with generated candidates; several tasks can share one (two labels on
the same population). A *task* is one row of the paper's master table.

### REG entry
| field | meaning |
|---|---|
| `domain` | Coding / Math / Law & policy / Academia / Journalism / Fiction / Humor |
| `flip` | `True` only where label 1 is the non-preferred class (moderator removal) |
| `pools` | `T2.std_pools("<poolset>")` |
| `cands` | `T2.std_cands("<poolset>")` |
| `body(p, raw)` | cleaned candidate text as a human row would store it; `""` drops the candidate |
| `item(p, body)` | dict of every field the prompt builders, V features and dense model read; **must hold `text` = the dense model's input string, rendered exactly like its training rows** |
| `refs()` | up to 400 held-out HUMAN rows, `T2.pick(task, rows)`; each `dict(id=<frame id>, y=<int label>, **item fields)` |
| `spec()` | `dict(base=[{name, description, ...}], bb=[block strings] (only if the block is not `CRITERION: name\nDESCRIPTION: description\n\nAnswer with one token:`), mined=[...] (from `T2.E().routed(...)`, or `[]`), p_base(it, block), p_mined(it, block) or None, parse_base, parse_mined or None, max_model_len)`; optional `base_from="<sibling task>"` when every item already has base scores under a sibling task |
| `v(items)` | V feature matrix in the stored column order |
| `frame()` | held-out human rows with the STORED bank: `dict(ids, y, groups, bank, blocks=[(name, n_cols)...], family, a_names)`. Use `T2.shard_frame(...)` for tasks stored as `outputs/va_gemma_banks_*/<name>_shard*.npz`, `T2.fusion_frame(task)` for tasks with an adapter in `fusion/f2_cells.py` |
| `dense` | `(adapter dir relative to the repo, max_length, registered held-out AUC)` |
| `fix_base(Xb)` | optional: the task's stored convention for inapplicable cells |

Held-out means the dense model's eval + test rows. The candidate matrix is assembled as
`[V | A_base | mined rounds]`, so `frame()["bank"]` must have that column order; if the stored base
block drops collapsed criteria, return `a_names` (the kept base names, in order).

### GEN entry
`dict(base=<instruction>, persona={"human":..., "veryhuman":..., "casual":..., "literary":...}, maxtok=<int>, user=lambda p: <user message>, brief=None | dict(instruction=<text>, input=lambda p: <Codex input>))`.
Write them in the style of `gen_spec.BASE` / `gen_spec.PERSONA` and `brief_instruction_peer_verdict.txt`:
the base instruction asks for ONE text of the population's kind and "Output only ..."; a brief is a
neutral note-form description written backwards from the human text, with a target length, never
copying its phrases. When a brief is used the generator's user message is `BRIEF:\n{p['brief']}`
(plus any natural context). Use a natural prompt (question, contest prompt, title) whenever the
population stores one; then `brief=None`.

### POOLS builder
150 pools from held-out human rows, `T2.pick_pools(poolset, rows)`. Each pool: `pool_id`, every field
`GEN[...]["user"]` and `REG[...]["item"]` need, and for brief pool sets `source` (the human text) and
`n_words`. Never write a label into a pool.

## Rules
1. Never retype a system prompt, a truncation constant or a parser. Read them from the original
   scorer by name: `T2.E().names_from(path, ["SYS", "parse_tok", ...], extra={...})`.
2. The judge prompt for a human row must be byte-identical to the original scorer's prompt. Where
   the original builder can be imported or executed without a GPU, assert equality on 3 rows.
3. Python 3.11 on the GPU box: no nested same-type quotes and no backslashes inside f-string braces.
4. Edit only your own module. If the interface lacks something, say so in your report.
5. No GPU jobs, no Codex calls, nothing written outside `pools_ext/`. Files that exist only on sk3
   may be read with `ssh -o ConnectTimeout=20 sk3 '<cmd>' < /dev/null` (repo root
   `/lfs/skampere3/0/alexspan/norm-research`) and copied into `pools_ext/aux/` if small (< 50 MB).

## Checks to run (CPU, laptop) and report
```
python3 build_pools2.py <poolset>                                  # pools (+ brief jobs)
python3 -c "import gen_spec as G; p=G.load_pools('<poolset>')[0] ..."   # print one generator prompt (natural-prompt pool sets)
python3 score_bank_ext.py --task <task> --sources qwen14b,phi4 --build-only   # counts + sample prompt
python3 select_ext.py --task <task> --sources qwen14b,phi4 --tag open --check # frame shape + V block: equal_frac must be 1.0
python3 dense_score_ext.py --task <task> --sources qwen14b,phi4 --dry         # dense text sample
python3 -m py_compile t2_<group>.py
```
Report per task: the frame shape, the V-block check line, the prompt-parity result, the natural
prompt or brief design, and every place where the port departs from the original scorer.
