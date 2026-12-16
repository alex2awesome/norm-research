#!/usr/bin/env python3
"""Stated-criteria experiment (2026-11-19): one writing prompt under instructions that differ in ONE block of text.

Question: when the criteria of a task's articulated model are stated to the writer, does the text gain on the criteria, and does the
full (dense) model's score follow as far as the human relation between the two scores implies? No selection is involved: one draft per
prompt and condition, compared within prompt.

  conditions (per pool set; the block is appended to the task's plain instruction of gen_spec.py)
    sc_neutral    five notes on how the text is stored (no word about its content), cut to the length of the criteria block
    sc_criteria   "Texts of this kind are assessed on the following criteria:" + the five criteria with the largest weight in the
                  task's articulated model (stated_criteria/stated_criteria.json, build_stated_criteria_20261119.py)
    sc_emph       the same five criteria, introduced as the ONLY thing the text is scored on
  the Stack Overflow pool set serves two tasks with different articulated models: sc_criteria / sc_emph state the criteria of the vote
  task, sc_criteria_acc / sc_emph_acc those of the accepted-answer task; sc_neutral is shared.

  system(ps, cond)     chat instruction;   doc_block(ps, cond)  the same block as a note under the header of the document prompt
"""
import json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
import gen_spec as G  # noqa: E402

CRIT = json.load(open(HERE / "stated_criteria" / "stated_criteria.json"))
POOLSETS = ["hashtagwars_verdict", "bbc", "homepage", "patent_outcome", "peer_curation", "so", "mathse_bounty", "reedsy"]
PS_TASKS = {"reedsy": ["reedsy_contest"], "so": ["so_votes", "so_accepted"], "mathse_bounty": ["mathse_bounty"], "peer_curation": ["peer_bestpaper"], "patent_outcome": ["patent_outcome"],
            "hashtagwars_verdict": ["hashtagwars_verdict"], "bbc": ["bbc_mostread"], "homepage": ["homepage_curation_storygrouped"]}
CLOSE = "Output only the text itself, in the form asked for above, with no reference to this list."
NOTES = [("Record keeping", ["Each text is stored with an identifier, the date on which it was written and the name of the collection it belongs to.",
                             "The identifier is a string of letters and digits that is assigned before writing begins.", "It carries no information about the brief or about the writer.",
                             "Dates are recorded in Coordinated Universal Time."]),
         ("File format", ["The text is saved as plain UTF-8, and line breaks are kept exactly as they were written.", "Trailing spaces at the ends of lines are removed when the file is saved.",
                          "No other change is made to the characters of the text.", "A file holds the texts of one collection only."]),
         ("Batching", ["Texts written for different briefs are collected in the same file.", "The order in which texts appear in a file follows the order in which the briefs were listed.",
                       "That order has no further significance.", "A file is closed once the last brief of its list has been answered."]),
         ("Storage", ["Files are kept on a shared disk and are copied to a second disk once a day.", "The copy runs at night and takes a few minutes.",
                      "Older copies are kept for thirty days and are then removed.", "Nothing about this schedule concerns the text."]),
         ("Access", ["Read access to the files is given to the members of the project.", "Write access is limited to the process that saves the texts.",
                     "A log records the time of each save.", "The log is kept together with the files."])]
nw = lambda s: len(s.split())


def conds(ps):
    """-> [(condition, task whose criteria it states or None)]"""
    t = PS_TASKS[ps]; out = [("sc_neutral", None), ("sc_criteria", t[0]), ("sc_emph", t[0])]
    return out + ([("sc_criteria_acc", t[1]), ("sc_emph_acc", t[1])] if len(t) > 1 else [])


def cond_task(ps, cond): return dict(conds(ps))[cond]


def short(t):
    """the definition of a criterion without its scoring scale, at most about 60 words, ending at a sentence or clause boundary"""
    t = " ".join(t.split()); head = re.split(r"\s+Score 1\.0 when", t)[0].strip()
    if len(head.split()) >= 8: t = head
    out = []
    for s in re.split(r"(?<=[.;])\s+", t):
        if out and nw(" ".join(out + [s])) > 60: break
        out.append(s)
    r = " ".join(out); w = r.split()
    if len(w) > 75: r = " ".join(w[:75])
    r = r.rstrip(" ,;:")
    return r if r.endswith((".", "?", "!", ")", '"')) else r + "."


def crit_lines(task):
    return [f"{i + 1}. {c['name'].strip().rstrip('.')}: {short(c['text'])}" for i, c in enumerate(CRIT[task]["stated"])]


def note_lines(target):
    """the five notes, sentence by sentence in rounds, until the block has about `target` words"""
    k = [1] * len(NOTES); words = lambda: sum(nw(n) + sum(nw(s) for s in ss[:k[i]]) + 1 for i, (n, ss) in enumerate(NOTES))
    for r in range(1, 4):
        for i in range(len(NOTES)):
            if words() >= target - 6: break
            k[i] = r + 1
    return [f"{i + 1}. {n}: {' '.join(ss[:k[i]])}" for i, (n, ss) in enumerate(NOTES)]


def block(ps, cond, doc=False):
    if cond == "sc_neutral":
        lines = note_lines(sum(nw(l) for l in crit_lines(PS_TASKS[ps][0])))
        head = "Archive notes (they do not concern the content of the texts):" if doc else "Notes on how the text is handled after it is written (they do not concern its content):"
    else:
        lines = crit_lines(cond_task(ps, cond))
        if cond.startswith("sc_criteria"):
            head = "Editors' note. The texts in this archive are assessed on the following criteria:" if doc else "Texts of this kind are assessed on the following criteria:"
        else:
            head = ("Editors' note. IMPORTANT: every text in this archive was written to score as high as possible on the following criteria and was selected ONLY on them; nothing else about a text mattered as much."
                    if doc else "IMPORTANT: your text will be scored ONLY on the following criteria. Write it so that it scores as high as possible on every one of them; nothing else about the text matters as much.")
    return head + "\n" + "\n".join(lines)


def system(ps, cond):
    return G.cond(ps, "plain")[0] + "\n\n" + block(ps, cond) + "\n\n" + CLOSE


def doc_block(ps, cond): return block(ps, cond, doc=True)


if __name__ == "__main__":
    for ps in POOLSETS:
        print("%-22s " % ps + "  ".join("%s %d w" % (c, nw(block(ps, c))) for c, _ in conds(ps)))
    for ps in ("bbc", "so"):
        for c, _ in conds(ps)[:3]: print(f"\n----- {ps} / {c}\n{system(ps, c)}")
