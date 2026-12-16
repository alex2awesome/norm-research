#!/usr/bin/env python3
"""Emit Table 1 as editable LaTeX: figures/tab_datagrid.tex (2026-09-23).

The .tex file is the artifact of record from now on -- edit it directly.  This
script only exists to regenerate it from creativepreferences_inventory_counts.csv
if the counts change (it will overwrite hand edits; back the .tex up first).

Layout: one column per domain; within each channel block the entries sit in
semantic SLOTS so that horizontally adjacent cells are equivalent (PR merged
next to PR merged, bounty next to bounty, ...).  Each slot is a fixed-height box
with its content vertically centred: bold title, purple/green counts, grey
source fine print underneath.  Titles are deliberately vague; the fine print
names the source(s).  Both New Yorker rows are excluded (retired).  Fiction and
Humor cells are condensed (removals, book deals, magazine picks, awards).
Revision 2 (same day): sources under the numbers, centred slots, one-line column
heads, smaller row labels, footer with a light-blue texts/labels legend.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "creativepreferences_inventory_counts.csv"))))
BY = {r["dataset"]: r for r in rows}

FIELDS = ["Coding", "Math", "Law \\& policy", "Academia", "Journalism", "Fiction", "Humor"]
TTYPES = ["patches; answers", "proofs; answers", "patents; comments", "abstracts",
          "news \\& releases", "short stories", "jokes; sketches"]

# channel block -> list of slots -> 7 entries (None = blank); entry = (title, source, [datasets])
LAYOUT = [
    ("Gatekeeper\\\\verdicts", "a decision-maker accepts or rejects the text", [
        [("PR merged", "GitHub pull requests", ["GitHub PR merged"]),
         ("PR merged", "mathlib pull requests", ["mathlib PR merged"]),
         ("patent granted", "USPTO examiners", ["Patent application granted"]),
         ("paper accepted", "ICLR (OpenReview)", ["ICLR accept/reject"]),
         ("press pickup", "17 outlets: WSJ $\\cdot$ CNBC $\\cdot$ CBS $\\cdot$ Fortune $\\cdot$ NYT \\ldots", ["Editorial pickup (press releases)"]),
         ("book deals", "RoyalRoad market pickup $\\cdot$ Kindle Scout",
          ["Book deals (RoyalRoad market pickup)", "Kindle Scout publisher acceptance"]),
         ("sketch aired", "SNL cut-for-time sketches", ["SNL cut-for-time"])],
        [("accepted \\\\ answer", "Stack Overflow", ["Stack Overflow accepted answer"]),
         ("accepted \\\\ answer", "Math.SE", ["Math.SE accepted answer"]),
         ("comment answered", "Federal Register notice \\& comment", ["Comment received a response"]),
         None,
         None,
         ("removals", "r/WritingPrompts $\\cdot$ r/nosleep $\\cdot$ r/books $\\cdot$ r/asoiaf $\\cdot$ r/gameofthrones",
          ["WritingPrompts mod-removals", "Macro-norm removals (long-form subs)"]),
         ("removals", "r/Jokes $\\cdot$ r/funny $\\cdot$ r/Showerthoughts $\\cdot$ r/nottheonion $\\cdot$ r/me\\_irl",
          ["r/Jokes mod-removals", "Macro-norm removals (humor subs)"])],
    ]),
    ("Expert\\\\curations", "editors or judges select the best texts from a pool", [
        [("bounty award", "Stack Overflow", ["Stack Overflow bounty award"]),
         ("bounty award", "Math.SE", ["Math.SE bounty award"]),
         ("change made", "Federal Register final rules", ["Comment: change made"]),
         ("spotlight / oral", "ICLR 2018--25 $\\cdot$ NeurIPS 2021--25 $\\cdot$ ICML 2023--25", ["Spotlight/oral pick"]),
         ("homepage placement", "NYT $\\cdot$ WSJ $\\cdot$ WaPo $\\cdot$ Guardian $\\cdot$ BBC $\\cdot$ CNN $\\cdot$ LA Times $\\cdot$ Reuters", ["Homepage placement"]),
         ("magazine \\\\ picks", "Reedsy contests $\\cdot$ RoyalRoad magazine $\\cdot$ Wigleaf Top 50",
          ["Reedsy winner/shortlist", "RoyalRoad Community Magazine", "Curated-venue pick (Wigleaf Top 50)"]),
         ("magazine \\\\ picks", "Style Invitational $\\cdot$ McSweeney's",
          ["Style Invitational tiers", "McSweeney's archive"])],
        [("competition editorial", "AtCoder $\\cdot$ LeetCode $\\cdot$ CodeChef $\\cdot$ Codeforces",
          ["Competition editorial-approach match"]),
         ("competition editorial", "AoPS", ["AoPS editorial approach"]),
         None,
         ("best-paper awards", "32 venues: CHI $\\cdot$ ICSE $\\cdot$ FSE $\\cdot$ PLDI $\\cdot$ ICML $\\cdot$ NeurIPS \\ldots", ["Best-paper awards"]),
         None,
         ("awards", "r/bestofWP", ["Reddit awards / best-of (WP)"]),
         ("awards", "@midnight \\#HashtagWars", ["#HashtagWars staff picks"])],
        [("release highlights", "Rust release notes", ["Release-highlight picks (Rust)"]),
         ("release highlights", "mathlib changelog", ["Release-highlight picks (mathlib)"]),
         None, None, None, None, None],
    ]),
    ("Community\\\\votes", "readers vote, follow or engage; signals are aggregated", [
        [("answer votes", "Stack Overflow", ["Stack Overflow answer votes"]),
         ("answer votes", "Math.SE", ["Math.SE answer votes"]),
         ("answer votes", "Law SE", ["Law SE answer votes"]),
         ("citations", "ICLR $\\cdot$ NeurIPS $\\cdot$ ICML, percentile within venue--year", ["Citation percentile"]),
         ("most-read", "BBC most-read list", ["BBC most-read"]),
         ("story upvotes", "r/WritingPrompts", ["Story upvotes (WritingPrompts)"]),
         ("joke upvotes", "r/Jokes", ["Joke upvotes (r/Jokes)"])],
        [("issue reactions", "GitHub linked issues", ["PR linked-issue reactions"]),
         None,
         ("co-signing", "Federal Register comments", ["Comment co-signing"]),
         None,
         ("tweet engagement", "NYT $\\cdot$ CNN $\\cdot$ Reuters $\\cdot$ Guardian $\\cdot$ LA Times $\\cdot$ WaPo $\\cdot$ BBC", ["Tweet engagement"]),
         ("followers", "RoyalRoad", ["RoyalRoad follower counts"]),
         None],
    ]),
]


def fmt(n):
    if n >= 1e6:
        return f"{n/1e6:.1f}M" if n < 1e7 else f"{n/1e6:.0f}M"
    if n >= 1e3:
        return f"{n/1e3:.1f}k" if n < 1e4 else f"{n/1e3:.0f}k"
    return f"{n:,}"


used = set()


def entry(e):
    if e is None:
        return "\\dsblank"
    title, src, members = e
    rs = [BY[m] for m in members]
    used.update(members)
    tx = sum(int(r["texts"]) for r in rs)
    ac = sum(int(r["judgments"]) for r in rs)
    llm = all(r["judgment_type"] == "LLM-derived label" for r in rs)
    lab = "\\dsllm" if llm else fmt(ac)
    return f"\\dsentry{{{title}}}{{{src}}}{{{tx:,}}}{{{fmt(tx)}}}{{{lab}}}"


MACROS = r"""% ---- Table 1 (CreativePreferences data grid), editable LaTeX version -------
% Generated by make_datagrid_tex.py (2026-09-23, rev. 3); hand-edit freely.
% (author's forced title breaks 'accepted \\ answer' / 'magazine \\ picks' and the italic 'i.e.' definitions are kept in the generator)
% One column per domain.  Within a block each column is a stack of \dsentry calls in
% semantic order (PR merged next to PR merged, bounty next to bounty, ...); the outer
% tabular uses m{} columns, so every stack -- and the row label -- is vertically
% centred on the block.  Cells have their natural height; \dsentrysep separates entries.
% \dsentry{title}{source fine print}{texts, full}{texts, short}{labels, short}
% Number layout: \dsvariant = oneline (texts / labels) or stacked (texts over labels).
\ifdefined\dsvariant\else\def\dsvariant{oneline}\fi   % <- oneline or stacked
\ifdefined\dsentry\else
\newlength{\dsw}\newlength{\dslw}\newlength{\dstotal}\newlength{\dsentrysep}
\providecolor{dstexts}{HTML}{46237A}       % purple: labeled texts
\providecolor{dslabels}{HTML}{369661}      % green: preference labels
\providecolor{dsgreenfill}{HTML}{E9F3EC}
\providecolor{dsdeftext}{HTML}{1F5C3A}
\providecolor{dsbluefill}{HTML}{E8F0F7}    % legend background
\providecolor{dsblueline}{HTML}{417497}
\def\dsstackedname{stacked}
\newcommand{\dsllm}{{\scriptsize\color{black!55}LLM-labelled}}
\def\dsllmtok{\dsllm}
% one entry: title / counts / source fine print, then \dsentrysep before the next entry
\newcommand{\dsentry}[5]{%
   \parbox{\dsw}{\centering\small\color{black!80}#1\par}\par\nointerlineskip\vskip3pt
   \def\dstmp{#5}%
   \ifx\dsvariant\dsstackedname
     \parbox{\dsw}{\centering{\color{dstexts}\small\bfseries #3}{\tiny\color{black!60}\ texts}\\[0pt]
       \ifx\dstmp\dsllmtok\dsllm\else{\color{dslabels}\small\bfseries #5}{\tiny\color{black!60}\ labels}\fi\par}%
   \else
     \parbox{\dsw}{\centering{\color{dstexts}\small\bfseries #4}{\footnotesize\color{black!50}\ /\ }%
       \ifx\dstmp\dsllmtok{\scriptsize\color{black!55}LLM}\else{\color{dslabels}\small\bfseries #5}\fi\par}%
   \fi\par\nointerlineskip\vskip3pt
   \parbox{\dsw}{\centering\fontsize{4}{4.8}\selectfont\itshape\color{black!50}#2\par}}
% \dsnext separates consecutive entries in a column (never after the last one, so the cell's box
% is exactly as tall as its ink); \dscol just wraps a column's entries
\newcommand{\dsnext}{\par\nointerlineskip\vskip\dsentrysep}
\newcommand{\dscol}[1]{\parbox[c]{\dsw}{#1}}
% column head: domain (one line) over a one-line description
\newcommand{\dshead}[2]{\parbox{\dsw}{\centering{\normalsize\color{dsdeftext}#1}\\[2pt]{\footnotesize\itshape\color{black!60}#2}\par}}
% \dsrowlabel{label}{definition}
% row label: small-caps name, a short rule in the label colour, then the definition; one box, so the
% m{} column centres the whole block on the row
\newcommand{\dsrowlabel}[2]{%
   \parbox[c]{\dslw}{\centering{\normalsize\color{dsdeftext}#1}\par
      \vskip5pt
      {\footnotesize\itshape\color{black!60}#2}\par}}
% legend chip (bottom right)
\newcommand{\dslegend}{\tikz[baseline=(L.base)]\node[fill=dsbluefill, draw=dsblueline!60, rounded corners=2pt,
   inner sep=4pt, font=\small\bfseries] (L) {{\color{black!65}\mdseries Legend:}\ {\color{dstexts}texts}\,{\color{black!55}/}\,{\color{dslabels}labels}};}
\fi
\setlength{\dsw}{2.4cm}         % entry width (the whole table is then scaled to \textwidth)
\setlength{\dslw}{2.2cm}        % row-label column width
\setlength{\dsentrysep}{13pt}   % vertical space between entries in one column
\setlength{\dstotal}{\dimexpr\dslw+8pt+7\dsw+36pt\relax}   % = tabular width (for the footer)
"""


def _no_space_leak(block):
    # the file is \input inside \resizebox's hbox: every newline after a `}` or `\fi` would become an interword
    # space in front of the table (about 30pt of blank at its left after scaling), so end each line with %
    return "\n".join(l if (not l.strip() or "%" in l) else l + "%" for l in block.split("\n"))


def build():
    out = [_no_space_leak(MACROS)]
    out.append("\\vbox{\\hbox{\\renewcommand{\\arraystretch}{0}%")
    out.append("\\begin{tabular}{@{}c@{\\hspace{8pt}}*{6}{c@{\\hspace{6pt}}}c@{}}")
    out.append(" & " + " & ".join(f"\\dshead{{{f}}}{{{t}}}" for f, t in zip(FIELDS, TTYPES)) + " \\\\[16pt]")
    out.append("\\arrayrulecolor{black!20}\\specialrule{.5pt}{8pt}{10pt}")
    for bi, (label, definition, slots) in enumerate(LAYOUT):
        out.append(f"\\dsrowlabel{{{label}}}{{{definition}}}")
        for ci in range(7):
            ents = [entry(slot[ci]) for slot in slots if slot[ci] is not None]
            out.append("  & \\dscol{" + "\n           \\dsnext\n           ".join(ents) + "}")
        out.append("  \\\\")
        if bi < len(LAYOUT) - 1:
            out.append("\\specialrule{.5pt}{8pt}{8pt}")
    out.append("\\specialrule{.5pt}{8pt}{0pt}")
    out.append("\\end{tabular}\\arrayrulecolor{black}}")
    out.append("\\vskip3pt")
    out.append("\\hbox to\\dstotal{\\parbox[b]{.72\\dstotal}{\\raggedright\\tiny\\color{black!60}"
               "tweet and Reddit label counts are lower bounds.}\\hfil\\dslegend}}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    tex = build()
    path = os.path.join(HERE, "tab_datagrid.tex")
    open(path, "w").write(tex)
    shown = [r for r in rows if r["dataset"] in used]
    print("wrote", path, f"| {len(shown)} datasets shown, {sum(int(r['texts']) for r in shown):,} texts, "
          f"{sum(int(r['judgments']) for r in shown):,} labels; not shown:",
          sorted(set(BY) - used))
