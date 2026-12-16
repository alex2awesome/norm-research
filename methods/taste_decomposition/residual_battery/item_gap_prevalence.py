#!/usr/bin/env python3
"""Every descriptive insight from the item-level reads, measured on ALL held-out items of its task (2026-09-26).

Purpose: consolidate all the qualitative/descriptive text insights per task and list them
by % presence throughout the task datasets. Each insight (from the 16 Claude reads and the Codex-vs-Claude
adjudication, notes/2026-09-26__item-gap-adjudication-codex-vs-claude.md) is measured one of three ways:
  rx      a regular expression over the item text (or a part of it)
  col     a structural column of items.csv (answer position, question id, a declared nuisance score) or group size
  judge   the judge of record's score on a criterion stating the property (close_feat1_scores.npz; present = score >= .5)
For each: share of all E items with it, share among preferred (y=1) and not preferred (y=0), label AUC of the
indicator (> .5 = more common among preferred), and its share in the high-gap and the matched articulable groups by
class (the contrast the reads were based on). Properties no method can measure are listed with "not measured".
Local, CPU. Usage: python item_gap_prevalence.py  ->  notes/2026-09-26__item-gap-insights-by-prevalence.md
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs" / "item_gaps_v2"
ROWS = REPO / "methods" / "taste_decomposition" / "fusion" / "t0_rows"
NOTE = REPO / "notes" / "2026-09-26__item-gap-insights-by-prevalence.md"
FEAT = json.loads((Path(__file__).resolve().parent / "item_gap_features_v1.json").read_text())
I = re.I | re.S


def part(text, cell):
    """The part of the item text a property is about."""
    if cell.startswith("mathse"):
        return text.split("ANSWER:", 1)[-1]
    if cell == "cw_community":
        return text.split("STORY:", 1)[-1]
    if cell == "aops_curation":
        return text.split("Solution:", 1)[-1]
    if cell in ("bbc_mostread", "homepage_curation_storygrouped"):
        return text.split("CONTEXT:", 1)[0].replace("HEADLINE:", "").strip()
    if cell == "hashtagwars_verdict":
        return text.split("TWEET:", 1)[-1]
    return text


def dialogue_share(t):
    q = re.findall(r"[\"“][^\"”]{1,600}[\"”]", t)
    return sum(len(x) for x in q) / max(1, len(t))


QUOTE20 = r"[\"“][^\"”]{25,300}[\"”]"
ORG = r"\b(association|council|coalition|federation|society|institute|university|college|company|corporation|inc\.|llc|l\.l\.c|department|agency|board|commission|alliance|network|foundation|center|centre|chamber|union|authority|district|county|city of|state of)\b"
GLOBAL_SOUTH = r"\b(India|Pakistan|Bangladesh|Nigeria|Kenya|Ethiopia|Sudan|Congo|Uganda|Zimbabwe|South Africa|Myanmar|Afghanistan|Iraq|Syria|Yemen|Iran|Sri Lanka|Nepal|Philippines|Indonesia|Brazil|Venezuela|Colombia|Mexico|Peru|Chile|Argentina|Haiti|Egypt|Libya|Tunisia|Somalia|Mali|Niger|Burkina|Cameroon|Ghana|Senegal|Rwanda|Mozambique|Malawi|Zambia|Bolivia|Ecuador|Honduras|Guatemala|Nicaragua|Lebanon|Gaza|Palestin|Turkey|Saudi|Thailand|Cambodia|Vietnam|Malaysia|Hong Kong|North Korea)\b"
BENCH = r"\b(ImageNet|CIFAR|MNIST|COCO|GLUE|SuperGLUE|SQuAD|WMT|Penn Treebank|WikiText|Atari|MuJoCo|D4RL|KITTI|Cityscapes|LibriSpeech|OGB|Cora|Citeseer|ShapeNet|CelebA|LSUN|Omniglot|miniImageNet|MMLU|GSM8K|HumanEval|VQA|IWSLT|BLEU)\b"
REPO_RX = r"anonymous\.4open\.science|github\.com|gitee\.com|gitlab\.com|code (is|will be) (publicly )?(available|released)|available at https?://"

# (label, bin, method, spec). spec: regex string (+ optional part flag), a callable on (text, part, row), or a judge
# statement key. bins: SPURIOUS / GENUINE / MEASURABLE / UNEXPLAINED.
P = {
    "cw_community": [
        ("Feature-thread tag in the prompt ([TT], [IP], [CW], [OT])", "SPURIOUS", "rx_full", r"^\s*PROMPT:\s*\[(?!WP\])[A-Za-z]{2,3}\]"),
        ("Single narrating voice: under 3% of the story's characters in quotes", "GENUINE", "fn", lambda t, p, r: dialogue_share(p) < .03),
        ("Dialogue-heavy: 25% or more of the story's characters in quotes", "GENUINE", "fn", lambda t, p, r: dialogue_share(p) >= .25),
        ("Author note outside the fiction (edit, feedback request, apology, cross-post)", "SPURIOUS", "rx", r"\bedit\s*\d*\s*:|feedback|constructive criticism|first (time|story|post)|sorry (for|if|about)|forgive (any|my)|on mobile|cross-?post|/?r/\w+"),
        ("Serialised part or excerpt (part 2, to be continued)", "MEASURABLE", "rx", r"\bpart (\d+|one|two|three|i{1,3}|iv)\b|to be continued|\(cont(inued)?\)"),
        ("Very short piece (under 1,000 characters)", "UNEXPLAINED", "fn", lambda t, p, r: len(p) < 1000),
        ("Payoff on a reference the reader must already know", "GENUINE", "judge", 3),
        ("Withholds a key fact about its situation or narrator", "GENUINE", "judge", 1),
        ("Uses the prompt as a springboard and goes elsewhere", "GENUINE", "judge", 2),
        ("Written as a document or account (report, chronicle, log, letter)", "GENUINE", "judge", 4),
        ("Scenes of dialogue that do not change the situation", "GENUINE", "judge", 5),
        ("Author note outside the fiction (judge)", "SPURIOUS", "judge_sp", 0),
        ("Hook in the first line; slow openings fail", "MEASURABLE", "none", None),
        ("Rough mechanics tolerated when the concept carries", "GENUINE", "none", None),
    ],
    "jokes_community": [
        ("Worn-out standard (stock-material score 8 or more)", "SPURIOUS", "col", ("nuis__r3:B01", ">=", 8)),
        ("Joke deferred to the comments or left unfinished on purpose", "SPURIOUS", "rx", r"(real )?(joke|punch ?line).{0,40}(comments?|below)|in the comments|sometimes i don'?t (end|finish)"),
        ("About the subreddit, reposting or the poster's own joke-telling", "GENUINE", "rx", r"r/jokes|this sub\b|\bthe sub\b|repost|upvote|karma|reddit|\bmods?\b"),
        ("Says it works better out loud", "GENUINE", "rx", r"(say|read) (it|this) (out ?loud|aloud|fast)|works better (spoken|out ?loud|said)|out loud"),
        ("Transmission damage (^^^, zero-width spaces, escaped markup)", "SPURIOUS", "rx", r"\^\^\^|&amp;#x200b;|&#x200b;|​|&gt;|&lt;|\\\*"),
        ("Same joke (normalised text) appears more than once in the task", "UNEXPLAINED", "dup", None),
        ("Pun by sound or spelling, including one the text does not spell out", "GENUINE", "judge", 0),
        ("Punchline left out; the reader completes it from a template", "GENUINE", "judge", 1),
        ("Deadpan literal statement that refuses to be a joke", "GENUINE", "judge", 2),
        ("Setup and punchline paced with punctuation or line breaks", "GENUINE", "judge", 3),
        ("A well-worn standard (judge)", "SPURIOUS", "judge", 4),
        ("A move regular readers would treat as cheap or overused", "GENUINE", "judge", 5),
        ("Refers to the subreddit or reposting (judge)", "SPURIOUS", "judge_sp", 0),
        ("Payoff is only the slur or shock", "MEASURABLE", "none", None),
    ],
    "mathse_vote_score": [
        ("Not the first answer on the thread", "SPURIOUS", "col", ("nuis__STRUCT:is_first", "==", 0)),
        ("Newer question (question id above 2,000,000)", "SPURIOUS", "fn", lambda t, p, r: float(re.sub(r"\D", "", str(r["group"])) or 0) > 2_000_000),
        ("Answer says it supplements earlier answers", "SPURIOUS", "rx", r"other answers?|as noted in|as .{0,30} (pointed out|noted|showed|mentioned)|already (been )?(answered|shown|proved|given)|another (way|approach|proof)|(simpler|shorter|alternative) (proof|approach|way)|complement(ary)? (to|note)"),
        ("Short answer (under 300 characters)", "GENUINE", "fn", lambda t, p, r: len(p.strip()) < 300),
        ("Substance is a pointer (a link or 'see ...') in a short answer", "GENUINE", "fn", lambda t, p, r: len(p) < 600 and bool(re.search(r"https?://|\bsee (here|this|the|also)\b|wikipedia", p, I))),
        ("Opens with a verdict on the asker's attempt", "GENUINE", "fn", lambda t, p, r: bool(re.match(r"\s*(yes\b|no\b|correct|you('re| are) (right|correct|wrong)|your (answer|proof|argument|solution|reasoning|approach) (is|looks)|this is (correct|wrong|not)|that'?s (right|correct|wrong))", p, I))),
        ("Macro preamble (\\newcommand, \\DeclareMathOperator)", "SPURIOUS", "rx", r"\\newcommand|\\DeclareMathOperator|\\def\\"),
        ("Engages the asker's own attempt or wording (judge)", "GENUINE", "judge", 0),
        ("Verdict in the first sentence (judge)", "GENUINE", "judge", 1),
        ("A hint or pointer that leaves the rest to the asker (judge)", "GENUINE", "judge", 2),
        ("Corrects a misconception in the question (judge)", "GENUINE", "judge", 3),
        ("Complete, self-contained derivation (judge)", "MEASURABLE", "judge", 4),
        ("Presents itself as an additional answer (judge)", "SPURIOUS", "judge_sp", 0),
        ("Niche advanced topic with a small audience", "SPURIOUS", "none", None),
    ],
    "mathse_accepted_verdict": [
        ("Not the first answer on the thread", "SPURIOUS", "col", ("nuis__STRUCT:is_first", "==", 0)),
        ("Answer says it supplements earlier answers", "SPURIOUS", "rx", r"other answers?|as noted in|as .{0,30} (pointed out|noted|showed|mentioned)|already (been )?(answered|shown|proved|given)|another (way|approach|proof)|(simpler|shorter|alternative) (proof|approach|way)|complement(ary)? (to|note)"),
        ("Ranks itself against the other answers ('overkill', 'much simpler')", "SPURIOUS", "rx", r"overkill|way too complicated|much simpl|simpler than|shorter than|more elementary than|less (elegant|complicated)"),
        ("Comment-shaped reply (short, asks for clarification)", "MEASURABLE", "fn", lambda t, p, r: len(p) < 400 and bool(re.search(r"\?\s*$|do you mean|could you (clarify|explain)|what do you mean", p.strip(), I))),
        ("Deliberately partial ('you should be able to finish')", "GENUINE", "rx", r"you (should|can|could) (be able to )?(figure|finish|complete|do|work) |left (to you|as an exercise)|i'?ll leave|i leave (the rest|it|this)|try (to|it) yourself|can you (take it|continue)"),
        ("Opens with a verdict", "GENUINE", "fn", lambda t, p, r: bool(re.match(r"\s*(yes\b|no\b|correct|you('re| are) (right|correct|wrong)|your (answer|proof|argument|solution|reasoning) (is|looks)|this is (correct|wrong|not)|that'?s (right|correct|wrong))", p, I))),
        ("Soft question (reference, advice, how to learn)", "GENUINE", "fn", lambda t, p, r: bool(re.search(r"\b(book|textbook|reference|resource|advice|how (to|do i|can i) (learn|study|get better|improve|notice)|recommend)", t.split("ANSWER:")[0], I))),
        ("Macro preamble (\\newcommand)", "SPURIOUS", "rx", r"\\newcommand|\\DeclareMathOperator|\\def\\"),
        ("Engages the asker's own attempt or wording (judge)", "GENUINE", "judge", 0),
        ("Verdict in the first sentence (judge)", "GENUINE", "judge", 1),
        ("A hint that leaves the rest to the asker (judge)", "GENUINE", "judge", 2),
        ("Corrects a misconception in the question (judge)", "GENUINE", "judge", 3),
        ("Complete, self-contained derivation (judge)", "MEASURABLE", "judge", 4),
        ("Presents itself as an additional answer (judge)", "SPURIOUS", "judge_sp", 0),
        ("Self-answer by the asker", "SPURIOUS", "none", None),
    ],
    "peer_verdict": [
        ("Repository or anonymised code link", "SPURIOUS", "rx", REPO_RX),
        ("'Extensive' or 'comprehensive' experiments", "MEASURABLE", "rx", r"\b(extensive|comprehensive) (experiments?|experimental|evaluations?|empirical)"),
        ("'We show / prove / find that'", "GENUINE", "rx", r"\bwe (show|prove|find|demonstrate|establish|argue) that\b"),
        ("Overturns or qualifies an accepted belief (surprisingly, contrary to, than previously assumed)", "GENUINE", "rx", r"contrary to|challeng(e|es|ing) the|than previously (thought|assumed|believed)|widely (held|believed|assumed)|commonly (believed|assumed)|surprising(ly)?|counter-?intuitive|misconception|not as (effective|good|robust)"),
        ("Promotional closing (paves the way, opens new avenues, we believe)", "MEASURABLE", "fn", lambda t, p, r: bool(re.search(r"paves? the way|opens? (up )?(new|a) (avenue|direction|door)|sheds? (new )?light|new paradigm|we believe|future research|promising (direction|avenue)|broad(er)? impact", " ".join(re.split(r"(?<=[.!?])\s+", t.strip())[-2:]), I))),
        ("Short abstract (under 800 characters)", "MEASURABLE", "fn", lambda t, p, r: len(t) < 800),
        ("'Novel'", "MEASURABLE", "rx", r"\bnovel\b"),
        ("Neuroscience or cognition motivation", "UNEXPLAINED", "rx", r"\b(neuro\w*|brain|cortex|cortical|cognitive|biologically plausible|hippocamp\w*)\b"),
        ("Finding about a class of methods or a widely held belief (judge)", "GENUINE", "judge", 0),
        ("Overturns or qualifies an accepted explanation (judge)", "GENUINE", "judge", 1),
        ("No numeric claim, no claim to beat prior methods (judge)", "GENUINE", "judge", 2),
        ("Modifies one component of a named existing method (judge)", "MEASURABLE", "judge", 3),
        ("Ends with a broad claim of significance (judge)", "MEASURABLE", "judge", 4),
        ("Compliance apparatus: code link, reproducibility, 'extensive experiments' (judge)", "SPURIOUS", "judge_sp", 0),
        ("The full model recognises a famous paper", "SPURIOUS", "none", None),
    ],
    "peer_revealed": [
        ("Title names a method with an acronym or colon ('FastGCN: ...')", "MEASURABLE", "fn", lambda t, p, r: bool(re.match(r"\s*[A-Z][A-Za-z0-9\-+]*[A-Z0-9][A-Za-z0-9\-+]*\s*:", t))),
        ("No number and no beat-claim in the abstract", "GENUINE", "fn", lambda t, p, r: not re.search(r"\d", t.split("\n", 1)[-1]) and not re.search(r"outperform|state[- ]of[- ]the[- ]art|surpass|better than|beats?\b|improv(es|ing) (over|upon)", t, I)),
        ("Named benchmark in the abstract", "MEASURABLE", "rx", BENCH),
        ("Application outside ML: biology, neuroscience, physics, medicine", "SPURIOUS", "rx", r"\b(neuro\w*|brain|protein\w*|molecul\w*|genom\w*|biolog\w*|clinical|medical|drug|chemi\w*|physic\w*|materials?)\b"),
        ("Truncated or fragmentary abstract (under 400 characters)", "SPURIOUS", "fn", lambda t, p, r: len(t) < 400),
        ("Introduces a named method, dataset or framework for reuse (judge)", "MEASURABLE", "judge", 0),
        ("No numeric claim, no claim to beat prior methods (judge)", "GENUINE", "judge", 1),
        ("General-purpose learning problem rather than an application domain (judge)", "SPURIOUS", "judge", 2),
        ("Mainly theoretical (judge)", "MEASURABLE", "judge", 3),
        ("Older paper (2019 or earlier)", "SPURIOUS", "none", None),
    ],
    "peer_curation": [
        ("Efficiency or compression (pruning, quantisation, distillation, LoRA, KV cache)", "MEASURABLE", "rx", r"prun\w*|quantiz\w*|distill\w*|compress\w*|binar(y|ized) (neural )?network|low[- ]rank|sparsit\w*|lora\b|kv[- ]cache|efficien(t|cy)"),
        ("Adversarial robustness or certified defence", "MEASURABLE", "rx", r"adversarial|certified|robustness|attack|defen[cs]e"),
        ("Applied science (protein, molecule, physics, climate, medicine)", "MEASURABLE", "rx", r"\b(protein\w*|molecul\w*|chemi\w*|physic\w*|climate|medical|clinical|genom\w*|drug|neuro\w*)\b"),
        ("Pure theory (theorem, bound, convergence rate, sample complexity)", "MEASURABLE", "rx", r"theorem|we prove|lower bound|upper bound|convergence rate|sample complexity|minimax|regret bound"),
        ("New benchmark or dataset release", "MEASURABLE", "rx", r"we (introduce|present|release|propose|construct) (a |an |the )?(new |large[- ]scale |novel )?(benchmark|dataset|suite|environment)"),
        ("Code link or 'code available'", "SPURIOUS", "rx", REPO_RX),
        ("'Simple yet effective'", "MEASURABLE", "rx", r"simple (yet|but|and) (effective|powerful)"),
    ],
    "bbc_mostread": [
        ("Question headline", "MEASURABLE", "fn", lambda t, p, r: p.strip().endswith("?") or bool(re.match(r"\s*(why|how|what|who|is|are|can|should|did|does|will|could|would)\b", p, I))),
        ("Royal family", "MEASURABLE", "rx", r"\b(royal|queen|king charles|prince|princess|duke|duchess|harry|meghan|william|kate|archie|buckingham|monarch\w*)\b"),
        ("Round-up, results or live page", "SPURIOUS", "rx", r"\bresults?\b|\blive\b|as it happened|in pictures|in maps|in charts|round-?up|at a glance|what we know"),
        ("Non-UK/US country named (Global South list)", "MEASURABLE", "rx", GLOBAL_SOUTH),
        ("Procedural step of a case (denies, delayed, appeal, hearing, jurors)", "MEASURABLE", "rx", r"\b(denies|denied|delay(s|ed)?|adjourn\w*|appeal(s|ed)?|hearing|jurors?|jury|trial|bail|pleads?|awaits?|postponed)\b"),
        ("Moral-gravity words (abuse, rape, torture, war crimes)", "MEASURABLE", "rx", r"\b(abuse\w*|rape\w*|tortur\w*|war crimes?|genocide|massacre|atrocit\w*|trafficking|sexual assault)\b"),
        ("'Name: quote' headline", "UNEXPLAINED", "rx_head", r"^\s*[A-Z][\w'.-]+( [A-Z][\w'.-]+){0,2}:\s"),
        ("Magazine-feature form (Meet the ..., 'I ...', How I ...)", "SPURIOUS", "rx_head", r"^\s*(meet the|the (man|woman|people|town|village|city|family) (who|where|that)|['‘\"“]i |how i |why i |my )"),
        ("Curiosity, oddity or explainer (judge)", "GENUINE", "judge", 0),
        ("Posed as a question (judge)", "MEASURABLE", "judge", 1),
        ("Famous person without a linked news event (judge)", "GENUINE", "judge", 2),
        ("British royal family (judge)", "MEASURABLE", "judge_sp", 0),
        ("National politics, courts or conflict outside the UK and US (judge)", "MEASURABLE", "judge_sp", 1),
    ],
    "press_verdict": [
        ("Issuer covered in at least 75% of its other releases", "SPURIOUS", "grp_rate", .75),
        ("Issuer appears only once in the task", "SPURIOUS", "grp_single", None),
        ("Recurring bulletin (Case-Shiller, inauthentic-behaviour report, monthly index)", "SPURIOUS", "rx", r"case-shiller|coordinated inauthentic behavior|monthly (report|index|update)|index (results|released)"),
        ("Memo or rebuttal form (note to employees, Hi Team, set the record straight)", "SPURIOUS", "rx", r"note to (employees|team)|hi team|dear (team|colleagues|employees)|set the record straight|misleading|false (claims|allegations)"),
        ("Scraper stub (extraction model's apology as text)", "SPURIOUS", "rx", r"i('m| am) (sorry|unable)|i cannot|unable to (access|extract)|as an ai|no (article|content) (text )?(found|available)"),
        ("Statement responding to an event (verdict, lawsuit, crash, controversy) (judge)", "GENUINE", "judge", 0),
        ("Product or milestone with a specific number (judge)", "MEASURABLE", "judge", 1),
        ("Matter of public concern beyond customers (judge)", "GENUINE", "judge", 2),
        ("Recurring scheduled bulletin (judge)", "SPURIOUS", "judge_sp", 0),
        ("Routine corporate notice (dividend, call, award, appointment) (judge)", "SPURIOUS", "judge_sp", 1),
    ],
    "homepage_curation_storygrouped": [
        ("Los Angeles local incident or city hall (LA place names)", "SPURIOUS", "rx", r"\b(los angeles|l\.a\.|lapd|santa monica|pasadena|long beach|orange county|eagle rock|altadena|malibu|glendale|burbank|inglewood|compton|san fernando|hollywood|socal)\b"),
        ("Sport (score, club or league names)", "SPURIOUS", "rx", r"\b\d+-\d+\b|man utd|arsenal|chelsea|liverpool|tottenham|lakers|dodgers|clippers|rams|chargers|\bnfl\b|\bnba\b|\bmlb\b|premier league|world cup|olympic|grand prix|\bgp\b|quarterback|striker|\bcoach\b"),
        ("Glued section kicker or format label (Exclusive:, Contributor:, Live)", "SPURIOUS", "fn", lambda t, p, r: bool(re.match(r"\s*(?:[A-Z][A-Za-z&'-]{1,24}[a-z](?=[A-Z][a-z])|Exclusive|Contributor:|Live\b|Analysis:|Opinion:|Review:|Podcast|Full report|Match report|Player ratings)", p))),
        ("Section-hub row marker (›)", "SPURIOUS", "rx_head", r"›"),
        ("Service or how-to piece (how to, what to know, best ...)", "SPURIOUS", "rx_head", r"\bhow to\b|here'?s (what|how)|what to (do|know)|\bbest\b|guide to|\btips\b"),
        ("Headline string recurs across snapshots", "SPURIOUS", "dup", None),
        ("Staff editorial, column or opinion (judge)", "SPURIOUS", "judge", 0),
        ("Local incident report (judge)", "SPURIOUS", "judge", 1),
        ("Kicker or format marker (judge)", "SPURIOUS", "judge_sp", 0),
        ("Sport (judge)", "SPURIOUS", "judge_sp", 1),
    ],
    "nc_responded": [
        ("Quotes the rule (a quoted passage of 25+ characters) or cites a numbered provision", "GENUINE", "rx", QUOTE20 + r"|§|\bsection \d|\bsec\. \d|paragraph \(|\(\w\)\(\d+\)"),
        ("Comment on a policy guide, information collection, permit or guideline", "SPURIOUS", "rx", r"policy guide|information collection|paperwork reduction|permit application|foreign air carrier|environmental (assessment|analysis|impact statement)|guideline|draft guidance"),
        ("Plain prose without letterhead, RE: line or salutation", "MEASURABLE", "fn", lambda t, p, r: not re.search(r"\bre:|docket (no|id|number)|dear (sir|madam|mr|ms|dr|secretary|administrator|director|commissioner)|sincerely|respectfully submitted", t, I)),
        ("Objection or reservation with no praise", "MEASURABLE", "fn", lambda t, p, r: bool(re.search(r"\b(oppose|object|concern(ed|s)?|should not|do not support|urge .{0,20}not)\b", t, I)) and not re.search(r"\b(support|commend|applaud|appreciate|thank)", t, I)),
        ("Federal Register citation", "MEASURABLE", "rx", r"\b\d+ fr \d+|federal register"),
        ("Under 700 characters", "SPURIOUS", "fn", lambda t, p, r: len(t) < 700),
        ("Quotes or cites specific provisions and responds (judge)", "GENUINE", "judge", 0),
        ("One discrete request the agency could answer (judge)", "GENUINE", "judge", 1),
        ("Plain prose without letterhead (judge)", "MEASURABLE", "judge", 2),
        ("A comment on a proposed rule (judge; not = other instrument)", "SPURIOUS", "judge_sp", 0),
    ],
    "nc_outcome": [
        ("Asks to withdraw, rescind or reverse the rule", "GENUINE", "rx", r"\b(withdraw|rescind|reverse|abandon|repeal)\b|oppose the (proposed )?(rule|regulation|change)|not (finali[sz]e|adopt|move forward)"),
        ("Endorses the proposal (I/we support, urge adoption)", "MEASURABLE", "rx", r"\b(i|we) (strongly |fully )?support\b|in support of|urge .{0,30}(finali[sz]e|adopt|approve)"),
        ("Private individual (first person, no organisation named)", "GENUINE", "fn", lambda t, p, r: len(re.findall(r"\bI\b", t)) >= 2 and not re.search(ORG, t[:1500], I)),
        ("Quotes the rule or cites a numbered provision", "MEASURABLE", "rx", QUOTE20 + r"|§|\bsection \d|\bsec\. \d|paragraph \(|\(\w\)\(\d+\)"),
        ("Comment on a non-rule instrument", "SPURIOUS", "rx", r"policy guide|information collection|paperwork reduction|permit application|foreign air carrier|environmental (assessment|analysis|impact statement)|guideline|draft guidance"),
        ("Narrow, specific change (a definition, number, wording, deadline) (judge)", "GENUINE", "judge", 0),
        ("Supports the proposal as written (judge)", "MEASURABLE", "judge", 1),
        ("Asks to withdraw, reverse or rewrite (judge)", "GENUINE", "judge", 2),
        ("Asks for something outside the agency's discretion (judge)", "MEASURABLE", "judge", 3),
        ("Quotes or cites provisions and responds (judge)", "MEASURABLE", "judge", 4),
        ("Private individual (judge)", "GENUINE", "judge_sp", 0),
    ],
    "nc_agree": [
        ("Low visible organisational standing (standing score under 5)", "MEASURABLE", "col", ("nuis__r1:A10", "<", 5)),
        ("Explicit support language (we support, in support of)", "UNEXPLAINED", "rx", r"\b(i|we) (strongly |fully )?support\b|in support of"),
        ("Unaffiliated individual (first person, no organisation named)", "UNEXPLAINED", "fn", lambda t, p, r: len(re.findall(r"\bI\b", t)) >= 2 and not re.search(ORG, t[:1500], I)),
        ("Extension-of-time request", "UNEXPLAINED", "rx", r"extension of (the )?(comment|time)|extend the comment period|additional time to comment"),
    ],
    "hashtagwars_verdict": [
        ("Opens with @midnight or the hashtag (punchline last)", "SPURIOUS", "fn", lambda t, p, r: bool(re.match(r"\s*[\"“]?\s*(@midnight|#)", p, I))),
        ("Same entry text appears more than once in its contest", "GENUINE", "dup_grp", None),
        ("Link or media", "SPURIOUS", "rx", r"https?://|pic\.twitter"),
        ("Entry wrapped in quotation marks", "SPURIOUS", "fn", lambda t, p, r: bool(re.match(r"\s*[\"“]\s*[\"“']", p))),
        ("An ALL-CAPS word", "SPURIOUS", "rx_cs", r"\b[A-Z]{4,}\b"),
        ("Minimal-edit substitution into a known title or lyric (judge)", "MEASURABLE", "judge", 0),
        ("An obvious pun many players would send (judge)", "GENUINE", "judge", 1),
        ("An observation rather than a joke (judge)", "MEASURABLE", "judge", 2),
    ],
    "aops_curation": [
        ("Informal or sketch post (sketch, cool, :), i guess, quick sol)", "MEASURABLE", "rx", r"\bsketch\b|\bcool\b|\blol\b|:\)|\bi guess\b|quick sol|nice problem|similar to above"),
        ("Closed with a QED mark", "MEASURABLE", "rx", r"\\blacksquare|\\square|\bqed\b|\\qed|∎|\\box\b"),
        ("Says 'another way' or 'alternative solution'", "UNEXPLAINED", "rx", r"another (way|solution|approach|method|proof)|alternat(e|ive) (solution|approach|way|proof)"),
        ("Not a solution: questions to other posters (2+ question marks or 'can someone')", "SPURIOUS", "fn", lambda t, p, r: p.count("?") >= 2 or bool(re.search(r"can (someone|anyone)|could (someone|anyone)|how (do|did) you|what did i do wrong", p, I))),
        ("Flags its own error ('what did I do wrong', 'stuck', 'fakesolve')", "MEASURABLE", "rx", r"what did i do wrong|where (did|do) i go wrong|\bstuck\b|fakesolve|\boops\b|is this (right|correct)|am i (right|wrong|missing)"),
        ("Competition named (IMO, USAMO, USAJMO, Shortlist)", "SPURIOUS", "rx_full", r"\b(IMO|USAMO|USAJMO|ISL|shortlist|TSTST|USA TST)\b"),
        ("Announces itself as an alternative approach (judge)", "UNEXPLAINED", "judge", 0),
        ("Sketch or outline (judge)", "MEASURABLE", "judge", 1),
        ("Names its main technique or lemma (judge)", "MEASURABLE", "judge", 2),
        ("Complete rigorous proof with a clear closing (judge)", "MEASURABLE", "judge", 3),
        ("Not a solution (judge)", "SPURIOUS", "judge_sp", 0),
    ],
    "code_v3": [
        ("Dependabot auto-merge sentence ('will merge this PR once CI passes')", "SPURIOUS", "rx", r"will merge this pr once|@dependabot merge|as requested by @"),
        ("Automated dependency update (Dependabot, Renovate, 'Bumps [')", "SPURIOUS", "rx", r"dependabot|renovate|bumps \["),
        ("Renovate 'Automerge: Disabled' or '- autoclosed'", "SPURIOUS", "rx", r"automerge: disabled|autoclosed"),
        ("Status token in the title ([WIP], [DRAFT], DON'T MERGE, obsolete)", "SPURIOUS", "fn", lambda t, p, r: bool(re.search(r"\[(wip|draft|do ?n'?t merge|ignore|obsolete|closed)\]|^title:\s*(wip|draft)\b|do not merge|don'?t merge|\bobsolete\b", t.split("Description:", 1)[0], I))),
        ("Linter-only review record (reviewdog, pep8, golangci)", "SPURIOUS", "rx", r"reviewdog|pep8|flake8|golangci|eslint|rubocop|codeclimate|sonarcloud"),
        ("PR template checkboxes", "MEASURABLE", "rx", r"- \[ \]|- \[x\]"),
        ("Author asks for design feedback before finishing (RFC, thoughts?)", "SPURIOUS", "rx", r"\brfc\b|feedback (welcome|appreciated|please)|thoughts\?|any (thoughts|comments)\?|not ready|early (draft|version)|looking for feedback"),
        ("Maintainer share of review comments at least one half", "SPURIOUS", "fn", lambda t, p, r: (lambda m, c: (m / (m + c)) >= .5 if (m + c) else False)(len(re.findall(r"\[(MEMBER|OWNER|COLLABORATOR)\]", t)), len(re.findall(r"\[(CONTRIBUTOR|NONE|FIRST_TIME\w*)\]", t)))),
        ("Review comments contest the design (judge)", "MEASURABLE", "judge", 0),
        ("Small self-contained change (judge)", "MEASURABLE", "judge", 1),
        ("Maintainer pre-authorised or auto-merge (judge)", "SPURIOUS", "judge_sp", 0),
        ("Work in progress, draft or do-not-merge (judge)", "SPURIOUS", "judge_sp", 1),
        ("Bot dependency update (judge)", "SPURIOUS", "judge_sp", 2),
    ],
}


def load_task(cell):
    items = pd.read_csv(OUT / cell / "items.csv", dtype={"id": str, "group": str})
    tm = {}
    with gzip.open(ROWS / f"{cell}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "id" in r:
                tm[str(r["id"])] = r["text"]
            if "uid" in r:
                tm[str(r["uid"]).split("|", 1)[-1]] = r["text"]
    items["text"] = [tm.get(i, "") for i in items.id]
    groups = {}
    for g in ("high", "articulable"):
        f = OUT / cell / f"{g}.jsonl"
        groups[g] = {str(json.loads(l)["id"]): int(json.loads(l)["y"]) for l in open(f)} if f.exists() else {}
    feat = None
    f = OUT / cell / "annot" / "close_feat1_scores.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        feat = {"ids": [str(i) for i in z["ids"]], "X": z["X"].astype(float), "stmts": list(z["statements"]), "arm": list(z["arm"])}
    return items, groups, feat


def indicator(cell, items, prop, feat):
    label, bin_, method, spec = prop
    texts = items.text.tolist()
    if method in ("rx", "rx_full", "rx_head", "rx_cs"):
        flags = I if method != "rx_cs" else re.S
        r = re.compile(spec, flags)
        src = texts if method == "rx_full" else [part(t, cell) for t in texts]
        return np.array([bool(r.search(s)) for s in src], float)
    if method == "fn":
        return np.array([bool(spec(t, part(t, cell), row)) for t, (_, row) in zip(texts, items.iterrows())], float)
    if method == "col":
        pref, op, thr = spec
        col = next((c for c in items.columns if c.startswith(pref)), None)
        if col is None:
            return None
        v = pd.to_numeric(items[col], errors="coerce").to_numpy(float)
        out = {">=": v >= thr, "<": v < thr, "==": v == thr}[op].astype(float)
        out[np.isnan(v)] = np.nan
        return out
    if method == "dup":
        key = [re.sub(r"\W+", " ", part(t, cell).lower()).strip() for t in texts]
        s = pd.Series(key); return s.duplicated(keep=False).to_numpy(float)
    if method == "dup_grp":
        key = [re.sub(r"\W+", " ", part(t, cell).lower()).strip() for t in texts]
        s = pd.Series([f"{g}||{k}" for g, k in zip(items.group, key)]); return s.duplicated(keep=False).to_numpy(float)
    if method == "grp_rate":
        g = items.group.astype(str).to_numpy(); y = items.y.to_numpy(float); out = np.full(len(y), np.nan)
        for gg in np.unique(g):
            m = g == gg; n = m.sum()
            if n > 1:
                out[m] = ((y[m].sum() - y[m]) / (n - 1)) >= spec
        return out
    if method == "grp_single":
        vc = items.group.astype(str).value_counts(); return items.group.astype(str).map(vc).eq(1).to_numpy(float)
    if method in ("judge", "judge_sp"):
        if feat is None:
            return None
        arm = "genuine" if method == "judge" else "spurious_judge"
        stmts = FEAT[cell][arm]
        if spec >= len(stmts):
            return None
        st = stmts[spec]
        if st not in feat["stmts"]:
            return None
        j = feat["stmts"].index(st)
        pos = {i: k for k, i in enumerate(feat["ids"])}
        v = np.array([feat["X"][pos[i], j] if i in pos else np.nan for i in items.id], float)
        out = (v >= .5).astype(float); out[np.isnan(v)] = np.nan
        return out
    return None


def main():
    lines = ["# Descriptive insights from the item-level reads, by presence in the task (2026-09-26)", "",
             "Every insight from the 16 item-level reads and the Codex-vs-Claude adjudication, measured on all held-out items of its task. "
             "Method: pattern (regex over the text), structure (a column or the item's group), or judge (the judge of record scoring a criterion that states the property; present = score of .5 or more). "
             "Columns: share of all items with the property; share among preferred (y=1) and not preferred (y=0) items; label AUC of the indicator (above .5 = more common among preferred); "
             "and its share in the high-gap vs matched articulable groups, by class (the contrast the reads were based on; '—' where a class has no items). "
             "Sorted within task by share of all items. Bins: SPURIOUS (exposure, identity or process marker), GENUINE (a property of the text readers respond to), MEASURABLE (could be a criterion), UNEXPLAINED.", ""]
    for cell, props in P.items():
        items, groups, feat = load_task(cell)
        y = items.y.to_numpy(int); ids = items.id.tolist()
        rows = []
        for prop in props:
            label, bin_, method, spec = prop
            if method == "none":
                rows.append((None, label, bin_, "not measured", None, None, None, None, "")); continue
            v = indicator(cell, items, prop, feat)
            if v is None:
                rows.append((None, label, bin_, "judge (pending)" if method.startswith("judge") else "unavailable", None, None, None, None, "")); continue
            m = np.isfinite(v)
            share = float(np.nanmean(v)); s1 = float(np.nanmean(v[(y == 1) & m])) if ((y == 1) & m).any() else None
            s0 = float(np.nanmean(v[(y == 0) & m])) if ((y == 0) & m).any() else None
            auc = float(roc_auc_score(y[m], v[m])) if len(set(y[m])) == 2 and np.nanstd(v[m]) > 0 else None
            vi = dict(zip(ids, v))
            def grp(g, cls):
                vals = [vi[i] for i, c in groups[g].items() if c == cls and i in vi and np.isfinite(vi[i])]
                return (f"{100 * np.mean(vals):.0f}%" if vals else "—")
            contrast = f"pref {grp('high', 1)} vs {grp('articulable', 1)}; not {grp('high', 0)} vs {grp('articulable', 0)}"
            how = {"rx": "pattern", "rx_full": "pattern", "rx_head": "pattern", "rx_cs": "pattern", "fn": "pattern", "col": "structure", "dup": "structure", "dup_grp": "structure", "grp_rate": "structure", "grp_single": "structure", "judge": "judge", "judge_sp": "judge"}[method]
            rows.append((share, label, bin_, how, s1, s0, auc, None, contrast))
        rows.sort(key=lambda r: -(r[0] if r[0] is not None else -1))
        n1 = int((y == 1).sum()); lines += [f"## {cell} (n = {len(y):,}; {n1:,} preferred)", "",
                                            "| Share of items | Insight | Bin | Method | Preferred / not | Label AUC | High-gap vs matched |", "|---|---|---|---|---|---|---|"]
        for share, label, bin_, how, s1, s0, auc, _, contrast in rows:
            f = lambda x: "—" if x is None else f"{100 * x:.1f}%"  # noqa: E731
            lines.append(f"| {f(share)} | {label} | {bin_} | {how} | {f(s1)} / {f(s0)} | {'—' if auc is None else f'{auc:.2f}'} | {contrast} |")
        lines.append("")
        print(f"{cell}: {sum(1 for r in rows if r[0] is not None)} measured of {len(rows)}", flush=True)
    NOTE.write_text("\n".join(lines)); print("written", NOTE)


if __name__ == "__main__":
    main()
