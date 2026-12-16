#!/usr/bin/env python3
"""Assemble the summary page: page_data.json + template.html -> tacit_loss_generated_text.html (formulas to MathML through pandoc).
   python3 summary_page/build_data.py && python3 summary_page/build_page.py"""
import json, re, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "page_data.json")); tpl = open(HERE / "template.html").read()
MINUS = "−"


def s2(v, d=2):
    return ("+" if v > 0 else MINUS if v < 0 else "") + f"{abs(v):.{d}f}"


def pc(v):
    return f"{round(100 * v)}%"


def pf(p):
    if p < 1e-4:
        e = int(f"{p:e}".split("e")[1]); m = p / 10 ** e
        return f"{m:.0f} × 10<sup>{MINUS}{abs(e)}</sup>"
    return (f"{p:.4f}" if p < .01 else f"{p:.3f}" if p < .1 else f"{p:.2f}").lstrip("0")


ps, ls, ms, t35, H = D["pair_stats"], D["level_stats"], D["modes"]["stats"], D["t35_stats"], D["human"]
real = {r["group"]: r for r in D["realised"]}; sl = {r["group"]: r for r in D["slopes"]}
osft = next(o for o in D["modes"]["open"] if o["name"] == "OLMo 3 7B Instruct: SFT")
gens = [p["pre"] for p in D["pairs"]] + [p["post"] for p in D["pairs"]] + [c["chat"] for c in D["modes"]["closed"]]
assert all(g < 0 for g in gens)
V = dict(
    n_gen=len(gens), t35_neg=t35["negative"], t35_n=t35["n"], t35_sig=t35["significant"], t35_mean=s2(t35["mean"]), ex_neg=t35["excess_negative"], ex_sig=t35["excess_significant"],
    pairs_lower=ps["lower"], pairs_n=ps["n"], pairs_p=pf(ps["p"]), cells_lower=ps["cells_lower"], cells=ps["cells"], pre_mean=s2(ps["pre"]), post_mean=s2(ps["post"]),
    bin_small=s2(ps["bins"][0]["diff"]), bin_large=s2(ps["bins"][2]["diff"]), bin0=s2(ps["bins"][0]["diff"]), bin1=s2(ps["bins"][1]["diff"]), bin2=s2(ps["bins"][2]["diff"]),
    real_pre=pc(real["Pretrained, document prompt"]["share"]), real_post=pc(real["Post-trained, document prompt"]["share"]),
    rho_pre=s2(ps["rho_pre"]), p_pre="&lt; .0001" if ps["p_pre"] < 1e-4 else "= " + pf(ps["p_pre"]), rho_post=s2(ps["rho_post"]), p_post=pf(ps["p_post"]), rho_diff=s2(ps["rho_diff"]), p_diff=pf(ps["p_diff"]),
    tulu8=D["tulu"]["lower8"], tulu8d=s2(D["tulu"]["d8"]), tulu70=D["tulu"]["lower70"], tulu70d=s2(D["tulu"]["d70"]), rl0_lower=D["rl0"]["lower"], rl0_n=D["rl0"]["n"], rl0_p=pf(D["rl0"]["p"]),
    lt_pre=s2(ls["pre"]["t"]), lt_post=s2(ls["post"]["t"]), lt_closed=s2(ls["closed"]["t"]), lt_higher=ls["post_higher_tacit"], la_pre=s2(ls["pre"]["a"]), la_post=s2(ls["post"]["a"]), la_closed=s2(ls["closed"]["a"]),
    open_smaller=ms["open_smaller"], open_n=ms["open_n"], open_mean=s2(ms["open_mean"]), open_p=pf(ms["open_p"]), fs_below=ms["fs_below_pre"], fs_below_n=ms["fs_below_n"],
    closed_larger=ms["closed_larger"], closed_n=ms["closed_n"], closed_mean=s2(ms["closed_mean"]), closed_p=pf(ms["closed_p"]),
    h1=pc(H["set1"]["share"]), h1_k=H["set1"]["dense"], h1_n=H["set1"]["dense"] + H["set1"]["articulated"], h1_ci=f'{pc(H["set1"]["lo"])} to {pc(H["set1"]["hi"])}',
    h2=pc(H["set2"]["closed"]), h2_n=H["set2"]["n"], h2_ci=f'{pc(H["set2"]["closed_lo"])} to {pc(H["set2"]["closed_hi"])}', h3=pc(H["set2"]["agree"]), h3_ci=f'{pc(H["set2"]["agree_lo"])} to {pc(H["set2"]["agree_hi"])}',
    sl_pre=f'{sl["Pretrained, document prompt"]["v"]:.2f}', sl_post=f'{sl["Post-trained, document prompt"]["v"]:.2f}', olmo_sft_doc=s2(osft["doc"]), olmo_sft_chat=s2(osft["chat"]), b_human=f'{D["b_human"]:.2f}')
# one formula per line, so that each fits a narrow card
M = dict(
    scores=[r"a(x)=\Phi^{-1}\!\left(\hat F^{H}_{A}\big(A(x)\big)\right)", r"z_d(x)=\Phi^{-1}\!\left(\hat F^{H}_{D}\big(D(x)\big)\right)"],
    tau=[r"b=\frac{\operatorname{Cov}_{H}(a,\,z_d)}{\operatorname{Var}_{H}(a)}", r"\tau(x)=\frac{z_d(x)-b\,a(x)-\mu_r}{\sigma_r}"],
    pick=[r"x^{\star}_{g,p}=\arg\max_{x\in C_{g,p}}A(x)", r"\Delta\tau_{g,p}=\tau\big(x^{\star}_{g,p}\big)-\frac{1}{|C_{g,p}|}\sum_{x\in C_{g,p}}\tau(x)"],
    real=[r"\Delta a_{g,p}=a\big(x^{\star}_{g,p}\big)-\frac{1}{|C_{g,p}|}\sum_{x\in C_{g,p}}a(x)", r"R_g=\frac{\mathbb{E}\big[z_d(x^{\star})-\bar z_d\big]}{b\;\mathbb{E}[\Delta a]}=1+\frac{\sigma_r\,\mathbb{E}[\Delta\tau]}{b\;\mathbb{E}[\Delta a]}"],
    level=[r"\bar a_g=\frac{1}{|X_g|}\sum_{x\in X_g}a(x)", r"\bar\tau_g=\frac{1}{|X_g|}\sum_{x\in X_g}\tau(x)"],
    slope=[r"\beta_g=\frac{1}{|P|}\sum_{p\in P}\frac{\operatorname{Cov}_{C_{g,p}}(a,\,z_d)}{\operatorname{Var}_{C_{g,p}}(a)}"])


def mathml(lines):
    out = []
    for tex in lines:
        r = subprocess.run(["pandoc", "-f", "markdown", "-t", "html", "--mathml"], input=f"$${tex}$$", capture_output=True, text=True, check=True).stdout.strip()
        out.append('<div class="eq">' + re.sub(r"^<p>|</p>$", "", r) + "</div>")
    return "".join(out)


html = tpl.replace("__DATA__", json.dumps(D, separators=(",", ":"), ensure_ascii=False))
html = re.sub(r"\[\[m:(\w+)\]\]", lambda m: mathml(M[m.group(1)]), html)
html = re.sub(r"\[\[v:(\w+)\]\]", lambda m: str(V[m.group(1)]), html)
left = re.findall(r"\[\[[mv]:[^\]]+\]\]", html)
assert not left, left[:5]
out = HERE / "tacit_loss_generated_text.html"
open(out, "w").write(html)
print("written", out, len(html), "bytes")
print({k: V[k] for k in ("n_gen", "pairs_p", "real_pre", "real_post", "p_pre", "p_post", "open_p", "closed_p", "rl0_p", "h1_n", "olmo_sft_doc", "olmo_sft_chat")})
