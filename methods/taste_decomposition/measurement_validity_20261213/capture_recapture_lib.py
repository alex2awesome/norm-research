#!/usr/bin/env python3
"""Species-richness / coverage estimators for the capture-recapture sensitivity of the
Paper 3 missing-value bound.  Pure functions, CPU only, no I/O.

Two data types per mining round:
  abundance  : n_i = number of proposals that fall in concept i   (N = sum n_i draws)
  incidence  : y_i = number of occasions (proposers, or families) that name concept i
               (T occasions, U = sum y_i incidences)

Notation: f_k = #concepts with n_i = k ; Q_k = #concepts with y_i = k ; S = #concepts seen.

Every estimator returns a dict with
  f0        estimated number of unseen concepts (None for pure coverage estimators)
  mu        the quantity that enters the paper's bound G*mu/(1-mu):
              coverage estimators -> estimated missing MASS (probability the next proposal
                                     names an unseen concept)
              richness estimators -> estimated unseen SHARE OF CONCEPTS f0/(S+f0)
                                     (so mu/(1-mu) = f0/S: unseen concepts valued at the
                                     mean value per SEEN CONCEPT instead of per unit mass)
  kind      "mass" or "count"
References: Good 1953; Chao 1984, 1987; Chao & Lee 1992; Chao, Ma & Yang 1993 (ACE);
Lee & Chao 1994 (ICE / M_h sample coverage); Burnham & Overton 1978 (jackknife);
Chao & Jost 2012 (coverage); Chapman 1951 (two-occasion).
"""
from __future__ import annotations

import math
from collections import Counter

Z = 1.959963984540054
RARE = 10  # ACE / ICE cut-off (standard)


def freq(counts):
    c = Counter(int(x) for x in counts if x > 0)
    return c


def odds(mu):
    if mu is None or (isinstance(mu, float) and math.isnan(mu)):
        return None
    if mu >= 1.0:
        return float("inf")
    return mu / (1.0 - mu)


def _count_out(S, f0, **extra):
    if f0 is None:
        return dict(f0=None, mu=None, kind="count", **extra)
    f0 = max(0.0, float(f0))
    return dict(f0=f0, mu=f0 / (S + f0) if S + f0 > 0 else float("nan"), kind="count", **extra)


# ------------------------------------------------------------------ abundance
def good_turing(counts):
    f = freq(counts); N = sum(counts)
    f1, f2 = f.get(1, 0), f.get(2, 0)
    mu = f1 / N
    se = math.sqrt(f1 + 2 * f2) / N          # the paper's standard error (app:whisker-backtest)
    return dict(f0=None, mu=mu, kind="mass", se=se,
                ci=[max(0.0, mu - Z * se), min(1.0, mu + Z * se)])


def chao_jost_coverage(counts):
    """Chao & Jost 2012 eq. 4a: C = 1 - f1/N * [(N-1) f1 / ((N-1) f1 + 2 f2)]."""
    f = freq(counts); N = sum(counts)
    f1, f2 = f.get(1, 0), f.get(2, 0)
    if f1 == 0:
        mu = 0.0
    elif f2 > 0:
        mu = (f1 / N) * ((N - 1) * f1 / ((N - 1) * f1 + 2 * f2))
    else:
        mu = (f1 / N) * ((N - 1) * (f1 - 1) / ((N - 1) * (f1 - 1) + 2)) if f1 > 1 else 0.0
    return dict(f0=None, mu=mu, kind="mass")


def _lognormal_ci(S, f0, var):
    if f0 is None or f0 <= 0 or var is None or var <= 0:
        return None
    C = math.exp(Z * math.sqrt(math.log(1.0 + var / f0 ** 2)))
    return [f0 / C, f0 * C]


def chao1(counts):
    """Chao 1984 lower bound, with the (N-1)/N factor; f2 = 0 -> bias-corrected form."""
    f = freq(counts); N = sum(counts); S = len([c for c in counts if c > 0])
    f1, f2 = f.get(1, 0), f.get(2, 0)
    k = (N - 1) / N
    if f2 > 0:
        f0 = k * f1 ** 2 / (2 * f2)
        r = f1 / f2
        var = f2 * (k * r ** 2 / 2 + k ** 2 * r ** 3 + k ** 2 * r ** 4 / 4)
    else:
        f0 = k * f1 * (f1 - 1) / 2
        var = (k * f1 * (f1 - 1) / 2 + k ** 2 * f1 * (2 * f1 - 1) ** 2 / 4
               - k ** 2 * f1 ** 4 / (4 * (S + f0))) if f1 > 0 else 0.0
    f0_bc = k * f1 * (f1 - 1) / (2 * (f2 + 1))
    out = _count_out(S, f0, f0_bias_corrected=f0_bc)
    ci = _lognormal_ci(S, f0, var)
    out["f0_ci"] = ci
    out["mu_ci"] = [c / (S + c) for c in ci] if ci else None
    return out


def chao_lee(counts, rare=RARE):
    """Chao & Lee 1992 sample-coverage estimators on the rare group (n_i <= rare).
    Returns three richness estimates:
       homog : S_abun + S_rare/C                      (equal catchability, their N1)
       ace   : + f1/C * gamma^2                       (ACE = their N2 on the rare group)
       cl3   : + f1/C * gamma_tilde^2                 (their N3, bias-corrected CV; = ACE-1)
    gamma = estimated coefficient of variation of the concepts' catchabilities."""
    counts = [c for c in counts if c > 0]
    S = len(counts)
    rare_c = [c for c in counts if c <= rare]
    S_rare, S_abun = len(rare_c), S - len(rare_c)
    N_rare = sum(rare_c)
    f = freq(rare_c); f1 = f.get(1, 0)
    if N_rare == 0 or f1 == N_rare:           # coverage zero: not identified
        na = dict(f0=None, mu=None, kind="count", cv=None, coverage=0.0 if N_rare else None)
        return dict(homog=na, ace=dict(na), cl3=dict(na))
    C = 1.0 - f1 / N_rare
    ssum = sum(k * (k - 1) * v for k, v in f.items())
    g2 = max((S_rare / C) * ssum / (N_rare * (N_rare - 1)) - 1.0, 0.0)
    g2t = max(g2 * (1.0 + N_rare * (1.0 - C) * ssum / (N_rare * (N_rare - C))), 0.0)
    base = S_abun + S_rare / C
    res = {}
    for name, gg in (("homog", 0.0), ("ace", g2), ("cl3", g2t)):
        Sh = base + (f1 / C) * gg
        res[name] = _count_out(S, Sh - S, cv=math.sqrt(gg), coverage=C)
    return res


# ------------------------------------------------------------------ incidence
def incidence_turing(ys, T):
    q = freq(ys); U = sum(ys)
    Q1, Q2 = q.get(1, 0), q.get(2, 0)
    mu_simple = Q1 / U
    if Q1 == 0:
        mu = 0.0
    elif Q2 > 0:
        mu = (Q1 / U) * ((T - 1) * Q1 / ((T - 1) * Q1 + 2 * Q2))
    else:
        mu = (Q1 / U) * ((T - 1) * (Q1 - 1) / ((T - 1) * (Q1 - 1) + 2)) if Q1 > 1 else 0.0
    return dict(f0=None, mu=mu, kind="mass", mu_simple_Q1_over_U=mu_simple)


def chao2(ys, T):
    q = freq(ys); S = len([y for y in ys if y > 0])
    Q1, Q2 = q.get(1, 0), q.get(2, 0)
    k = (T - 1) / T
    if Q2 > 0:
        f0 = k * Q1 ** 2 / (2 * Q2)
        r = Q1 / Q2
        var = Q2 * (k * r ** 2 / 2 + k ** 2 * r ** 3 + k ** 2 * r ** 4 / 4)
    else:
        f0 = k * Q1 * (Q1 - 1) / 2
        var = (k * Q1 * (Q1 - 1) / 2 + k ** 2 * Q1 * (2 * Q1 - 1) ** 2 / 4
               - k ** 2 * Q1 ** 4 / (4 * (S + f0))) if Q1 > 0 else 0.0
    out = _count_out(S, f0, f0_bias_corrected=k * Q1 * (Q1 - 1) / (2 * (Q2 + 1)))
    ci = _lognormal_ci(S, f0, var)
    out["f0_ci"] = ci
    out["mu_ci"] = [c / (S + c) for c in ci] if ci else None
    return out


def jackknife1(ys, T):
    q = freq(ys); S = len([y for y in ys if y > 0])
    Q1 = q.get(1, 0)
    f0 = Q1 * (T - 1) / T
    # Burnham & Overton variance of the first-order jackknife
    var = None
    if T > 1:
        # var = (T-1)/T * sum_j (Q1_j - Q1/T)^2 needs per-occasion uniques; supplied by caller
        pass
    return _count_out(S, f0)


def jackknife2(ys, T):
    q = freq(ys); S = len([y for y in ys if y > 0])
    Q1, Q2 = q.get(1, 0), q.get(2, 0)
    if T < 3:
        return dict(f0=None, mu=None, kind="count")
    f0 = Q1 * (2 * T - 3) / T - Q2 * (T - 2) ** 2 / (T * (T - 1))
    return _count_out(S, f0)


def ice(ys, T, rare=RARE):
    """Lee & Chao 1994 sample-coverage estimator for model M_h (= ICE with every concept
    infrequent when T <= 10).  cv = estimated CV of catchability across concepts."""
    ys = [y for y in ys if y > 0]
    S = len(ys)
    infr = [y for y in ys if y <= rare]
    S_infr, S_freq = len(infr), S - len(infr)
    U = sum(infr)
    q = freq(infr); Q1 = q.get(1, 0)
    if U == 0 or Q1 == U or T < 2:
        return dict(f0=None, mu=None, kind="count", cv=None, coverage=0.0 if U else None)
    C = 1.0 - Q1 / U
    ssum = sum(k * (k - 1) * v for k, v in q.items())
    g2 = max((S_infr / C) * (T / (T - 1)) * ssum / (U ** 2) - 1.0, 0.0)
    Sh = S_freq + S_infr / C + (Q1 / C) * g2
    return _count_out(S, Sh - S, cv=math.sqrt(g2), coverage=C)


def chapman(n1, n2, m):
    """Two-occasion Lincoln-Petersen, Chapman's bias-corrected form."""
    Nh = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / ((m + 1) ** 2 * (m + 2))
    S = n1 + n2 - m
    out = _count_out(S, Nh - S, N_hat=Nh, se=math.sqrt(max(var, 0.0)))
    return out


def wilson(k, n):
    if n == 0:
        return None
    p = k / n
    d = 1 + Z ** 2 / n
    c = p + Z ** 2 / (2 * n)
    h = Z * math.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2))
    return [max(0.0, (c - h) / d), min(1.0, (c + h) / d)]
