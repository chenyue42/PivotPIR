#!/usr/bin/env python3
"""Correctness / noise estimator for PivotPIR.

The final noise of the pipeline is a SUM of independent terms; this tool
builds that sum term by term (each term carries a label), so the report shows
exactly which operation contributes what, at which stage the budget is spent,
and what a parameter change would move. Formulas follow the paper's noise
analysis (per-operation rules and the end-to-end chains); conventions:

  * All variances are STATISTICAL variances (rms^2) so they compare directly to
    the benchmarks' printed rms values.
  * Fresh noise: var0 = sigma_std^2 (sigma_std = 2.55 committed).
  * Gadget site (ell, base B=2^logB, modulus 2^logq): one gadget product adds
      gadget term  n * ell * B^2/12 * var_key_rows
      drop term    delta^2/12 * ||msg||_2^2,  delta = 2^(logq - ell*logB) (>=1)
  * Measured budgets are floor(log2(Delta/2 / ||e||_inf)); we convert rms to an
    expected infinity norm over n coefficients, ||e||_inf ~ rms * sqrt(2 ln(2n)),
    to print comparable "budget bits".
  * Decryption failure (Gaussian tail + union bound over n coefficients):
      Pr[fail] <= 2n * exp(-(Delta'/2)^2 / (2 var_final)).

The PivotPack packing term is taken from a measurement (packing_halving's
budget at gamma = 2048), because halving with MHKS chains has no closed form
here; set pack_budget_bits to another measured value to change it.

Usage:
  noise_estimator.py                      # PivotPIR at the committed parameters
  noise_estimator.py --set M=8192 levels=6
  noise_estimator.py --sweep fold         # (ell,B) grid for the CMux gadget
  noise_estimator.py --sweep qship        # smallest shippable response modulus
  noise_estimator.py --errs FILE          # empirical: fit rms from measured errors
"""
import argparse
import math

LN = math.log
L2 = math.log2


# --------------------------------------------------------------------------
# Terms: the unit everything is built from.
# --------------------------------------------------------------------------
class Term:
    """One independent noise contribution: a label and a statistical variance."""

    def __init__(self, label, var):
        self.label, self.var = label, float(var)

    def scaled(self, factor2):
        return Term(self.label, self.var * factor2)


def total(terms):
    return sum(t.var for t in terms)


def rms_bits(terms):
    v = total(terms)
    return 0.5 * L2(v) if v > 0 else float("-inf")


def einf_bits(terms, n):
    """Expected log2 infinity norm over n coefficients (Gaussian max)."""
    return rms_bits(terms) + 0.5 * L2(2 * LN(2 * n))


def budget_bits(terms, n, log_gap):
    """log2( (Delta/2) / ||e||_inf ): the quantity the benches floor and print."""
    return log_gap - einf_bits(terms, n)


def log2_fail(terms, n, log_gap):
    """Union-bound Gaussian failure probability, log2."""
    v = total(terms)
    return L2(2 * n) - ((2.0 ** log_gap) ** 2 / (2 * v)) / LN(2)


# --------------------------------------------------------------------------
# Gadget sites and per-operation term builders (shared by both variants).
# --------------------------------------------------------------------------
class Site:
    """A gadget site: length ell, base 2^logB, at ciphertext modulus 2^logq.
    logB = 0 means exact decomposition (base from ceil(logq/ell), delta = 1)."""

    def __init__(self, name, ell, logB, logq):
        self.name, self.ell = name, ell
        self.logB = logB if logB > 0 else math.ceil(logq / ell)
        drop = logq - ell * self.logB
        self.delta = 2.0 ** drop if drop > 0 else 1.0

    def gadget(self, n, var_key, mult=1, tag=""):
        """mult independent gadget products against rows of noise var_key."""
        v = n * self.ell * (2.0 ** (2 * self.logB)) / 12.0 * var_key
        return Term(f"{self.name}{tag}/gadget x{mult}", mult * v)

    def dropterm(self, msg_sq, mult=1, tag=""):
        """Approximate-decomposition error times a message of squared L2 norm
        msg_sq. Zero for exact gadgets (delta = 1 contributes ~nothing)."""
        v = self.delta ** 2 / 12.0 * msg_sq
        return Term(f"{self.name}{tag}/drop x{mult}", mult * v)


def expansion_terms(P, site_ks, leaves_pow2):
    """Coefficient expansion of one packed ciphertext into 2^h leaves.

    The doubling expansion (c + Subs(c, alpha_r), x^{-2^r}(c - Subs(c, alpha_r)))
    adds one substitution per level per surviving path and DOUBLES the
    accumulated noise variance at each level (e' = e +- tau(e), independent-sum
    heuristic); the message doubles too and the client pre-divides by 2^h, so
    relative to the message the per-leaf noise is EXACTLY the per-level sum
        2^h * var0  +  sum_{r=0}^{h-1} 2^(h-1-r) * u_r * ks
    where ks is one substitution's noise (one gadget product + drop) and u_r is
    the substitution-chain length at level r (u_r = 1 with one key per level;
    under rotated key-switching the generator search minimizes node-weighted
    COMPUTE sum 2^r*u_r, which can place the longest chain at the root -- the
    heaviest noise weight -- so the chain schedule costs a few bits over the
    u_r = 1 floor). P["chains"] holds (u_0, ..., u_{h-1}); missing entries
    default to 1."""
    h = leaves_pow2
    n, var0, s2 = P["n"], P["var0"], P["s2"]
    chains = list(P.get("chains") or [])
    chains += [1] * (h - len(chains))
    amp = sum((2.0 ** (h - 1 - r)) * chains[r] for r in range(h))
    per_switch = [site_ks.gadget(n, var0), site_ks.dropterm(s2)]
    return [Term("expand/message-scaled fresh", (2.0 ** h) * var0)] + [
        t.scaled(amp) for t in per_switch
    ]


def conv_terms(P, site_conv, var_in_terms):
    """RLWE->RGSW conversion (one gadget product against RLev(-s)): the input
    rows' noise is secret-amplified by ||s||^2, plus the conversion gadget."""
    n, var0, s2 = P["n"], P["var0"], P["s2"]
    amplified = Term("conv/secret-amplified input", s2 * total(var_in_terms))
    return [amplified, site_conv.gadget(n, var0), site_conv.dropterm(P["s4"])]


def cmux_level_terms(P, site_fold, var_sel_rows, levels):
    """CMux fold: per level, one external product against a selector RGSW =
    two gadget products (rows noise var_sel_rows) + drop against (||s||^2+1);
    the input passes through with coefficient ||m2||=1 (bit selector)."""
    n, s2 = P["n"], P["s2"]
    return [site_fold.gadget(n, var_sel_rows, mult=2 * levels),
            site_fold.dropterm(s2 + 1, mult=levels)]


def modswitch(terms, log_from, log_to, s2, label="modswitch"):
    """Scale every accumulated term by (q'/q)^2 and add the rounding term
    (1+||s||^2)/12 (round both halves; ternary s)."""
    f2 = 2.0 ** (2 * (log_to - log_from))
    return [t.scaled(f2) for t in terms] + [Term(f"{label}/rounding", (1 + s2) / 12.0)]


# --------------------------------------------------------------------------
# Variant pipelines. Each returns (stages, log_gap_final): stages is an ordered
# list of (stage name, terms added so far, log2 gap at that point).
# --------------------------------------------------------------------------
def pipeline(P):
    """PivotPIR: LWE matvec at q -> PivotPack -> CMux fold -> ship."""
    n, logq, s2, var0 = P["n"], P["logq"], P["s2"], P["var0"]
    log_gap_q = logq - L2(P["p"]) - 1         # log2(Delta/2) at q
    stages = []
    # 1. first-dimension LWE matvec: b_j = <D_j, q>; noise <D_j, e>. Centered
    #    entries in [-p/2, p/2): E[D^2] = p^2/12 (uncentered [0, p): p^2/3).
    p2 = float(P["p"]) ** 2
    d2 = p2 / 12.0 if P.get("centered", True) else p2 / 3.0
    terms = [Term("matvec <D,e>", P["M"] * d2 * var0)]
    stages.append(("after matvec (LWE at q)", list(terms), log_gap_q))
    # 2. PivotPack: the measured packing budget, converted to a variance
    #    (budget = log_gap - einf, einf = rms + 0.5 log2(2 ln 2n)).
    pack_rms = log_gap_q - P["pack_budget_bits"] - 0.5 * L2(2 * LN(2 * n))
    terms += [Term("PivotPack (measured)", 2.0 ** (2 * pack_rms))]
    stages.append(("after packing", list(terms), log_gap_q))
    # 3. selector path (independent branch): expansion -> conversion -> fold rows.
    site_ks = Site("ks", P["ell_ks"], P["logB_ks"], logq)
    site_conv = Site("conv", P["ell_conv"], P["logB_conv"], logq)
    site_fold = Site("fold", P["ell_fold"], P["logB_fold"], logq)
    sel = expansion_terms(P, site_ks, P["h_sel"])
    rgsw = conv_terms(P, site_conv, sel)
    terms += cmux_level_terms(P, site_fold, total(rgsw), P["levels"])
    stages.append(("after CMux fold", list(terms), log_gap_q))
    # 4. ship: mod switch q -> q_ship.
    log_gap_ship = P["logqship"] - L2(P["p"]) - 1
    terms = modswitch(terms, logq, P["logqship"], s2, label="ship")
    stages.append((f"response at q_ship=2^{P['logqship']}", terms, log_gap_ship))
    return stages, (sel, rgsw)


# --------------------------------------------------------------------------
# Committed operating points.
# --------------------------------------------------------------------------
COMMON = dict(n=2048, sigma_std=2.55)

PIVOTPIR = dict(  # src/includes/params.h + the bench shape (M = 16384, 1 GiB)
    COMMON, logq=60, p=4096, logqship=22, s2=1365.0, s4=3.0 * 1365,
    centered=True,                       # center_plaintext: entries in [-p/2, p/2)
    pack_budget_bits=6.9, gamma=2048,    # PivotPack {5,1647}, ell=1, B=2^29, halving (measured)
    ell_ks=3, logB_ks=14,                # expansion key
    ell_conv=2, logB_conv=19,            # conversion key K_conv (approximate)
    ell_fold=6, logB_fold=4,             # CMux fold (approximate)
    M=16384, levels=5, h_sel=6,
    chains=(32, 16, 8, 4, 2, 1),         # one generator 1 + n/2^(h-1): u_r from the root
)


def prep(P):
    P = dict(P)
    P["var0"] = P["sigma_std"] ** 2
    return P


# --------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------
def report(name, stages, P):
    n = P["n"]
    print(f"=== {name} ===")
    for sname, terms, log_gap in stages:
        b = budget_bits(terms, n, log_gap)
        print(f"-- {sname}:  rms 2^{rms_bits(terms):.1f}   "
              f"gap 2^{log_gap:.0f}   budget {b:.1f} bits")
        for t in sorted(terms, key=lambda t: -t.var):
            share = t.var / total(terms)
            if share < 0.005:
                continue
            print(f"     {t.label:42s} rms 2^{0.5 * L2(t.var):5.1f}  ({share:4.0%})")
    _, terms, log_gap = stages[-1]
    print(f"   log2 Pr[decryption fails] <= {log2_fail(terms, n, log_gap):.0f}\n")


def sweep_fold(P):
    """(ell, B) grid for the CMux gadget under the selector-leaf constraint."""
    P = prep(P)
    print("CMux gadget sweep (final-budget bits at q_ship | leaf slots = levels*ell)")
    print("  ell\\logB " + "".join(f"{b:>8d}" for b in range(2, 9)))
    for ell in range(4, 13):
        row = [f"  {ell:3d}     "]
        for logB in range(2, 9):
            stages, _ = pipeline(dict(P, ell_fold=ell, logB_fold=logB))
            _, terms, log_gap = stages[-1]
            b = budget_bits(terms, P["n"], log_gap)
            mark = "*" if P["levels"] * ell <= 2 ** P["h_sel"] else " "
            row.append(f"{b:7.1f}{mark}")
        print("".join(row))
    print(f"  (* = {P['levels']} fold levels fit the {2 ** P['h_sel']}-leaf selector tree;"
          f" the committed point is {P['ell_fold']}/{P['logB_fold']}.)")


def sweep_qship(P):
    P = prep(P)
    print("q_ship sweep: width | budget bits (floor-printed) | log2 Pr[fail]")
    for w in range(17, 25):
        stages, _ = pipeline(dict(P, logqship=w))
        _, terms, log_gap = stages[-1]
        b = budget_bits(terms, P["n"], log_gap)
        f = log2_fail(terms, P["n"], log_gap)
        ok = "OK  " if f <= -40 else "FAIL"
        print(f"  {w:2d} bits |  {b:5.1f} ({max(0, math.floor(b))}) | {f:8.0f}  {ok}")


def empirical(path, p, logq):
    errs = [int(x) for x in open(path).read().split()]
    q = 2.0 ** logq
    gap = q / p / 2.0
    rms = math.sqrt(sum(e * e for e in errs) / len(errs))
    mx = max(abs(e) for e in errs)
    print(f"n={len(errs)}  rms=2^{L2(rms):.2f}  max=2^{L2(mx):.2f}  "
          f"budget={L2(gap / mx):.2f} bits (gap 2^{L2(gap):.1f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=["fold", "qship"], default=None)
    ap.add_argument("--errs", type=str, default=None)
    ap.add_argument("--set", nargs="*", default=[],
                    help="override params, e.g. --set M=8192 levels=6")
    a = ap.parse_args()

    P = dict(PIVOTPIR)
    for kv in a.set:
        k, v = kv.split("=")
        P[k] = type(P.get(k, 0.0))(float(v))
    if a.errs:
        empirical(a.errs, P["p"], P["logq"])
        return
    if a.sweep == "fold":
        sweep_fold(P)
        return
    if a.sweep == "qship":
        sweep_qship(P)
        return
    P = prep(P)
    stages, _ = pipeline(P)
    report("PivotPIR", stages, P)


if __name__ == "__main__":
    main()
