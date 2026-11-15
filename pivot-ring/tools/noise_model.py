#!/usr/bin/env python3
"""Noise model of Pivot-Ring: the response noise variance as a sum of terms.

  noise_model.py                       the parameters of src/ring_params.h at 1 and 8 GiB
  noise_model.py --search              parameter sets that keep the failure rate below the target

The terms follow the pipeline (variances per coefficient, at q; s is the secret):

  key switch   g = n ell B^2/12 var0 + delta^2/12 ||s||^2          delta = 2^(dropped bits)
  leaf         var_leaf = 2^h var0 + (4^h - 1)/3 g                 one generator, h levels
  first dim    M n p^2/12 var_leaf                                 M columns, centered entries
  selector     var_sel = ||s||^2 var_leaf + conversion gadget + delta^2/12 ||s^2||^2
  fold         per level: n ell B^2/12 (var_sel + var_leaf) + delta^2/12 (||s||^2 + 1)
  response     scale by (q_res/q)^2, add (1 + ||s||^2)/12

The failure bound is the Gaussian tail with a union bound over the n coefficients. ring_bench
prints the measured rms and the same bound.
"""
import argparse
import math
from itertools import product

N, LOGQ, SIGMA, LOGP, QRES = 2048, 59.99976, 2.55, 12, 4169729
S2 = 2 * N / 3            # ||s||^2 of a dense ternary secret
S4 = 2 * S2 * S2          # ||s^2||^2


def gadget(ell, logb, var_key):
    return N * ell * 4.0 ** logb / 12 * var_key


def drop(ell, logb, msg_sq):
    d = 60 - ell * logb
    return 4.0 ** d / 12 * msg_sq if d > 0 else 0.0


def shape(target_polys, capacity, fold_ell):
    """RingShape::plan of src/ring_shape.h."""
    levels = 0
    while levels * fold_ell < capacity:
        first = (capacity - levels * fold_ell) & ~15
        if first == 0:
            break
        if (first << levels) >= target_polys:
            rest = -(-target_polys // first)
            return first, rest, (rest - 1).bit_length() if rest > 1 else 0
        levels += 1
    return None


def model(first_dim, levels, h, ks, conv, fold):
    var0 = SIGMA ** 2
    g = gadget(*ks, var0) + drop(*ks, S2)
    var_leaf = 2.0 ** h * var0 + (4.0 ** h - 1) / 3 * g
    first = first_dim * N * 4.0 ** LOGP / 12 * var_leaf
    var_sel = S2 * var_leaf + gadget(*conv, var0) + drop(*conv, S4)
    fold_var = levels * (gadget(*fold, var_sel + var_leaf) + drop(*fold, S2 + 1))
    scale = (QRES / 2.0 ** LOGQ) ** 2
    terms = {"first dimension": first * scale, "fold": fold_var * scale, "rounding": (1 + S2) / 12}
    var = sum(terms.values())
    gap = QRES / 2.0 / 2 ** LOGP
    budget = math.log2(gap) - 0.5 * math.log2(var) - 0.5 * math.log2(2 * math.log(2 * N))
    log2_fail = math.log2(2 * N) - gap * gap / (2 * var) / math.log(2)
    return budget, log2_fail, terms


def polys_for(gib):
    return math.ceil(gib * 2 ** 30 / (N * LOGP / 8))


def report(h, roots, ks, conv, fold):
    capacity = roots << h
    print(f"tree height {h}, {roots} roots ({capacity} leaves); expansion key {ks}, conversion {conv}, fold {fold}")
    print(f"  upload {(roots + ks[0] + conv[0]) * N * 60 / 8 / 1024:.0f} KB")
    for gib in (1, 8):
        first, rest, levels = shape(polys_for(gib), capacity, fold[0])
        budget, fail, terms = model(first, levels, h, ks, conv, fold)
        total = sum(terms.values())
        share = ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in terms.items())
        print(f"  {gib} GiB: first dimension {first}, {rest} rows, {levels} fold levels | "
              f"budget {budget:.2f} bits, failure 2^{fail:.0f} | {share}")


def search(target):
    """For every tree shape and digit count, the bases with the lowest failure rate. The sets that
    meet the target are listed by upload and then by fold work, which is the number of rows at
    8 GiB times the fold digits."""
    found = []
    for h, roots in ((7, 2), (7, 4), (8, 1), (8, 2), (9, 1)):
        capacity = roots << h
        for lk, lc, lf in product(range(4, 9), (2, 3), range(2, 7)):
            shapes = [shape(polys_for(gib), capacity, lf) for gib in (1, 8)]
            if None in shapes:
                continue
            bases = product(range(6, 60 // lk + 1), range(10, 60 // lc + 1), range(4, 60 // lf + 1))
            fail, bk, bc, bf = min(
                (max(model(first, levels, h, (lk, bk), (lc, bc), (lf, bf))[1] for first, _, levels in shapes),
                 bk, bc, bf) for bk, bc, bf in bases)
            if fail <= target:
                upload = (roots + lk + lc) * N * 60 / 8 / 1024
                found.append((upload, shapes[1][1] * lf, h, roots, (lk, bk), (lc, bc), (lf, bf), fail))
    found.sort()
    print(f"sets with failure below 2^{target:.0f} at 1 and 8 GiB: the four with the least fold work per upload")
    shown = {}
    for upload, work, h, roots, ks, conv, fold, fail in found:
        shown[upload] = shown.get(upload, 0) + 1
        if shown[upload] > 4 or len(shown) > 6:
            continue
        print(f"  upload {upload:4.0f} KB | fold work {work:6d} | height {h}, {roots} roots | "
              f"expansion key {ks} conversion {conv} fold {fold} | failure 2^{fail:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--target", type=float, default=-50, help="log2 of the failure rate for --search")
    ap.add_argument("--set", nargs=8, type=int, metavar="N",
                    help="height roots ks_ell ks_logB conv_ell conv_logB fold_ell fold_logB")
    a = ap.parse_args()
    if a.search:
        search(a.target)
    else:
        v = a.set or [8, 2, 6, 9, 2, 21, 3, 8]
        report(v[0], v[1], (v[2], v[3]), (v[4], v[5]), (v[6], v[7]))
