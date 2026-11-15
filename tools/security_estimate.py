#!/usr/bin/env python3
"""Security estimate for the PivotPIR encryption parameters (params.h).

Run with a SageMath Python that can import the lattice estimator
(https://github.com/malb/lattice-estimator). Point LATTICE_ESTIMATOR at its
checkout:
  LATTICE_ESTIMATOR=~/lattice-estimator sage -python tools/security_estimate.py

Parameters estimated: ring degree n = 2048, dense ternary secret, discrete
Gaussian noise with sigma = 2.55, and the composite modulus q = q1 * q2 (the
same primes arith::ntt_primes picks: the two largest primes below 2^30
congruent to 1 mod 2n). The server sees many samples under one secret (the
query vector and every key row), so the number of samples is unbounded. Full
lattice-estimator cost model; the reported level is the minimum over all
attacks it evaluates. The run takes several minutes.
"""
import os
import sys
sys.path.insert(0, os.path.expanduser(os.environ.get("LATTICE_ESTIMATOR", "~/lattice-estimator")))

from sympy import isprime


def ntt_primes(width, n, count):
    out = []
    p = (1 << width) - 1
    two_n = 2 * n
    p -= (p - 1) % two_n  # largest p <= 2^w - 1 with p % 2n == 1
    while len(out) < count:
        if isprime(p):
            out.append(p)
        p -= two_n
    return out


def main():
    import math
    from estimator import LWE, ND
    from sage.all import oo
    n, sigma, width = 2048, 2.55, 30
    q1, q2 = ntt_primes(width, n, 2)
    q = q1 * q2
    params = LWE.Parameters(n=n, q=q, Xs=ND.Uniform(-1, 1), Xe=ND.DiscreteGaussian(sigma), m=oo)
    print(f"n = {n}, dense ternary secret, sigma = {sigma}, "
          f"q = {q1} * {q2} = {q} ({q.bit_length()} bits)")
    res = LWE.estimate(params, deny_list=("arora-gb",))
    best = min(v["rop"] for v in res.values())
    print(f"min attack cost 2^{math.log2(best):.1f}")


if __name__ == "__main__":
    main()
