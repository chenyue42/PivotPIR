#!/usr/bin/env python3
"""
Expansion generator finder: given (tree height, num_gens), find the generators
whose chains realize every expansion level with the fewest key switches. The
expansion tests (expand_g_sweep) take their generator sets from this script.

Background. The server realizes each expansion-level automorphism as a CHAIN of
single-step key-switches over a few base generators. The forward moves x -> x*g
(mod 2N) from 1 reach exactly the subgroup <gens> of (Z/2N)*, so an index is
reachable iff it lies in <gens>, and its shortest chain length is the BFS distance from 1.

Relaxation. Level r does not need one exact index. Any index congruent to (N>>r)+1
modulo 2N/2^r acts identically on the coefficients that survive to level r (those
divisible by 2^r), so the level accepts a whole COSET of 2^r indices. The runtime
(mhks_relaxed_targets) uses the shortest-word member of that coset, so this finder
scores each level the same way: u_r = shortest chain to ANY coset member, and a
level is covered iff some member is reachable. Relaxation shrinks the chains and
enlarges the candidate pool -- many more units now cover every level.

The objective is tot_rot = sum_r u_r * 2^r (level r runs on 2^r nodes). With one
generator the optimum is 1 + N/2^(h-1), which the code uses (bvks::expansion_generator).

Usage:
  python3 tools/mhks_gens.py                     # tree_height from params.h, one generator
  python3 tools/mhks_gens.py --num_gens 3
  python3 tools/mhks_gens.py --height 9 --num_gens 2
"""
import argparse, os, re, sys
from collections import deque

CONFIG = os.path.join(os.path.dirname(__file__), "..", "src", "includes",
                      "params.h")


def targets_for(n, levels):
    """Canonical expansion-level exponents tau_{(N>>r)+1}, r=0..levels-1 (the coset
    representatives, used for display)."""
    return [(n >> r) + 1 for r in range(levels)]


def cosets_for(n, levels):
    """Relaxed admissible index set per level. Level r accepts any index congruent to
    (N>>r)+1 modulo 2N/2^r. Returns one list of admissible indices per level; the
    shortest reachable member sets that level's chain length."""
    two_n = 2 * n
    out = []
    for r in range(levels):
        eta = (n >> r) + 1
        step = two_n >> r          # 2N/2^r; the admissible coset step
        out.append(list(range(eta, two_n, step)))
    return out


def bfs_dist(gens, two_n):
    """Shortest forward-move (x->x*g mod 2N) chain length from 1 to every reachable
    residue (the subgroup <gens>)."""
    dist = {1: 0}
    dq = deque([1])
    while dq:
        x = dq.popleft()
        dx = dist[x]
        for g in gens:
            y = (x * g) % two_n
            if y not in dist:
                dist[y] = dx + 1
                dq.append(y)
    return dist


def evaluate(gens, n, cosets):
    """Return (num_covered, tot_rot, u_list). Each level's chain length u_r is the
    shortest chain to ANY member of its relaxed coset; a level is covered iff some
    member is reachable. tot_rot = sum_r u_r * 2^r over covered levels only."""
    dist = bfs_dist(gens, 2 * n)
    u = []
    for cs in cosets:
        ds = [dist[t] for t in cs if t in dist]
        u.append(min(ds) if ds else None)
    covered = sum(1 for x in u if x is not None)
    tot = sum(u[i] * (1 << i) for i in range(len(u)) if u[i] is not None)
    return covered, tot, u


def relaxed_members(gens, n, cosets):
    """The coset member each level resolves to (shortest chain; ties -> smallest index),
    for display. Mirrors the runtime mhks_relaxed_targets."""
    dist = bfs_dist(gens, 2 * n)
    out = []
    for cs in cosets:
        best, best_d = None, None
        for t in cs:
            d = dist.get(t)
            if d is not None and (best_d is None or d < best_d):
                best_d, best = d, t
        out.append(best)
    return out


def covering_singles(n, cosets):
    """Every unit g whose own subgroup covers every level (some coset member reachable),
    ranked by its own tot_rot. Under relaxation many more units cover, so this pool is
    larger than the canonical-target-only search would give."""
    L = len(cosets)
    ranked = []
    for g in range(3, 2 * n, 2):
        cov, tot, _ = evaluate([g], n, cosets)
        if cov == L:
            ranked.append((tot, g))
    ranked.sort()
    return [g for _, g in ranked]


def select_gens(n, cosets, num_gens, budget=100_000):
    """Choose `num_gens` generators covering every level with minimum tot_rot.

    Exhaustive search over a candidate pool, returning the cheapest covering
    num_gens-subset (scored by BFS with per-level coset minimization). The pool is

      pool = canonical coset representatives  UNION  covering_singles

    where `covering_singles` are units whose own subgroup already covers all levels.
    Because covering_singles scans every odd residue with coset-aware coverage, any
    coset member that helps is already a candidate generator -- relaxation widens
    this pool automatically. Including the canonical representatives matters: a level
    representative used directly as a generator is reachable in a single hop (u_r=1),
    so as num_gens approaches the level count the best set is just "use the high-weight
    representatives directly" -- e.g. num_gens == #levels gives tot_rot = sum_r 2^r
    (the absolute floor).

    The covering-singles tail is trimmed so C(len(pool), num_gens) <= budget, but the
    representatives are always kept. At least one covering single is retained so a
    covering combo always exists. This is the optimum *over that pool* -- not a
    guaranteed global optimum.
    """
    from itertools import combinations
    from math import comb
    singles = covering_singles(n, cosets)
    if not singles:
        raise SystemExit(
            "no single generator covers all levels at this operating point, even "
            "with relaxation: the levels' cosets span more than one subgroup, so "
            ">=2 generators are needed even to cover. This tool only searches "
            "covering singles -- pick a different levels value or extend it.")
    # Always-kept core: the canonical coset representatives (deduped, valid odd units).
    reps = [cs[0] for cs in cosets]
    core = [t for t in dict.fromkeys(reps) if 3 <= t < 2 * n and t % 2 == 1]
    extra = [g for g in singles if g not in set(core)]   # covering singles, ranked
    # Grow the pool with covering singles while the subset count stays in budget;
    # keep at least one covering single so some combo is guaranteed to cover.
    pool = list(core)
    for g in extra:
        if len(pool) - len(core) == 0 or comb(len(pool) + 1, num_gens) <= budget:
            pool.append(g)
        else:
            break
    best = None
    for combo in combinations(pool, num_gens):
        cov, tot, _ = evaluate(list(combo), n, cosets)
        if cov == len(cosets) and (best is None or tot < best[0]):
            best = (tot, list(combo))
    return list(best[1]) if best else (extra[:num_gens] or pool[:num_gens])


def config_tree_height():
    """tree_height from the parameter header."""
    h = re.search(r"constexpr size_t tree_height\s*=\s*(\d+);", open(CONFIG).read())
    return int(h.group(1))


def main():
    ap = argparse.ArgumentParser(description="Find expansion generators by BFS.")
    ap.add_argument("--num_gens", type=int, default=1, help="number of generators (default 1)")
    ap.add_argument("--height", type=int, default=None,
                    help="expansion tree height; if omitted, read tree_height from params.h")
    ap.add_argument("--n", type=int, default=2048, help="ring degree N (modulus 2N)")
    ap.add_argument("--budget", type=int, default=100_000,
                    help="max #generator-subsets to evaluate; the covering-single "
                         "pool is auto-trimmed so C(pool, num_gens) <= budget. Raise "
                         "it to search wider/closer-to-optimal (slower). Default 1e5.")
    args = ap.parse_args()

    levels = args.height if args.height is not None else config_tree_height()
    num_gens = args.num_gens

    if levels <= 0:
        sys.exit(f"levels = {levels} <= 0")
    n = args.n
    targets = targets_for(n, levels)
    cosets = cosets_for(n, levels)
    w = 1 << levels

    gens = select_gens(n, cosets, num_gens, budget=args.budget)
    cov, tot, u = evaluate(gens, n, cosets)
    members = relaxed_members(gens, n, cosets)

    print(f"height={levels} (w={w}), N={n}")
    print(f"canonical targets (tau_(N>>r)+1, r=0..{levels-1}): {targets}")
    print(f"generators ({len(gens)}): {gens}")
    print(f"coverage: {cov}/{len(cosets)}" + ("  [FULL]" if cov == len(cosets) else "  [INCOMPLETE]"))
    print(f"tot_rot = {tot}   per-level chain length u_r = {u}")
    print(f"relaxed target per level (shortest-word coset member): {members}")
    if cov != len(cosets):
        missing = [targets[i] for i in range(len(cosets)) if u[i] is None]
        print(f"\n!! {len(gens)} generator(s) do NOT cover levels with canonical targets "
              f"{missing}. No coset member of these levels lies in <gens>; add a generator "
              f"in a covering subgroup or raise --num_gens.")


if __name__ == "__main__":
    main()
