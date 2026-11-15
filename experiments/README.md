# Experiment replication

Commands to reproduce the measured artifacts in the PivotPIR paper. Everything runs from this repository on any Linux or macOS machine with a C++ toolchain, CMake, and Python 3; `run.py` drives the build. The benchmarks are single-threaded, so no cluster, scheduler, or special hardware is required. Run on an idle machine for stable numbers. Absolute times depend on the CPU; the shapes and ratios are what the paper's claims rest on.

## Figure 2 (`fig_rks_g_sweep`): expansion time per (height, generator count)

One binary sweeps everything at runtime: the `expand_g_sweep` test expands ONE compressed root through a full tree of height $h = 5..9$ with the best $G$-generator set for $G = 1..\min(7, h)$ (sets and predicted key-switch counts are embedded in `src/tests/sweep/test_expand_g_sweep.cpp`, produced by the search in `tools/mhks_gens.py`; regenerate them if the search changes). The timed section is the per-query b-side pass, repeated until at least 200 ms and averaged; the shallowest height decode-gates every generating set.

```sh
# Builds the code, runs three passes, writes the log and the
# figure next to this README. First argument = path to the repository root.
experiments/run_expand_gsweep.sh .
```

Or by hand, which is all the script does:

```sh
python3 run.py --build-only
for i in 1 2 3; do (cd build && ./PivotPIR --test expand_g_sweep); done > sweep.log
python3 experiments/plot_rks_g_sweep.py sweep.log fig_rks_g_sweep.pdf
```

The published figure is the produced PDF copied into the paper repository as `images/fig_rks_g_sweep.pdf`.

The plot shows the measured time on a linear axis, one line per height ending at $G = h$, means over the passes with min-max error bars (the predicted key-switch counts stay in Table 1).


## Table 1 (`tab:rks-gens`): key-switch counts per height and generator count

Pure computation, runs anywhere in seconds. The relaxed-target columns come from the search in `tools/mhks_gens.py`; the WhisPIR column is the best single generator under exact level targets.

```sh
python3 - <<'EOF'
import sys
sys.path.insert(0, "tools")
from mhks_gens import cosets_for, evaluate, covering_singles, select_gens, bfs_dist, targets_for
n = 2048
for h in (5, 6, 7, 8, 9, 10):
    cosets = cosets_for(n, h)
    for G in (1, 2, 3, 4):
        singles = covering_singles(n, cosets)
        gens = singles[:1] if G == 1 else select_gens(n, cosets, G)
        print(h, G, evaluate(gens, n, cosets)[1])
    # WhisPIR column: exact targets, best single generator.
    ts = targets_for(n, h)
    best = min((sum(d[t] << r for r, t in enumerate(ts)) for g in range(3, 2*n, 2)
                if all(t in (d := bfs_dist([g], 2*n)) for t in ts)), default=None)
    print(h, "whispir", best)
EOF
```

The WhisPIR column was independently cross-checked with a standalone brute force over all odd units with the same weighted objective.
