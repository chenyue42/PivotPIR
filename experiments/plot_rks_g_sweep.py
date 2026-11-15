#!/usr/bin/env python3
"""Figure (fig_rks_g_sweep): measured one-root expansion time against the
generator count G, one line per tree height h. A line ends at G = h, where
every level has a dedicated key. Linear axis. Data comes from one
bench/g8358_expand_gsweep.sbatch log (three passes of expand_g_sweep);
times are the mean of the passes with the min-max spread as error bars.

Usage:
  python3 plot_rks_g_sweep.py <bench_log> [out.pdf]
"""
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

log_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else "fig_rks_g_sweep.pdf"

times = defaultdict(list)  # (h, G) -> [ms per pass]
for line in open(log_path):
    m = re.search(r"###GS\s+(\d+)\s+(\d+) \|\s+\d+ \|\s+([\d.]+) \|", line)
    if m:
        times[(int(m.group(1)), int(m.group(2)))].append(float(m.group(3)))

hs = sorted({h for h, _ in times})
assert hs, f"no ###GS rows found in {log_path}"
passes = {len(v) for v in times.values()}
assert len(passes) == 1, f"points have unequal pass counts: {passes}"

plt.rcParams.update({"font.family": "serif", "font.size": 9})
fig, ax = plt.subplots(figsize=(4.8, 3.0))
colors = {h: cm.Blues(0.35 + 0.6 * (h - hs[0]) / (hs[-1] - hs[0])) for h in hs}
markers = {h: m for h, m in zip(hs, ["o", "s", "D", "^", "v", "P"])}

top = 0.0
for h in hs:
    gs = sorted(g for hh, g in times if hh == h)
    ys = [sum(times[(h, g)]) / len(times[(h, g)]) for g in gs]
    lo = [ys[i] - min(times[(h, g)]) for i, g in enumerate(gs)]
    hi = [max(times[(h, g)]) - ys[i] for i, g in enumerate(gs)]
    ax.errorbar(gs, ys, yerr=[lo, hi], marker=markers[h], ms=4, lw=1.2,
                capsize=2, color=colors[h], label=f"$h={h}$")
    top = max(top, max(ys))

ax.set_ylim(0, top * 1.08)
ax.set_xlabel("generator count $G$")
ax.set_ylabel("expansion time (ms)")
ax.set_xticks(sorted({g for _, g in times}))
ax.grid(True, lw=0.3, alpha=0.4)
ax.legend(frameon=False, ncol=1, loc="upper right", handletextpad=0.4)
fig.tight_layout()
fig.savefig(out_path)
print(f"wrote {out_path}")
for h in hs:
    gs = sorted(g for hh, g in times if hh == h)
    print(f"h={h}: " + "  ".join(
        f"G{g}: {sum(times[(h,g)])/len(times[(h,g)]):6.2f} ms" for g in gs))
