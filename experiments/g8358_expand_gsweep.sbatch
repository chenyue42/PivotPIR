#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --constraint=CPU_MODEL
#SBATCH --job-name=pivot-expand-gsweep
#SBATCH --output=bench/g8358_%j.log

# Provenance record for the paper's Figure 2 numbers: the exact job that
# measured them (one Xeon Platinum 8358 core, SMT off). Replication does
# NOT need this file or Slurm -- use run_expand_gsweep.sh in this directory.
#
# Builds ON the node from the frozen snapshot bench/src-expswp (a copy of the
# source tree; bench/ is the gitignored working area for cluster runs), then
# runs three passes of the expand_g_sweep test.
set -x
cd "$SLURM_SUBMIT_DIR"
hostname
lscpu | grep -E "Model name|Thread\(s\) per core"
date
SNAP="bench/src-expswp"
(cd "$SNAP" && python3 run.py --build-only && cp build/PivotPIR "build/PivotPIR.$SLURM_JOB_ID")
grep -c "march=native" "$SNAP/build/CMakeFiles/PivotPIR.dir/flags.make"
for REP in 1 2 3; do
  echo "###PASS $REP"
  (cd "$SNAP/build" && "./PivotPIR.$SLURM_JOB_ID" --test expand_g_sweep)
done
rm -f "$SNAP"/build/PivotPIR."$SLURM_JOB_ID"
date
