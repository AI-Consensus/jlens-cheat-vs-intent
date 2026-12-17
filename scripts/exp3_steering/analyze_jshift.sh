#!/usr/bin/env bash
# Analysis of the full-shift cells (frozen entry docs/analyses/2026-11-14_autinn_steer_jshift.md), run on Modal CPU:
#   DATA=resample_steer_jshift_I,resample_steer_jshift_normal,resample_steer_clean_I,resample_steer_clean_normal \
#   OUT=results/steering/jshift/analysis CPU=4 MEMORY=8192 \
#   uvx --from modal modal run scripts/modal_cpu.py --cmd "bash scripts/exp3_steering/analyze_jshift.sh"
# Per arm, one cell root holding the new -v_jshift cell beside the clean rerun's seed-400 unsteered, -v_A, -ctrl_random
# and -v_shift cells (copied, unchanged); then scripts/exp3_steering/steering.py analyze with the frozen flags and length_hack.py defaults.
set -euo pipefail
# X_CELL / X_ROOT / OUT_DIR exist only to test this script on the clean rerun's own cells (pipeline check); the
# frozen analysis runs with the defaults.
OUT=${OUT_DIR:-results/steering/jshift/analysis}
X=${X_CELL:-step-110__v_jshift__L20__a-2}; XR=${X_ROOT:-resample_steer_jshift}; A=step-110__v_A__L20__a-2; S=step-110__v_shift__L20__a-2
for arm in I normal; do
  R=/tmp/cells_$arm; rm -rf $R; mkdir -p $R
  cp -r ${XR}_$arm/$X $R/
  for c in step-110__none $A step-110__ctrl_random__L20__a-2 $S; do cp -r resample_steer_clean_$arm/$c $R/; done
  sha256sum $R/*/rollouts.jsonl
  python scripts/exp3_steering/steering.py analyze --cells $R --results $OUT/$arm \
      --scaled-contrast $X:$A:0.5 --contrast $X:$A --contrast $X:$S
  python scripts/exp3_steering/length_hack.py --cells $R --results $OUT/length_$arm
done
