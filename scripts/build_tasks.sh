#!/bin/bash
# Rebuild the 15 evaluation tasks used in the paper (deterministic for a given seed).
#   scripts/build_tasks.sh            # all 15 (about 10-20 minutes; runs FEA, fracture and virtual scans)
#   scripts/build_tasks.sh bellcrank  # just one
set -euo pipefail
cd "$(dirname "$0")/.."
HARDER="clevis_bracket motor_mount pipe_saddle bellcrank lifting_lug hinge_leaf bar_clamp_arm shaft_coupler snap_hook tee_plate"
PRINTED="phys_bracket phys_hook phys_flange phys_arm phys_coupling"
parts="${*:-$HARDER $PRINTED}"
for p in $parts; do
  case " $PRINTED " in *" $p "*) out=tasks_physical ;; *) out=tasks_gen10 ;; esac
  echo "== $p -> $out"
  .venv/bin/mendcad build-task --part "$p" --variant synthetic --seed 0 --out "$out"
done
