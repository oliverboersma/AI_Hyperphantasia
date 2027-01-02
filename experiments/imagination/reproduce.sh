#!/bin/sh
# The main figure and every committed mark of RESULTS.md.
#   sh experiments/imagination/reproduce.sh        from the results kept here: seconds, needs only numpy and torch
#   sh experiments/imagination/reproduce.sh all    from nothing: trains the small networks and runs the language model again (about 9 hours on four CPU cores)
set -e
cd "$(dirname "$0")"
M=Qwen/Qwen3-4B-Instruct-2507
if [ "$1" = all ]; then
  mkdir -p results/before && find results -maxdepth 1 -name '*.json' -exec mv {} results/before/ \; && mv results/nets results/before/nets && mkdir results/nets
  python stage1.py run 201 202 203 204 205
  python stage2.py run $M 401 402 403
  python stage3.py run $M 501 502 503
  python depth.py run $M 501 502 503
fi
python stage1.py score 201 202 203 204 205
python stage2.py score $M 401 402 403
python depth.py score $M 501 502 503
python stage3.py score $M 501 502 503
python figure.py
