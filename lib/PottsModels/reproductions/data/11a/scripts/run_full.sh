#!/usr/bin/env bash
# The FULL tier: run_full.sh <out dir> [parallel jobs, default 4]. Run it from the checkout
# root. JULIA names the Julia command (default: julia). A finished job is not run again.
set -euo pipefail
out=$1; parallel=${2:-4}; julia=${JULIA:-julia}
here=$(dirname "$0")
n=$($julia --project=lib/PottsModels/test "$here/run.jl" --tier full --list | wc -l)
seq "$n" | xargs -P "$parallel" -I{} \
    $julia -t 2 --project=lib/PottsModels/test "$here/run.jl" --tier full --job {} --out "$out"
$julia --project=lib/PottsModels/test "$here/analyze.jl" "$out" full
