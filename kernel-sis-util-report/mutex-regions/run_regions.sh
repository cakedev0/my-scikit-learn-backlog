#!/bin/bash
# usage: run_regions.sh <n_threads>
cd "$(dirname "$0")"; T=$1
gcc -O2 -fopenmp regions2.c -o regions2 || exit 1
echo "$(uname -r) threads=$T $(gcc --version | head -1)"
run() { tag=$1; shift; for kind in none mutex; do for r in 1 2 3; do sleep 3; echo "$tag $kind: $(env OMP_NUM_THREADS=$T "$@" timeout 300 ./regions2 $kind)"; done; done; }
run "spin        " GOMP_SPINCOUNT=300000
run "spin pinned " GOMP_SPINCOUNT=300000 OMP_PROC_BIND=true OMP_PLACES=threads
run "passive     " GOMP_SPINCOUNT=1
