#!/bin/bash
# usage: run_trace.sh <n_threads> <n_P_cpus>
cd "$(dirname "$0")"; T=$1; NP=$2
gcc -O2 -fopenmp -w regions2.c -o regions2 || exit 1
echo "### $(uname -r), $T threads, P CPUs 0-$((NP-1))"
for cfg in "spin mutex GOMP_SPINCOUNT=300000" "spin none GOMP_SPINCOUNT=300000" "passive mutex GOMP_SPINCOUNT=1"; do
  set -- $cfg; sleep 5
  echo; echo "##### $1, $2"
  sudo -n env OMP_NUM_THREADS=$T N_REP=${N_REP:-3000} $3 bpftrace mutex_regions.bt $NP -c "./regions2 $2" 2>&1 | grep -v "^Attaching\|^$" 
done
