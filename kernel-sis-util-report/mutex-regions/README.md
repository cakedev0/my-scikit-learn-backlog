# A lock inside a parallel region: stalls on hybrid x86, on 7.0 too

`../report.txt` is about wakeups after a serial gap (`spin_pair`), which got
~100x worse in v7.2. This folder is about another way to get two threads of a
spinning team on one CPU: a thread that blocks inside the parallel region. It
stalls on 7.0 as well, so it is not the SIS_UTIL regression. It is what makes
the k-means++ init of scikit-learn 1.10 slow with the PyPI wheels on hybrid
CPUs (one single-threaded OpenBLAS `gemm` per thread per region, and OpenBLAS
before `OpenBLAS#6105` takes a global lock in each call).

- `regions2.c`: 2 x `N_REP` OpenMP regions (the second half is timed), with or
  without one `pthread_mutex` per thread per region. Prints the time per region,
  the thread migrations and the time the threads waited in a runqueue (from
  `/proc/self/task/*/sched` and `schedstat`).
- `run_regions.sh N_THREADS`: spinning, spinning + pinned, passive. Results in
  `results/timings.txt`.
- `mutex_regions.bt`, `run_trace.sh N_THREADS N_P_CPUS`: bpftrace on the same
  program (needs root). Which kernel path migrates the threads, where the
  wakeups put them, and how long they wait. Results in `results/trace-*.txt`.

Machines (2026-12-01, all under `benchlock`, system libgomp):
`intel-gamer-gpu`, Core Ultra 9 285 (8 P + 16 E), Ubuntu 7.0.0-31, 24 threads.
`intel-laptop`, Core Ultra X7 358H (4 P + 8 E + 4 LP-E), Ubuntu 7.3.0-10, 16
threads. `intel-xeon`, Xeon 6787P, Ubuntu 7.0.0-27, 22 threads on 22 cores of
one NUMA node.

## Timings

us per region, 3 runs of 5000 regions:

| | kernel | spin | spin + mutex | spin + mutex, pinned | passive + mutex |
|---|---|---|---|---|---|
| Core Ultra 9 285 | 7.0.0-31 | 9-15 | 5550-5930 | 17-18 | 32 |
| Core Ultra X7 358H | 7.3.0-10 | 17-18 | 6300-7590 | 27-28 | 113-116 |
| Xeon 6787P | 7.0.0-27 | 18 | 53-64 | 47-64 | 1080 |

In the slow cells the threads migrate 5 times per region (285) or ~1 time
(358H) and wait 34-72 s in a runqueue in total, for 28-38 s of wall time. 0
migrations on the Xeon, and 0 on the hybrid CPUs when pinned.

## Traces

`spin + mutex`, 6000 regions per machine (the stall is the same with the
tracing: 6.0 and 5.6 ms per region).

| | 285, 7.0.0-31 | 358H, 7.3.0-10 |
|---|---|---|
| wakeups (all from `futex_wake`) | 70601 | 9621 |
| stays on its previous CPU, which is idle | 57% | 89% |
| previous CPU idle, moved to another idle CPU | 36% | 2% |
| previous CPU taken by a teammate | 6% | 9% |
| put on a busy CPU | 0.07% | 7% |
| `select_idle_capacity()` calls, returned -1 | 65995, 0.07% | 3621, 21% |
| migrations | 38836 | 3720 |
| from the wakeup (`try_to_wake_up`) | 78% | 12% |
| from the idle balance (new idle, nohz, periodic) | 19% | 47% |
| from the active balance (`active_load_balance_cpu_stop`) | 3% | 41% |
| time waiting after a wakeup | 16.0 s | 1.4 s |
| time waiting after a preemption | 21.5 s | 17.5 s |

Both end the same way: two threads of the team on one CPU, and the one that
doesn't run waits 2 to 4 ms (8747 and 7808 waits in that bucket after a
preemption), which is the time per region. How they get there differs:

- **285 on 7.0**: the wakeups do it. A third of them move the thread to another
  idle CPU although its previous CPU is idle (mostly from a P CPU to another P
  CPU, 5256 times from an E CPU to a P CPU). The chosen CPU is nearly always
  idle when it is chosen, but 12% of the wakeups then wait more than 0.25 ms to
  run. I didn't trace who takes the CPU in between (another wakeup choosing the
  same CPU, I guess).
- **358H on 7.3**: the balancer moves spinning threads (1279 migrations from an
  E CPU to a P CPU, 1278 the other way, 41% of the migrations by the active
  balance). The thread that blocked then finds a teammate on its CPU, and
  `select_idle_capacity()` returns -1 for 21% of its calls: 559 wakeups stay on
  the previous P CPU with the teammate running there. That -1 is the behavior
  of `../report.txt`.

The two machines differ by the CPU and by the kernel, so I can't say which one
explains the difference.

## Why only hybrid CPUs

From `select_idle_sibling()` (same in v7.0 and v7.3): on asymmetric
capacities, the shortcuts that return the idle `target` or the idle `prev` CPU
also need `asym_fits_cpu()`, i.e. `util * 1.25 < capacity` (`fits_capacity()`).
A thread that spins has a utilization close to the capacity of its CPU, so it
"fits" nowhere and each wakeup goes through `select_idle_capacity()`, which
scans for the idle CPU with the best capacity. On the Xeon the first check
returns the previous CPU when it is idle, and nobody else moves there.

Measured utilization of the woken threads (`p->se.avg.util_avg`):

| | spin + mutex | passive + mutex |
|---|---|---|
| 285 (P 992, E 724: fits below 793 and 579) | 97% above 600 | all below 400 |
| 358H (P 1005-1024, E 701, LP-E 625: fits below ~810, 560, 500) | 300 to 1000 | all below 400 |

And `select_idle_capacity()` is called for 93% of the wakeups (285) and 38%
(358H) when spinning, against 0.05% and 0.07% in passive mode, where more than
99.8% of the wakeups stay on the previous CPU.

It also takes time to start: with `N_REP=1000` on the 358H the whole run takes
0.06 s, with 2 migrations and utilizations of 300 to 700 (the threads are new).
The first `kmeans_plusplus` call of a process is also the fast one (0.2-0.3 s,
then 1.3-1.7 s).

Not done: the same machine on both kernels, `NO_SIS_UTIL` on this workload,
who takes the CPU between the choice and the wakeup on 7.0.
