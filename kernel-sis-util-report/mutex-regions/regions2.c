// gcc -O2 -fopenmp regions2.c -o regions2 ; [N_REP=5000] ./regions2 <none|mutex>
// Parallel regions (optionally with one pthread_mutex per thread per region), then
// prints us/region, thread migrations and time spent waiting in a runqueue.
#define _GNU_SOURCE
#include <dirent.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void sched_totals(long *migrations, double *run_delay) {
    DIR *d = opendir("/proc/self/task"); struct dirent *e; char path[256], line[256];
    *migrations = 0; *run_delay = 0;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        snprintf(path, sizeof path, "/proc/self/task/%s/sched", e->d_name);
        FILE *f = fopen(path, "r");
        if (f) { while (fgets(line, sizeof line, f)) { long v; if (sscanf(line, "se.nr_migrations : %ld", &v) == 1) *migrations += v; } fclose(f); }
        snprintf(path, sizeof path, "/proc/self/task/%s/schedstat", e->d_name);
        f = fopen(path, "r");
        if (f) { long long a, b; if (fscanf(f, "%lld %lld", &a, &b) == 2) *run_delay += b / 1e9; fclose(f); }
    }
    closedir(d);
}

int main(int argc, char **argv) {
    int use_mutex = argc > 1 && !strcmp(argv[1], "mutex");
    int n_rep = getenv("N_REP") ? atoi(getenv("N_REP")) : 5000, n = 5000 * 50;
    double *x = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) x[i] = i * 1e-6;
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    double total = 0, t0 = 0, d0 = 0, d1; long m0 = 0, m1;
    for (int rep = 0; rep < 2 * n_rep; rep++) {
        if (rep == n_rep) { sched_totals(&m0, &d0); t0 = omp_get_wtime(); }
        double acc = 0;
        #pragma omp parallel reduction(+:acc)
        {
            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) acc += x[i] * x[i];
            if (use_mutex) { pthread_mutex_lock(&mutex); total += 1; pthread_mutex_unlock(&mutex); }
        }
        total += acc;
    }
    double t = omp_get_wtime() - t0;
    sched_totals(&m1, &d1);
    printf("%8.1f us/region  migrations/region %.3f  runqueue wait %.2f s (wall %.2f s)\n",
           t / n_rep * 1e6, (double)(m1 - m0) / n_rep, d1 - d0, t);
    return total < 0;
}
