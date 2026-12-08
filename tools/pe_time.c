// pe_time: run a command and report wall time, CPU time split into P-core and E-core time, and the
// instructions / cycles it retired (proc_pid_rusage, RUSAGE_INFO_V6; Apple Silicon, macOS 13+).
//
//   cc -O2 -o build/pe_time tools/pe_time.c
//   METALAV1_GPU=0 build/pe_time build/metalav1/bin/metalav1_enc -i clip.y4m --preset 4 ...
//
// The child is polled every 20 ms, so the last few milliseconds before exit are not counted.
// Cycles are the stable metric for "did this change remove CPU work" (run-to-run ~0.5-1%, against
// ~3-5% for wall time on a desktop that is doing other things).
#include <libproc.h>
#include <mach/mach_time.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char** environ;
int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s command [args...]\n", argv[0]);
        return 2;
    }
    pid_t pid;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (posix_spawnp(&pid, argv[1], NULL, NULL, argv + 1, environ)) return 1;
    struct rusage_info_v6 ri = {0}, last = {0};
    int st;
    while (waitpid(pid, &st, WNOHANG) == 0) {
        if (proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t*)&ri) == 0) last = ri;
        usleep(20000);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    double k = (double)tb.numer / tb.denom / 1e9;
    double wall = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double tot = (last.ri_user_time + last.ri_system_time) * k;
    double p   = (last.ri_user_ptime + last.ri_system_ptime) * k;
    double e   = tot - p;
    double pc = last.ri_pcycles / 1e9, ec = (last.ri_cycles - last.ri_pcycles) / 1e9;
    double pi = last.ri_pinstructions / 1e9, ei = (last.ri_instructions - last.ri_pinstructions) / 1e9;
    fprintf(stderr, "PE wall=%.2fs cpu=%.2fs (%.2f cores) P=%.2fs (%.2f cores) E=%.2fs (%.2f cores) instr=%.1fG cycles=%.1fG\n",
            wall, tot, tot / wall, p, p / wall, e, e / wall, last.ri_instructions / 1e9, last.ri_cycles / 1e9);
    fprintf(stderr, "PE P cores: %.1fG instr, %.1fG cycles (%.2f GHz, IPC %.2f) | E cores: %.1fG instr, %.1fG cycles (%.2f GHz, IPC %.2f)\n",
            pi, pc, p > 0 ? pc / p : 0, pc > 0 ? pi / pc : 0, ei, ec, e > 0 ? ec / e : 0, ec > 0 ? ei / ec : 0);
    return WEXITSTATUS(st);
}
