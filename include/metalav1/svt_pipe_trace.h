// Diagnostic pipeline trace (METALAV1_PIPE_TRACE=1): one line per picture-level pipeline event on
// stderr, "MAV1T <event> <picture_number> <temporal_layer> <microseconds>". Off by default; when off
// each call is one predictable branch. Used by scripts/pipe_trace.py to measure where a picture's
// latency on the reference chain goes (mode decision, loop filters, entropy coding, feedback).
#ifndef METALAV1_SVT_PIPE_TRACE_H
#define METALAV1_SVT_PIPE_TRACE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(__APPLE__)
#include <pthread.h>
#endif

static inline int metalav1_pipe_trace_on(void) {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("METALAV1_PIPE_TRACE");
        on            = (e && atoi(e) != 0) ? 1 : 0;
    }
    return on;
}

static inline void metalav1_pipe_trace(const char* ev, uint64_t pic, int tl) {
    if (metalav1_pipe_trace_on()) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        fprintf(stderr, "MAV1T %s %llu %d %llu\n", ev, (unsigned long long)pic, tl,
                (unsigned long long)ts.tv_sec * 1000000ull + (unsigned long long)ts.tv_nsec / 1000ull);
    }
}

// Interval variant: "MAV1T <event> <picture_number> <temporal_layer> <end us> <begin us> <cpu at end>".
static inline uint64_t metalav1_pipe_trace_now(void) {
    if (!metalav1_pipe_trace_on()) {
        return 0;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static inline void metalav1_pipe_trace_span(const char* ev, uint64_t pic, int tl, uint64_t begin_us) {
    if (metalav1_pipe_trace_on()) {
        size_t cpu = 0;
#if defined(__APPLE__)
        (void)pthread_cpu_number_np(&cpu);
#endif
        fprintf(stderr, "MAV1T %s %llu %d %llu %llu %zu\n", ev, (unsigned long long)pic, tl,
                (unsigned long long)metalav1_pipe_trace_now(), (unsigned long long)begin_us, cpu);
    }
}
#endif
