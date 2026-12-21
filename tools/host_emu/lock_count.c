// Host-side lock counter for the SVT-AV1 threading paths (Linux/glibc; LD_PRELOAD into SvtAv1EncApp).
//
// Counts semaphore and mutex calls per encode so thread-overhead changes can be compared without a Mac:
//   gcc -shared -fPIC -O2 -o /tmp/lock_count.so tools/host_emu/lock_count.c -ldl -lpthread
//   LD_PRELOAD=/tmp/lock_count.so build/host_emu/bin/SvtAv1EncApp -i clip.y4m --preset 10 --lp 4 -n 8 -b out.ivf
// prints "[lock_count] sem_wait=... mutex_lock=..." to stderr at exit. macOS uses dispatch semaphores and
// pthread mutexes behind svt_threads.c; this counts the same SVT call sites on the Linux emulator.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdio.h>

static _Atomic unsigned long n_sem_wait, n_sem_post, n_mtx_lock, n_mtx_unlock, n_cond_wait, n_cond_signal;

static int (*real_sem_wait)(sem_t*);
static int (*real_sem_post)(sem_t*);
static int (*real_mtx_lock)(pthread_mutex_t*);
static int (*real_mtx_unlock)(pthread_mutex_t*);
static int (*real_cond_wait)(pthread_cond_t*, pthread_mutex_t*);
static int (*real_cond_signal)(pthread_cond_t*);

__attribute__((constructor)) static void lock_count_init(void) {
    real_sem_wait     = dlsym(RTLD_NEXT, "sem_wait");
    real_sem_post     = dlsym(RTLD_NEXT, "sem_post");
    real_mtx_lock     = dlsym(RTLD_NEXT, "pthread_mutex_lock");
    real_mtx_unlock   = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    real_cond_wait    = dlsym(RTLD_NEXT, "pthread_cond_wait");
    real_cond_signal  = dlsym(RTLD_NEXT, "pthread_cond_signal");
}

__attribute__((destructor)) static void lock_count_fini(void) {
    fprintf(stderr, "[lock_count] sem_wait=%lu sem_post=%lu mutex_lock=%lu mutex_unlock=%lu cond_wait=%lu cond_signal=%lu\n",
            atomic_load(&n_sem_wait), atomic_load(&n_sem_post), atomic_load(&n_mtx_lock), atomic_load(&n_mtx_unlock),
            atomic_load(&n_cond_wait), atomic_load(&n_cond_signal));
}

int sem_wait(sem_t* s) { atomic_fetch_add(&n_sem_wait, 1); return real_sem_wait(s); }
int sem_post(sem_t* s) { atomic_fetch_add(&n_sem_post, 1); return real_sem_post(s); }
int pthread_mutex_lock(pthread_mutex_t* m) { atomic_fetch_add(&n_mtx_lock, 1); return real_mtx_lock(m); }
int pthread_mutex_unlock(pthread_mutex_t* m) { atomic_fetch_add(&n_mtx_unlock, 1); return real_mtx_unlock(m); }
int pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m) { atomic_fetch_add(&n_cond_wait, 1); return real_cond_wait(c, m); }
int pthread_cond_signal(pthread_cond_t* c) { atomic_fetch_add(&n_cond_signal, 1); return real_cond_signal(c); }
