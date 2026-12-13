// Wake the dispatcher repeatedly and check that each call gets its full team.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <ve_offload.h>

int main(void)
{
  const struct timespec pause = {0, 100000000};
  if (setenv("VE_OMP_NUM_THREADS", "2", 1) ||
      setenv("VEO_IDLE_TIMEOUT_MS", "10", 1) ||
      setenv("VEO_IDLE_POLL_US", "1000", 1))
    return 1;

  struct veo_proc_handle *proc = veo_proc_create(-1);
  if (!proc)
    return 1;

  int failed = 1;
  uint64_t lib = veo_load_library(proc, "./libvetestomp.so");
  uint64_t sym = lib ? veo_get_sym(proc, lib, "omp_loop") : 0;
  struct veo_args *args = veo_args_alloc();
  if (!sym || !args)
    goto out;

  for (int i = 0; i < 3; i++) {
    uint64_t threads = 0;
    if (nanosleep(&pause, NULL) ||
        veo_call_sync(proc, sym, args, &threads) || threads != 2) {
      fprintf(stderr, "OpenMP call %d after idle failed\n", i);
      goto out;
    }
  }
  // The exit command must also wake a parked dispatcher.
  failed = nanosleep(&pause, NULL) != 0;
out:
  if (args)
    veo_args_free(args);
  if (veo_proc_destroy(proc))
    failed = 1;
  return failed;
}
