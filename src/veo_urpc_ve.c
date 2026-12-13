/**
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 *
 *
 * VE specific handlers for ve-urpc.
 * 
 * Copyright (c) 2020 Erich Focht
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <dlfcn.h>
#include <limits.h>
#include <omp.h>
#include <pthread.h>
#include <time.h>

#include "veo_urpc.h"

extern __thread int __veo_finish;
pthread_t __handler_loop_pthreads[MAX_VE_CORES];
int __num_ve_peers = 0;
extern __thread urpc_peer_t *__thr_up;

static int idle_setting(const char *name, int fallback, int min, int max)
{
  const char *value = getenv(name);
  if (!value)
    return fallback;

  char *end;
  long n = strtol(value, &end, 10);
  if (end == value || *end || n < min || n > max) {
    VEO_ERROR("invalid %s=%s, using %d", name, value, fallback);
    return fallback;
  }
  return (int)n;
}

// The queue resides in host memory. Peek with the same loads as urpc_get_cmd,
// leaving all mailbox reads and updates to the normal progress loop.
static int command_pending(const transfer_queue_t *tq)
{
  int64_t put, get;
  asm volatile("lhm.l %0,0(%1)" : "=r"(put) : "r"(&tq->last_put_req));
  asm volatile("lhm.l %0,0(%1)" : "=r"(get) : "r"(&tq->last_get_req));
  asm volatile("fencem 3" ::: "memory");
  return put != get;
}

static void wait_for_command(const transfer_queue_t *tq, int poll_us)
{
  const struct timespec delay = {0, poll_us * 1000L};
  // Return to the dispatcher periodically even if the queue stays empty.
  for (int i = 0; i < 1000000 / poll_us && !command_pending(tq); ++i) {
    if (nanosleep(&delay, NULL))
      break;
  }
}

static int park_workers(const transfer_queue_t *tq, int poll_us)
{
  if (omp_get_max_threads() == 1) {
    wait_for_command(tq, poll_us);
    return 0;
  }

  // An OpenMP barrier can spin. Block the workers on a pthread barrier
  // and leave the parallel region before dispatching any user code.
  pthread_barrier_t wake;
  int error;
#pragma omp parallel shared(wake, error, tq, poll_us)
  {
#pragma omp single
    {
      error = pthread_barrier_init(&wake, NULL, omp_get_num_threads());
    }
    if (!error) {
      if (omp_get_thread_num() == 0)
        wait_for_command(tq, poll_us);
      pthread_barrier_wait(&wake);
    }
  }
  if (!error)
    pthread_barrier_destroy(&wake);
  return error;
}

//
// VE side main handler loop
//
void *ve_handler_loop(void *arg)
{
  ve_handler_loop_arg_t *a = (ve_handler_loop_arg_t *)arg;

  urpc_peer_t *up = a->up;
  __thr_up = up;
  VEO_DEBUG("pid=%d core=%d", getpid(), a->core);
  int rc = ve_urpc_init_dma(up, a->core);

  urpc_set_receiver_flags(&up->recv, 1);

  int timeout_ms = idle_setting("VEO_IDLE_TIMEOUT_MS", 0, 0, INT_MAX);
  int poll_us = timeout_ms ? idle_setting("VEO_IDLE_POLL_US", 1000, 1, 999999) : 0;
  unsigned int empty = 0;
  int64_t idle_since = -1;

  __veo_finish = 0;
  while (!__veo_finish) {
    // Limit the commands per call to fit the available send buffer.
    int done = ve_urpc_recv_progress(up, 3);
    if (!timeout_ms)
      continue;
    if (done) {
      empty = 0;
      idle_since = -1;
      continue;
    }
    // Amortize the clock read over a batch of empty polls.
    if (++empty % 1024)
      continue;

    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
      VEO_ERROR("cannot read idle clock, reverting to polling");
      timeout_ms = 0;
      continue;
    }
    int64_t now = ts.tv_sec * 1000LL + ts.tv_nsec / 1000000;
    if (idle_since < 0)
      idle_since = now;
    if (now - idle_since >= timeout_ms && park_workers(up->recv.tq, poll_us)) {
      VEO_ERROR("cannot initialize idle barrier, reverting to polling");
      timeout_ms = 0;
    }
  }
  ve_urpc_fini(up);
  return NULL;
}

//
// VE side helper functions, callable from offloaded kernels
//

/*
 * Retrieve the last (i.e. previous) request's result.
 *
 * @param offs offset from previous result, =0 means previous result
 * @param result pointer for storing result value
 * @return 0 if all went well
 * @return -1 if unpacking the payload ran out of space
 */
int veo_prev_req_result(int offs, uint64_t *result)
{
  urpc_comm_t *uc = &(__thr_up->send);
  transfer_queue_t *tq = uc->tq;
  void *payload;
  size_t plen;

  ve_prev_sent_payload(__thr_up, offs, &payload, &plen);
  int rc = urpc_unpack_payload(payload, plen, (char *)"L", result);
  VEO_DEBUG("veo_prev_req_result: %lu %p", *result, *result);
  return rc;
}

//
// Handlers
//

// The new thread can start after newpeer_handler returns. Keep the
// arguments on the receiving thread's stack for the entire dispatch loop.
static void *peer_handler_loop(void *peer)
{
  urpc_peer_t *up = peer;
  ve_handler_loop_arg_t arg = { .up = up, .core = up->core };
  return ve_handler_loop(&arg);
}

static int newpeer_handler(urpc_peer_t *up, urpc_mb_t *m, int64_t req,
                           void *payload, size_t plen)
{
  int segid, core;
  uint64_t stack_sz;
  pthread_attr_t _a;
  urpc_peer_t *new_up;

  urpc_unpack_payload(payload, plen, (char *)"IIL", &segid, &core, &stack_sz);
  new_up = ve_urpc_init(segid);
  if (!new_up) {
    int64_t reply = urpc_generic_send(up, URPC_CMD_RESULT, (char *)"L", (int64_t)-1);
    CHECK_REQ(reply, req);
    return -1;
  }
  new_up->core = core;

  ve_urpc_unpin();

  VEO_DEBUG("Received stacksize of VEO context thread : 0x%lx", stack_sz);
  pthread_attr_init(&_a);
  pthread_attr_setstacksize(&_a, stack_sz);

  // start new pthread
  int rc = pthread_create(&__handler_loop_pthreads[__num_ve_peers], &_a, peer_handler_loop, new_up);
  if (rc) {
    int new_req = urpc_generic_send(up, URPC_CMD_RESULT, (char *)"L", (int64_t)rc);
    VEO_ERROR("pthread_create failed with rc=%d", rc);
    return -1;
  }

  pthread_attr_destroy(&_a);

  __num_ve_peers++;

  ve_urpc_init_dma(up, up->core);
  
  int new_req = urpc_generic_send(up, URPC_CMD_RESULT, (char *)"L", (int64_t)rc);
  CHECK_REQ(new_req, req);
  return rc;
}


static int call_handler(urpc_peer_t *up, urpc_mb_t *m, int64_t req,
                        void *payload, size_t plen)
{
  void *stack = NULL;
  size_t stack_size = 0;
  uint64_t stack_top, recv_sp = 0, curr_sp;
  uint64_t addr = 0;
  uint64_t *regs, result;
  size_t nregs;
  int cmd = m->c.cmd;

  asm volatile ("or %0, 0, %sp": "=r"(curr_sp));

  VEO_DEBUG("cmd=%d", m->c.cmd);
  
  if (cmd == URPC_CMD_CALL) {
    urpc_unpack_payload(payload, plen, (char *)"LP", &addr, (void **)&regs, &nregs);
    nregs = nregs / 8;
    VEO_DEBUG("CALL nregs=%d", nregs);

    //
    // if addr == 0: send current stack pointer
    //
    if (addr == 0) {
      dprintf("call_handler sending stack pointer value sp=%lx\n", curr_sp);
      int64_t new_req = urpc_generic_send(up, URPC_CMD_RESULT, (char *)"L", curr_sp);
      CHECK_REQ(new_req, req);
      return 0;
    }
    VEO_DEBUG("no stack, nregs=%d", nregs);

  } else if (cmd == URPC_CMD_CALL_STKIN ||
             cmd == URPC_CMD_CALL_STKINOUT) {

    urpc_unpack_payload(payload, plen, (char *)"LPLLP",
                        &addr, (void **)&regs, &nregs,
                        &stack_top, &recv_sp,
                        &stack, &stack_size);
    nregs = nregs / 8;
    VEO_DEBUG("stack IN or INOUT, nregs=%d, stack_top=%p",
              nregs, (void *)stack_top);
  } else if (cmd == URPC_CMD_CALL_STKOUT) {
    urpc_unpack_payload(payload, plen, (char *)"LPLLQ",
                        &addr, (void **)&regs, &nregs,
                        &stack_top, &recv_sp,
                        &stack, &stack_size);
    nregs = nregs / 8;
    VEO_DEBUG("stack OUT, nregs=%d, stack_top=%p, stack_size=%lu",
              nregs, (void *)stack_top, stack_size);
  }
  //
  // check if sent stack pointer is the same as the current one
  //
  asm volatile ("or %0, 0, %sp": "=r"(curr_sp));

  if (recv_sp && recv_sp != curr_sp) {
    VEO_ERROR("stack pointer mismatch! curr=%p expected=%p\n", curr_sp, recv_sp);
    return -1;
  }
  //
  // prepare "fake" stack for current function, which enables us to pass
  // parameters and variables that look like local variables on this
  // function's stack.
  //
  if (cmd == URPC_CMD_CALL_STKIN ||
      cmd == URPC_CMD_CALL_STKINOUT) {
    memcpy((void *)stack_top, stack, stack_size);
  }
  //
  // set up registers and call the function
  //
  uint64_t r[MAX_ARGS_IN_REGS];
  for (int i = 0; i < (nregs > MAX_ARGS_IN_REGS ? MAX_ARGS_IN_REGS : nregs); i++)
    r[i] = regs[i];
  if (cmd == URPC_CMD_CALL) {
    if (nregs == 0) {
      asm volatile(
                   "or %s12, 0, %1\n\t"          /* target function address */
                   "bsic %lr, (,%s12)\n\t"       /* call */
                   "or %0, 0, %s0"
                   :"=r"(result):"r"(addr), "r"(r));
    } else {
      asm volatile("ld %s0, 0x0(,%2)\n\t"
                   "ld %s1, 0x8(,%2)\n\t"
                   "ld %s2, 0x10(,%2)\n\t"
                   "ld %s3, 0x18(,%2)\n\t"
                   "ld %s4, 0x20(,%2)\n\t"
                   "ld %s5, 0x28(,%2)\n\t"
                   "ld %s6, 0x30(,%2)\n\t"
                   "ld %s7, 0x38(,%2)\n\t"
                   "or %s12, 0, %1\n\t"          /* target function address */
                   "bsic %lr, (,%s12)\n\t"       /* call */
                   "or %0, 0, %s0"
                   :"=r"(result):"r"(addr), "r"(r)
                   :"s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7");
    }
  } else {
    asm volatile("ld %s0, 0x0(,%2)\n\t"
                 "ld %s1, 0x8(,%2)\n\t"
                 "ld %s2, 0x10(,%2)\n\t"
                 "ld %s3, 0x18(,%2)\n\t"
                 "ld %s4, 0x20(,%2)\n\t"
                 "ld %s5, 0x28(,%2)\n\t"
                 "ld %s6, 0x30(,%2)\n\t"
                 "ld %s7, 0x38(,%2)\n\t"
                 "or %s12, 0, %1\n\t"          /* target function address */
                 "st %fp, 0x0(,%sp)\n\t"       /* save original fp */
                 "st %lr, 0x8(,%sp)\n\t"       /* fake prologue */
                 "st %got, 0x18(,%sp)\n\t"
                 "st %plt, 0x20(,%sp)\n\t"
                 "or %fp, 0, %sp\n\t"          /* switch fp to new frame */
                 "or %sp, 0, %3\n\t"           /* switch sp to new frame */
                 "bsic %lr, (,%s12)\n\t"       /* call */
                 "or %sp, 0, %fp\n\t"          /* restore original sp */
                 "ld %fp, 0x0(,%sp)\n\t"       /* restore original fp */
                 "or %0, 0, %s0"
                 :"=r"(result):"r"(addr), "r"(r), "r"(stack_top)
                 :"s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7");
  }

  // "cmd" seems to be overwritten when we call the function.
  // We set "cmd", again
  cmd = m->c.cmd;

  if (cmd == URPC_CMD_CALL_STKOUT ||
      cmd == URPC_CMD_CALL_STKINOUT) {
    // copying back from stack must happen in the same function,
    // otherwise we might overwrite the stack! So we simply use a loop.
    #pragma _NEC ivdep
    for (int i = 0; i < stack_size / 8; i++) {
      ((uint64_t *)stack)[i] = ((uint64_t *)stack_top)[i];
    }
    VEO_DEBUG("sending RES_STK");
    int64_t new_req = urpc_generic_send(up, URPC_CMD_RES_STK, (char *)"LP",
                                        result, stack, stack_size);
    CHECK_REQ(new_req, req);
  } else {
    VEO_DEBUG("sending RESULT");
    int64_t new_req = urpc_generic_send(up, URPC_CMD_RESULT, (char *)"L", result);
    CHECK_REQ(new_req, req);
  }
  return 0;
}

static int access_pcircvsyc_register_handler(urpc_peer_t *up, urpc_mb_t *m, int64_t req,
                        void *payload, size_t plen)
{
  // use LHM. addr is 0x1400
  uint64_t addr = 0x1400;
  uint64_t regval;
  asm volatile("lhm.l %0,0(%1)":"=r"(regval):"r"(addr));
  VEO_DEBUG("access PCIRCVSYC register");
  urpc_generic_send(up, URPC_CMD_ACK, (char *)"");
  return 0;
}

void veo_urpc_register_ve_handlers(urpc_peer_t *up)
{
  int err;

  if ((err = urpc_register_handler(up, URPC_CMD_NEWPEER, &newpeer_handler)) < 0)
    VEO_ERROR("failed cmd %d", 1);
  if ((err = urpc_register_handler(up, URPC_CMD_CALL, &call_handler)) < 0)
    VEO_ERROR("failed cmd %d", 1);
  if ((err = urpc_register_handler(up, URPC_CMD_CALL_STKIN, &call_handler)) < 0)
    VEO_ERROR("failed cmd %d", 1);
  if ((err = urpc_register_handler(up, URPC_CMD_CALL_STKOUT, &call_handler)) < 0)
    VEO_ERROR("failed cmd %d", 1);
  if ((err = urpc_register_handler(up, URPC_CMD_CALL_STKINOUT, &call_handler)) < 0)
    VEO_ERROR("failed cmd %d", 1);
  if ((err = urpc_register_handler(up, URPC_CMD_ACS_PCIRCVSYC, &access_pcircvsyc_register_handler)) < 0)
    VEO_ERROR("failed cmd %d", 1);
}

__attribute__((constructor(10001)))
static void _veo_urpc_init_register(void)
{
  VEO_TRACE("registering VE URPC handlers");
  urpc_set_handler_init_hook(&veo_urpc_register_ve_handlers);
}
