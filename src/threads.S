#include "defs.h"

.zerofill __DATA,__bss,pool_wake,CACHE_LINE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,pool_sleepers,CACHE_LINE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,pool_job,CACHE_LINE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,pool_slots,MAX_THREADS * CACHE_LINE,CACHE_LINE_SHIFT
    .globl  _pool_prof
.zerofill __DATA,__bss,_pool_prof,CACHE_LINE,CACHE_LINE_SHIFT
.zerofill __DATA,__bss,pool_thread_ids,MAX_THREADS * 8,3

    .text

    .globl  _pool_init
    .p2align 4
_pool_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    load_address x20, pool_job
    sub     x8, x19, #1
    str     x8, [x20, #JOB_WORKERS]
    load_address x8, pool_wake
    mov     w9, #1
    str     w9, [x8]
    mov     w0, #QOS_USER_INTERACTIVE
    mov     w1, #0
    bl      _pthread_set_qos_class_self_np
    mov     x21, #1
Lpool_spawn:
    cmp     x21, x19
    b.hs    Lpool_spawned
    load_address x0, pool_thread_ids
    add     x0, x0, x21, lsl #3
    mov     x1, #0
    load_address x2, pool_worker
    mov     x3, x21
    bl      _pthread_create
    cbnz    w0, Lpool_init_return
    add     x21, x21, #1
    b       Lpool_spawn
Lpool_spawned:
    mov     w0, #0
Lpool_init_return:
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .p2align 4
pool_worker:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x24, x0
    mov     w0, #QOS_USER_INTERACTIVE
    mov     w1, #0
    bl      _pthread_set_qos_class_self_np
    load_address x19, pool_wake
    load_address x20, pool_slots
    add     x20, x20, x24, lsl #CACHE_LINE_SHIFT
    add     x20, x20, #SLOT_BUSY
    load_address x22, pool_sleepers
    mov     w21, #1
Lworker_idle:
    mov     x9, #POOL_SPIN_ITERS
Lworker_spin:
    ldar    w23, [x19]
    cmp     w23, w21
    b.eq    Lworker_pause
    tbz     w23, #0, Lworker_enter
Lworker_pause:
    yield
    subs    x9, x9, #1
    b.ne    Lworker_spin
    mov     w8, #1
    ldaddal w8, w9, [x22]
    dmb     ish
    mov     x0, x19
    mov     w1, w23
    mov     x2, #WAKE_WORD_SIZE
    mov     w3, #0
    bl      _os_sync_wait_on_address
    mov     w8, #-1
    ldaddal w8, w9, [x22]
    b       Lworker_idle
Lworker_enter:
    mov     w8, #1
    str     w8, [x20]
    dmb     ish
    ldar    w23, [x19]
    cmp     w23, w21
    b.eq    Lworker_leave
    tbnz    w23, #0, Lworker_leave
    mov     w21, w23
    mov     x0, x24
    bl      pool_run_chunks
Lworker_leave:
    stlr    wzr, [x20]
    b       Lworker_idle

    .p2align 4
pool_run_chunks:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    str     x27, [sp, #80]
    mov     x27, x0
    mov     x26, x0
    load_address x25, pool_job
    ldp     x19, x20, [x25, #JOB_FN]
    ldp     x21, x22, [x25, #JOB_TOTAL]
Lchunks_range:
    ldr     x9, [x25, #JOB_RANGE]
    madd    x24, x26, x9, x9
    cmp     x24, x21
    csel    x24, x24, x21, lo
    load_address x23, pool_slots
    add     x23, x23, x26, lsl #CACHE_LINE_SHIFT
Lchunk_claim:
    ldr     x1, [x23]
    cmp     x1, x24
    b.hs    Lchunks_next
    ldadd   x22, x1, [x23]
    cmp     x1, x24
    b.hs    Lchunks_next
    add     x2, x1, x22
    cmp     x2, x24
    csel    x2, x2, x24, lo
    mov     x0, x20
    blr     x19
    b       Lchunk_claim
Lchunks_next:
    ldr     x9, [x25, #JOB_WORKERS]
    cmp     x26, x9
    csinc   x26, xzr, x26, hs
    cmp     x26, x27
    b.ne    Lchunks_range
    ldr     x27, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .globl  _pool_run
    .p2align 4
_pool_run:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    load_address x19, pool_job
    ldr     x20, [x19, #JOB_WORKERS]
    add     x8, x20, #1
    add     x9, x2, x20
    udiv    x9, x9, x8
    add     x9, x9, x3
    sub     x9, x9, #1
    udiv    x9, x9, x3
    mul     x9, x9, x3
    lsr     x10, x9, #POOL_CHUNKS_PER_RANGE_SHIFT
    add     x10, x10, x3
    sub     x10, x10, #1
    udiv    x10, x10, x3
    mul     x10, x10, x3
    cmp     x10, x3
    csel    x10, x10, x3, hs
    mov     x11, #POOL_MAX_CHUNK
    cmp     x10, x11
    csel    x10, x10, x11, lo
    stp     x0, x1, [x19, #JOB_FN]
    stp     x2, x10, [x19, #JOB_TOTAL]
    str     x9, [x19, #JOB_RANGE]
    load_address x11, pool_slots
    mov     x12, #0
Lrun_reset_cursor:
    str     x12, [x11], #CACHE_LINE
    add     x12, x12, x9
    subs    x8, x8, #1
    b.ne    Lrun_reset_cursor
    cbz     x20, Lrun_own_share
    load_address x0, pool_wake
    mov     w8, #1
    ldaddal w8, w9, [x0]
    dmb     ish
    load_address x8, pool_sleepers
    ldr     w8, [x8]
    cbz     w8, Lrun_own_share
    mov     x1, #WAKE_WORD_SIZE
    mov     w2, #0
    bl      _os_sync_wake_by_address_all
Lrun_own_share:
    mov     x0, #0
    bl      pool_run_chunks
    cbz     x20, Lrun_return
    load_address x21, _pool_prof
    ldr     x22, [x21, #POOL_PROF_ON]
    cbz     x22, Lrun_close_gate
    mrs     x22, cntvct_el0
Lrun_close_gate:
    load_address x8, pool_wake
    mov     w9, #1
    ldaddal w9, w10, [x8]
    dmb     ish
    load_address x8, pool_slots
    add     x8, x8, #SLOT_BUSY
Lrun_next_worker:
    add     x8, x8, #CACHE_LINE
Lrun_wait_worker:
    ldar    w9, [x8]
    cbz     w9, Lrun_worker_idle
    yield
    b       Lrun_wait_worker
Lrun_worker_idle:
    subs    x20, x20, #1
    b.ne    Lrun_next_worker
    cbz     x22, Lrun_return
    mrs     x9, cntvct_el0
    sub     x9, x9, x22
    ldr     x10, [x21, #POOL_PROF_WAIT]
    add     x10, x10, x9
    str     x10, [x21, #POOL_PROF_WAIT]
Lrun_return:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
