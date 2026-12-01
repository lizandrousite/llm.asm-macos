#include "defs.h"

    .section __TEXT,__const
    .p2align 2
topp_full_eps:
    .float  TOPP_FULL_EPS

    .text

    .globl  _sample_top_p
    .p2align 4
_sample_top_p:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    str     d8, [sp, #40]
    mov     x19, x1
    mov     x20, x2
    mov     x21, x3
    fmov    s8, s1
    fmov    s2, #1.0
    fdiv    s2, s2, s0
    mov     x9, x1
    subs    x10, x2, #4
    b.lo    Lsample_scale_tail
Lsample_scale_quad:
    ldr     q3, [x0], #16
    fmul    v3.4s, v3.4s, v2.s[0]
    str     q3, [x9], #16
    subs    x10, x10, #4
    b.hs    Lsample_scale_quad
Lsample_scale_tail:
    adds    x10, x10, #4
    b.eq    Lsample_scaled
Lsample_scale_single:
    ldr     s3, [x0], #4
    fmul    s3, s3, s2
    str     s3, [x9], #4
    subs    x10, x10, #1
    b.ne    Lsample_scale_single
Lsample_scaled:
    mov     x0, x19
    mov     x1, x20
    bl      _softmax_f32
    ldr     x8, [x21]
    eor     x8, x8, x8, lsr #XORSHIFT_A
    eor     x8, x8, x8, lsl #XORSHIFT_B
    eor     x8, x8, x8, lsr #XORSHIFT_C
    str     x8, [x21]
    mov     x9, #XORSHIFT_MULT_W0
    movk    x9, #XORSHIFT_MULT_W1, lsl #16
    movk    x9, #XORSHIFT_MULT_W2, lsl #32
    movk    x9, #XORSHIFT_MULT_W3, lsl #48
    mul     x8, x8, x9
    lsr     x8, x8, #(64 - UNIFORM_BITS)
    ucvtf   s0, w8, #UNIFORM_BITS
    fmov    s1, #1.0
    fsub    s1, s1, s8
    load_address x9, topp_full_eps
    ldr     s2, [x9]
    fcmp    s1, s2
    b.le    Lsample_full
    ld1r    {v3.4s}, [x19]
    mov     x9, x19
    subs    x10, x20, #4
    b.lo    Lsample_max_tail
Lsample_max_quad:
    ldr     q4, [x9], #16
    fmax    v3.4s, v3.4s, v4.4s
    subs    x10, x10, #4
    b.hs    Lsample_max_quad
Lsample_max_tail:
    fmaxv   s3, v3.4s
    adds    x10, x10, #4
    b.eq    Lsample_max_done
Lsample_max_single:
    ldr     s4, [x9], #4
    fmax    s3, s3, s4
    subs    x10, x10, #1
    b.ne    Lsample_max_single
Lsample_max_done:
    fmul    s3, s3, s1
    movi    d2, #0
    mov     x9, #0
Lsample_sum:
    ldr     s4, [x19, x9, lsl #2]
    fcmp    s4, s3
    b.lt    Lsample_sum_next
    fadd    s2, s2, s4
Lsample_sum_next:
    add     x9, x9, #1
    cmp     x9, x20
    b.lo    Lsample_sum
    fmul    s0, s0, s2
    movi    d2, #0
    mov     x0, #0
    mov     x9, #0
Lsample_pick:
    ldr     s4, [x19, x0, lsl #2]
    fcmp    s4, s3
    b.lt    Lsample_pick_next
    mov     x9, x0
    fadd    s2, s2, s4
    fcmp    s2, s0
    b.ge    Lsample_return
Lsample_pick_next:
    add     x0, x0, #1
    cmp     x0, x20
    b.lo    Lsample_pick
    mov     x0, x9
    b       Lsample_return
Lsample_full:
    movi    d2, #0
    mov     x0, #0
Lsample_full_step:
    ldr     s4, [x19, x0, lsl #2]
    fadd    s2, s2, s4
    fcmp    s2, s0
    b.ge    Lsample_return
    add     x0, x0, #1
    cmp     x0, x20
    b.lo    Lsample_full_step
    sub     x0, x20, #1
Lsample_return:
    ldr     d8, [sp, #40]
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
