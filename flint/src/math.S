#include "defs.h"

#define exp_reduce   v16
#define exp_lo       v17
#define exp_hi       v18
#define exp_c6       v19
#define exp_c5       v20
#define exp_c4       v21
#define exp_c3       v22
#define exp_c2       v23
#define exp_one      v24

.macro exp_load_table
    adrp    x9, exp_table@PAGE
    add     x9, x9, exp_table@PAGEOFF
    ldr     q16, [x9], #16
    ld1r    {v17.4s}, [x9], #4
    ld1r    {v18.4s}, [x9], #4
    ld1r    {v19.4s}, [x9], #4
    ld1r    {v20.4s}, [x9], #4
    ld1r    {v21.4s}, [x9], #4
    ld1r    {v22.4s}, [x9], #4
    ld1r    {v23.4s}, [x9], #4
    ld1r    {v24.4s}, [x9]
.endm

.macro exp_v0
    fcmge   v3.4s, v0.4s, exp_lo.4s
    fmax    v0.4s, v0.4s, exp_lo.4s
    fmin    v0.4s, v0.4s, exp_hi.4s
    fmul    v1.4s, v0.4s, exp_reduce.s[0]
    frintn  v1.4s, v1.4s
    fcvtzs  v2.4s, v1.4s
    fmls    v0.4s, v1.4s, exp_reduce.s[1]
    fmls    v0.4s, v1.4s, exp_reduce.s[2]
    mov     v1.16b, exp_c5.16b
    fmla    v1.4s, exp_c6.4s, v0.4s
    mov     v4.16b, exp_c4.16b
    fmla    v4.4s, v1.4s, v0.4s
    mov     v1.16b, exp_c3.16b
    fmla    v1.4s, v4.4s, v0.4s
    mov     v4.16b, exp_c2.16b
    fmla    v4.4s, v1.4s, v0.4s
    mov     v1.16b, exp_one.16b
    fmla    v1.4s, v4.4s, v0.4s
    mov     v4.16b, exp_one.16b
    fmla    v4.4s, v1.4s, v0.4s
    shl     v2.4s, v2.4s, #23
    add     v2.4s, v2.4s, exp_one.4s
    fmul    v0.4s, v4.4s, v2.4s
    and     v0.16b, v0.16b, v3.16b
.endm

    .section __TEXT,__const
    .p2align 4
exp_table:
    .float  1.4426950408889634, 0.693359375, -0.000212194440, 0.0
    .float  EXP_LO, EXP_HI
    .float  0.0013888889225199819, 0.008333333767950535, 0.0416666679084301
    .float  0.1666666716337204, 0.5, 1.0

    .text

    .globl  _exp_f32
    .p2align 4
_exp_f32:
    exp_load_table
    subs    x1, x1, #4
    b.lo    Lexp_tail
Lexp_quad:
    ldr     q0, [x0]
    exp_v0
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.hs    Lexp_quad
Lexp_tail:
    adds    x1, x1, #4
    b.eq    Lexp_done
Lexp_single:
    ldr     s0, [x0]
    exp_v0
    str     s0, [x0], #4
    subs    x1, x1, #1
    b.ne    Lexp_single
Lexp_done:
    ret

    .globl  _silu_mul_f32
    .p2align 4
_silu_mul_f32:
    cbz     x2, Lsilu_done
    exp_load_table
Lsilu_quad:
    ldr     q5, [x0]
    ldr     q6, [x1], #16
    fabs    v0.4s, v5.4s
    fneg    v0.4s, v0.4s
    exp_v0
    fcmlt   v7.4s, v5.4s, #0.0
    fadd    v1.4s, v0.4s, exp_one.4s
    bsl     v7.16b, v0.16b, exp_one.16b
    fmul    v7.4s, v7.4s, v5.4s
    fdiv    v7.4s, v7.4s, v1.4s
    fmul    v7.4s, v7.4s, v6.4s
    str     q7, [x0], #16
    subs    x2, x2, #4
    b.hi    Lsilu_quad
Lsilu_done:
    ret

    .globl  _rmsnorm_f32
    .p2align 4
_rmsnorm_f32:
    cbz     x3, Lrmsnorm_done
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    movi    v4.16b, #0
    mov     x9, x1
    mov     x10, x3
Lrmsnorm_square:
    ldp     q5, q6, [x9], #32
    ldp     q7, q16, [x9], #32
    fmla    v1.4s, v5.4s, v5.4s
    fmla    v2.4s, v6.4s, v6.4s
    fmla    v3.4s, v7.4s, v7.4s
    fmla    v4.4s, v16.4s, v16.4s
    subs    x10, x10, #16
    b.hi    Lrmsnorm_square
    fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v1.4s, v1.4s, v3.4s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1
Lrmsnorm_scale:
    ldp     q5, q6, [x1], #32
    ldp     q7, q16, [x2], #32
    fmul    v5.4s, v5.4s, v1.s[0]
    fmul    v6.4s, v6.4s, v1.s[0]
    fmul    v5.4s, v5.4s, v7.4s
    fmul    v6.4s, v6.4s, v16.4s
    stp     q5, q6, [x0], #32
    subs    x3, x3, #8
    b.hi    Lrmsnorm_scale
Lrmsnorm_done:
    ret

    .globl  _vec_add_f32
    .p2align 4
_vec_add_f32:
    cbz     x2, Lvec_add_done
Lvec_add_step:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    subs    x2, x2, #16
    b.hi    Lvec_add_step
Lvec_add_done:
    ret

    .globl  _saxpy_f32
    .p2align 4
_saxpy_f32:
    cbz     x2, Lsaxpy_done
Lsaxpy_step:
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    ldp     q5, q6, [x1], #32
    ldp     q7, q16, [x1], #32
    fmla    v1.4s, v5.4s, v0.s[0]
    fmla    v2.4s, v6.4s, v0.s[0]
    fmla    v3.4s, v7.4s, v0.s[0]
    fmla    v4.4s, v16.4s, v0.s[0]
    stp     q1, q2, [x0], #32
    stp     q3, q4, [x0], #32
    subs    x2, x2, #16
    b.hi    Lsaxpy_step
Lsaxpy_done:
    ret

.macro sigmoid_v5
    fabs    v0.4s, v5.4s
    fneg    v0.4s, v0.4s
    exp_v0
    fadd    v1.4s, v0.4s, exp_one.4s
    fcmlt   v7.4s, v5.4s, #0.0
    bsl     v7.16b, v0.16b, exp_one.16b
    fdiv    v7.4s, v7.4s, v1.4s
.endm

    .globl  _sigmoid_f32
    .p2align 4
_sigmoid_f32:
    exp_load_table
    subs    x1, x1, #4
    b.lo    Lsigmoid_tail
Lsigmoid_quad:
    ldr     q5, [x0]
    sigmoid_v5
    str     q7, [x0], #16
    subs    x1, x1, #4
    b.hs    Lsigmoid_quad
Lsigmoid_tail:
    adds    x1, x1, #4
    b.eq    Lsigmoid_done
Lsigmoid_single:
    ldr     s5, [x0]
    sigmoid_v5
    str     s7, [x0], #4
    subs    x1, x1, #1
    b.ne    Lsigmoid_single
Lsigmoid_done:
    ret

    .globl  _rope_half_f32
    .p2align 4
_rope_half_f32:
    add     x10, x0, #(ROPE_HALF * 4)
    mov     x13, #(ROPE_HALF / 4)
Lrope_half_quad:
    ldr     q0, [x0]
    ldr     q1, [x10]
    ldr     q2, [x1], #16
    ldr     q3, [x2], #16
    fmul    v4.4s, v0.4s, v2.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x0], #16
    str     q5, [x10], #16
    subs    x13, x13, #1
    b.ne    Lrope_half_quad
    ret

    .globl  _sumexp_f32
    .p2align 4
_sumexp_f32:
    exp_load_table
    dup     v5.4s, v0.s[0]
    dup     v6.4s, v1.s[0]
    movi    v7.16b, #0
    movi    v25.16b, #0
    subs    x1, x1, #4
    b.lo    Lsumexp_tail
Lsumexp_quad:
    ldr     q0, [x0], #16
    fsub    v0.4s, v0.4s, v5.4s
    fmul    v0.4s, v0.4s, v6.4s
    exp_v0
    fadd    v7.4s, v7.4s, v0.4s
    subs    x1, x1, #4
    b.hs    Lsumexp_quad
Lsumexp_tail:
    adds    x1, x1, #4
    b.eq    Lsumexp_done
Lsumexp_single:
    ldr     s0, [x0], #4
    fsub    v0.4s, v0.4s, v5.4s
    fmul    v0.4s, v0.4s, v6.4s
    exp_v0
    fadd    s25, s25, s0
    subs    x1, x1, #1
    b.ne    Lsumexp_single
Lsumexp_done:
    faddp   v7.4s, v7.4s, v7.4s
    faddp   s7, v7.2s
    fadd    s0, s7, s25
    ret

    .globl  _topk_f32
    .p2align 4
_topk_f32:
    mov     x9, #0
    mov     x10, #0
    cbz     x2, Ltopk_done
    cbz     x1, Ltopk_done
    movz    w11, #0xff80, lsl #16
    fmov    s1, w11
    sub     x12, x2, #1
Ltopk_loop:
    ldr     s0, [x0, x10, lsl #2]
    fcmp    s0, s0
    b.vs    Ltopk_next
    cbz     x5, Ltopk_keep
    fcmp    s0, s1
    b.eq    Ltopk_next
Ltopk_keep:
    cmp     x9, x2
    b.lo    Ltopk_append
    ldr     s2, [x3, x12, lsl #2]
    fcmp    s0, s2
    b.le    Ltopk_next
    mov     x13, x12
    b       Ltopk_shift
Ltopk_append:
    mov     x13, x9
    add     x9, x9, #1
Ltopk_shift:
    cbz     x13, Ltopk_place
    sub     x14, x13, #1
    ldr     s2, [x3, x14, lsl #2]
    fcmp    s0, s2
    b.le    Ltopk_place
    str     s2, [x3, x13, lsl #2]
    ldr     w15, [x4, x14, lsl #2]
    str     w15, [x4, x13, lsl #2]
    mov     x13, x14
    b       Ltopk_shift
Ltopk_place:
    str     s0, [x3, x13, lsl #2]
    str     w10, [x4, x13, lsl #2]
Ltopk_next:
    add     x10, x10, #1
    cmp     x10, x1
    b.lo    Ltopk_loop
Ltopk_done:
    mov     x0, x9
    ret

    .globl  _top6
    .p2align 4
_top6:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x1, #N_EXPERTS
    mov     x2, #TOP_EXPERTS
    add     x3, sp, #40
    mov     x4, x20
    mov     x5, #0
    bl      _topk_f32
    movi    d0, #0
    mov     x9, #0
Ltop6_sum:
    add     x10, sp, #40
    ldr     s1, [x10, x9, lsl #2]
    fadd    s0, s0, s1
    add     x9, x9, #1
    cmp     x9, #TOP_EXPERTS
    b.lo    Ltop6_sum
    mov     x9, #1
Ltop6_outer:
    ldr     w10, [x20, x9, lsl #2]
    mov     x11, x9
Ltop6_inner:
    cbz     x11, Ltop6_insert
    sub     x12, x11, #1
    ldr     w13, [x20, x12, lsl #2]
    cmp     w13, w10
    b.le    Ltop6_insert
    str     w13, [x20, x11, lsl #2]
    mov     x11, x12
    b       Ltop6_inner
Ltop6_insert:
    str     w10, [x20, x11, lsl #2]
    add     x9, x9, #1
    cmp     x9, #TOP_EXPERTS
    b.lo    Ltop6_outer
    mov     x9, #0
Ltop6_weight:
    ldrsw   x10, [x20, x9, lsl #2]
    ldr     s1, [x19, x10, lsl #2]
    fdiv    s1, s1, s0
    str     s1, [x21, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, #TOP_EXPERTS
    b.lo    Ltop6_weight
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
