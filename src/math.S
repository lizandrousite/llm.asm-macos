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

    .globl  _softmax_f32
    .p2align 4
_softmax_f32:
    exp_load_table
    ld1r    {v5.4s}, [x0]
    mov     x9, x0
    subs    x10, x1, #4
    b.lo    Lsoftmax_max_tail
Lsoftmax_max_quad:
    ldr     q0, [x9], #16
    fmax    v5.4s, v5.4s, v0.4s
    subs    x10, x10, #4
    b.hs    Lsoftmax_max_quad
Lsoftmax_max_tail:
    fmaxv   s5, v5.4s
    adds    x10, x10, #4
    b.eq    Lsoftmax_max_done
Lsoftmax_max_single:
    ldr     s0, [x9], #4
    fmax    s5, s5, s0
    subs    x10, x10, #1
    b.ne    Lsoftmax_max_single
Lsoftmax_max_done:
    dup     v5.4s, v5.s[0]
    movi    v6.16b, #0
    mov     x9, x0
    subs    x10, x1, #4
    b.lo    Lsoftmax_exp_tail
Lsoftmax_exp_quad:
    ldr     q0, [x9]
    fsub    v0.4s, v0.4s, v5.4s
    exp_v0
    str     q0, [x9], #16
    fadd    v6.4s, v6.4s, v0.4s
    subs    x10, x10, #4
    b.hs    Lsoftmax_exp_quad
Lsoftmax_exp_tail:
    faddp   v6.4s, v6.4s, v6.4s
    faddp   s6, v6.2s
    adds    x10, x10, #4
    b.eq    Lsoftmax_exp_done
Lsoftmax_exp_single:
    ldr     s0, [x9]
    fsub    v0.4s, v0.4s, v5.4s
    exp_v0
    str     s0, [x9], #4
    fadd    s6, s6, s0
    subs    x10, x10, #1
    b.ne    Lsoftmax_exp_single
Lsoftmax_exp_done:
    fmov    s7, #1.0
    fdiv    s6, s7, s6
    dup     v6.4s, v6.s[0]
    subs    x1, x1, #4
    b.lo    Lsoftmax_scale_tail
Lsoftmax_scale_quad:
    ldr     q0, [x0]
    fmul    v0.4s, v0.4s, v6.4s
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.hs    Lsoftmax_scale_quad
Lsoftmax_scale_tail:
    adds    x1, x1, #4
    b.eq    Lsoftmax_done
Lsoftmax_scale_single:
    ldr     s0, [x0]
    fmul    s0, s0, s6
    str     s0, [x0], #4
    subs    x1, x1, #1
    b.ne    Lsoftmax_scale_single
Lsoftmax_done:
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

    .globl  _rope_apply_f32
    .p2align 4
_rope_apply_f32:
    cbz     x3, Lrope_done
    lsl     x9, x4, #1
    cbz     x9, Lrope_done
Lrope_head:
    add     x10, x0, x9
    mov     x11, x1
    mov     x12, x2
    mov     x13, x9
Lrope_quad:
    ldr     q0, [x0]
    ldr     q1, [x10]
    ldr     q2, [x11], #16
    ldr     q3, [x12], #16
    fmul    v4.4s, v0.4s, v2.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x0], #16
    str     q5, [x10], #16
    subs    x13, x13, #16
    b.hi    Lrope_quad
    mov     x0, x10
    subs    x3, x3, #1
    b.ne    Lrope_head
Lrope_done:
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
