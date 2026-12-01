#include "defs.h"

#define scale_off    x0
#define xq_base      x1
#define xs_base      x2
#define out_cur      x3
#define pass_row     x4
#define rows_left    x5
#define row_len      x6
#define row_stride   x7
#define row_a        x8
#define row_b        x9
#define xq_main_end  x10
#define pass_stride  x11
#define tail_blocks  x12
#define main_len     x13
#define tail_left    x14
#define xq_cur       x16
#define xs_cur       x17

.macro dot_block offset, acc_a, acc_b
    ldp     q0, q1, [xq_cur, #\offset]
    ldp     q2, q3, [row_a, #\offset]
    movi    v\acc_a\().16b, #0
    sdot    v\acc_a\().4s, v2.16b, v0.16b
    sdot    v\acc_a\().4s, v3.16b, v1.16b
    ldp     q2, q3, [row_b, #\offset]
    movi    v\acc_b\().16b, #0
    sdot    v\acc_b\().4s, v2.16b, v0.16b
    sdot    v\acc_b\().4s, v3.16b, v1.16b
.endm

.macro fold_step row, b0, b1, b2, b3, sum
    addp    v\b0\().4s, v\b0\().4s, v\b1\().4s
    addp    v\b2\().4s, v\b2\().4s, v\b3\().4s
    ldr     d2, [\row, scale_off]
    addp    v\b0\().4s, v\b0\().4s, v\b2\().4s
    fcvtl   v2.4s, v2.4h
    scvtf   v\b0\().4s, v\b0\().4s
    fmul    v2.4s, v2.4s, v1.4s
    fmla    v\sum\().4s, v\b0\().4s, v2.4s
.endm

    .text
    .arch_extension i8mm

    .globl  _matmul_q8_rows
    .p2align 4
_matmul_q8_rows:
    subs    rows_left, x5, x4
    b.ls    Lmatmul_done
    add     out_cur, out_cur, x4, lsl #2
    add     row_stride, row_len, row_len, lsr #Q8_SCALE_SHIFT
    madd    pass_row, x4, row_stride, x0
    lsl     pass_stride, row_stride, #1
    and     main_len, row_len, #-MATMUL_STEP
    ubfx    tail_blocks, row_len, #Q8_BLOCK_SHIFT, #2
Lmatmul_pass:
    add     row_b, pass_row, row_stride
    cmp     rows_left, #2
    mov     row_a, pass_row
    csel    row_b, row_b, pass_row, hs
    movi    v4.16b, #0
    movi    v5.16b, #0
    mov     xq_cur, xq_base
    mov     xs_cur, xs_base
    mov     scale_off, row_len
    add     xq_main_end, xq_base, main_len
    cbz     main_len, Lmatmul_main_done
    .p2align 4
Lmatmul_step:
    dot_block 0, 16, 20
    dot_block 32, 17, 21
    dot_block 64, 18, 22
    dot_block 96, 19, 23
    prfm    pldl1keep, [row_a, pass_stride]
    prfm    pldl1keep, [row_b, pass_stride]
    ldr     q1, [xs_cur], #16
    fold_step row_a, 16, 17, 18, 19, 4
    fold_step row_b, 20, 21, 22, 23, 5
    add     row_a, row_a, #MATMUL_STEP
    add     row_b, row_b, #MATMUL_STEP
    add     xq_cur, xq_cur, #MATMUL_STEP
    sub     scale_off, scale_off, #(MATMUL_STEP - 8)
    cmp     xq_cur, xq_main_end
    b.lo    Lmatmul_step
Lmatmul_main_done:
    faddp   v4.4s, v4.4s, v5.4s
    faddp   v4.4s, v4.4s, v4.4s
    mov     tail_left, tail_blocks
    cbz     tail_left, Lmatmul_store
Lmatmul_tail:
    ldp     q0, q1, [xq_cur], #Q8_BLOCK
    ldp     q2, q3, [row_a]
    movi    v16.16b, #0
    sdot    v16.4s, v2.16b, v0.16b
    sdot    v16.4s, v3.16b, v1.16b
    ldp     q2, q3, [row_b]
    movi    v20.16b, #0
    sdot    v20.4s, v2.16b, v0.16b
    sdot    v20.4s, v3.16b, v1.16b
    ldr     h2, [row_a, scale_off]
    ldr     h3, [row_b, scale_off]
    addp    v16.4s, v16.4s, v20.4s
    mov     v2.h[1], v3.h[0]
    ld1r    {v1.2s}, [xs_cur], #4
    addp    v16.4s, v16.4s, v16.4s
    fcvtl   v2.4s, v2.4h
    scvtf   v16.2s, v16.2s
    fmul    v2.2s, v2.2s, v1.2s
    fmla    v4.2s, v16.2s, v2.2s
    add     row_a, row_a, #Q8_BLOCK
    add     row_b, row_b, #Q8_BLOCK
    sub     scale_off, scale_off, #(Q8_BLOCK - 2)
    subs    tail_left, tail_left, #1
    b.ne    Lmatmul_tail
Lmatmul_store:
    str     s4, [out_cur], #4
    cmp     rows_left, #2
    b.lo    Lmatmul_done
    st1     {v4.s}[1], [out_cur], #4
    add     pass_row, pass_row, pass_stride
    subs    rows_left, rows_left, #2
    b.ne    Lmatmul_pass
Lmatmul_done:
    ret

.macro tok_pair sum
    ldp     q6, q7, [x16], #32
    movi    v5.16b, #0
    smmla   v5.4s, v0.16b, v6.16b
    smmla   v5.4s, v1.16b, v7.16b
    ldp     q6, q7, [x16], #32
    smmla   v5.4s, v2.16b, v6.16b
    smmla   v5.4s, v3.16b, v7.16b
    ldr     q6, [x17], #16
    scvtf   v5.4s, v5.4s
    fmul    v6.4s, v6.4s, v4.4s
    fmla    v\sum\().4s, v5.4s, v6.4s
.endm

.macro tok_block offset, sums:vararg
    ldp     q4, q5, [x12, #\offset]
    ldp     q6, q7, [x13, #\offset]
    zip1    v0.2d, v4.2d, v6.2d
    zip2    v1.2d, v4.2d, v6.2d
    zip1    v2.2d, v5.2d, v7.2d
    zip2    v3.2d, v5.2d, v7.2d
    ld1r    {v4.4h}, [x14], #2
    ld1r    {v5.4h}, [x15], #2
    ins     v4.s[1], v5.s[0]
    fcvtl   v4.4s, v4.4h
    .irp    sum, \sums
    tok_pair \sum
    .endr
.endm

.macro tok_row_setup
    add     x13, x9, x8
    cmp     x10, #2
    csel    x13, x13, x9, hs
    mov     x12, x9
    add     x9, x9, x5
    mov     x14, x9
    add     x15, x13, x5
    mov     x16, x1
    mov     x17, x2
.endm

.macro tok_step_end label
    add     x12, x12, #MATMUL_STEP
    add     x13, x13, #MATMUL_STEP
    cmp     x12, x9
    b.lo    \label
.endm

.macro tok_fold s0, s1, s2, s3
    fadd    v\s0\().4s, v\s0\().4s, v\s1\().4s
    fadd    v\s2\().4s, v\s2\().4s, v\s3\().4s
    fadd    v\s0\().4s, v\s0\().4s, v\s2\().4s
.endm

.macro tok_store_pair width, sum
    uzp1    v4.4s, v\sum\().4s, v\sum\().4s
    uzp2    v5.4s, v\sum\().4s, v\sum\().4s
    str     \width\()4, [x12]
    str     \width\()5, [x12, x7]
    add     x12, x12, x7, lsl #1
.endm

.macro tok_store width, sums:vararg
    mov     x12, x11
    .irp    sum, \sums
    tok_store_pair \width, \sum
    .endr
.endm

.macro tok_row_end label
    add     x11, x11, #8
    add     x9, x14, x8
    subs    x10, x10, #2
    b.hi    \label
.endm

    .globl  _matmul_q8_tokens
    .p2align 4
_matmul_q8_tokens:
    cbz     x4, Ltok_done
    add     x8, x5, x5, lsr #Q8_SCALE_SHIFT
Ltok_group:
    mov     x9, x0
    mov     x10, x4
    mov     x11, x3
    cmp     x6, #GROUP_PAIRS
    b.lo    Ltok_single
Ltok_row4:
    tok_row_setup
    .irp    reg, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    movi    v\reg\().16b, #0
    .endr
    .p2align 4
Ltok_step4:
    tok_block 0, 16, 20, 24, 28
    tok_block 32, 17, 21, 25, 29
    tok_block 64, 18, 22, 26, 30
    tok_block 96, 19, 23, 27, 31
    tok_step_end Ltok_step4
    tok_fold 16, 17, 18, 19
    tok_fold 20, 21, 22, 23
    tok_fold 24, 25, 26, 27
    tok_fold 28, 29, 30, 31
    cmp     x10, #2
    b.lo    Ltok_last4
    tok_store d, 16, 20, 24, 28
    tok_row_end Ltok_row4
    b       Ltok_next4
Ltok_last4:
    tok_store s, 16, 20, 24, 28
Ltok_next4:
    add     x1, x1, x5, lsl #3
    add     x2, x2, x5, lsl #1
    add     x3, x3, x7, lsl #3
    sub     x6, x6, #GROUP_PAIRS
    b       Ltok_group
Ltok_single:
    cbz     x6, Ltok_done
Ltok_row1:
    tok_row_setup
    .irp    reg, 16, 17, 18, 19
    movi    v\reg\().16b, #0
    .endr
    .p2align 4
Ltok_step1:
    tok_block 0, 16
    tok_block 32, 17
    tok_block 64, 18
    tok_block 96, 19
    tok_step_end Ltok_step1
    tok_fold 16, 17, 18, 19
    cmp     x10, #2
    b.lo    Ltok_last1
    tok_store d, 16
    tok_row_end Ltok_row1
    b       Ltok_next1
Ltok_last1:
    tok_store s, 16
Ltok_next1:
    add     x1, x1, x5, lsl #1
    add     x2, x2, x5, lsr #1
    add     x3, x3, x7, lsl #1
    sub     x6, x6, #1
    b       Ltok_group
Ltok_done:
    ret

    .globl  _pack_q8_pairs
    .p2align 4
_pack_q8_pairs:
    and     x7, x7, #-GROUP_PAIRS
Lpack_pair:
    cmp     x5, x6
    b.hs    Lpack_done
    and     x8, x5, #(GROUP_PAIRS - 1)
    mov     x9, #GROUP_PAIRS
    cmp     x5, x7
    csel    x8, x8, xzr, lo
    csinc   x9, x9, xzr, lo
    sub     x10, x5, x8
    mul     x10, x10, x4
    add     x11, x2, x10, lsl #1
    add     x11, x11, x8, lsl #6
    add     x12, x3, x10, lsr #1
    add     x12, x12, x8, lsl #4
    lsl     x13, x9, #6
    lsl     x14, x9, #4
    mul     x10, x5, x4
    add     x15, x0, x10, lsl #1
    add     x16, x15, x4
    add     x17, x1, x10, lsr #2
    add     x10, x17, x4, lsr #3
    lsr     x8, x4, #Q8_BLOCK_SHIFT
Lpack_block:
    ldp     q0, q1, [x15], #32
    ldp     q2, q3, [x16], #32
    zip1    v4.2d, v0.2d, v2.2d
    zip2    v5.2d, v0.2d, v2.2d
    zip1    v6.2d, v1.2d, v3.2d
    zip2    v7.2d, v1.2d, v3.2d
    stp     q4, q5, [x11]
    stp     q6, q7, [x11, #32]
    add     x11, x11, x13
    ldr     s0, [x17], #4
    ldr     s1, [x10], #4
    ins     v0.s[1], v1.s[0]
    dup     v0.2d, v0.d[0]
    str     q0, [x12]
    add     x12, x12, x14
    subs    x8, x8, #1
    b.ne    Lpack_block
    add     x5, x5, #1
    b       Lpack_pair
Lpack_done:
    ret

    .globl  _quantize_x_q8
    .p2align 4
_quantize_x_q8:
    lsr     x3, x3, #Q8_BLOCK_SHIFT
    cbz     x3, Lquantize_done
    mov     w9, #Q8_MAX
    scvtf   s16, w9
    movi    d17, #0
Lquantize_block:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    add     x0, x0, #(Q8_BLOCK * 4)
    fabs    v18.4s, v0.4s
    fabs    v19.4s, v1.4s
    fabs    v20.4s, v2.4s
    fabs    v21.4s, v3.4s
    fabs    v22.4s, v4.4s
    fabs    v23.4s, v5.4s
    fabs    v24.4s, v6.4s
    fabs    v25.4s, v7.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v24.4s, v24.4s, v25.4s
    fmax    v18.4s, v18.4s, v20.4s
    fmax    v22.4s, v22.4s, v24.4s
    fmax    v18.4s, v18.4s, v22.4s
    fmaxv   s18, v18.4s
    fdiv    s19, s18, s16
    fdiv    s20, s16, s18
    fcmp    s18, #0.0
    str     s19, [x2], #4
    fcsel   s20, s20, s17, gt
    .irp    reg, 0, 1, 2, 3, 4, 5, 6, 7
    fmul    v\reg\().4s, v\reg\().4s, v20.s[0]
    .endr
    .irp    reg, 0, 1, 2, 3, 4, 5, 6, 7
    fcvtns  v\reg\().4s, v\reg\().4s
    .endr
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h
    stp     q0, q4, [x1], #Q8_BLOCK
    subs    x3, x3, #1
    b.ne    Lquantize_block
Lquantize_done:
    ret

    .globl  _dequant_row_q8
    .p2align 4
_dequant_row_q8:
    add     x9, x0, x2
    lsr     x2, x2, #Q8_BLOCK_SHIFT
    cbz     x2, Ldequant_done
Ldequant_block:
    ldp     q0, q1, [x0], #Q8_BLOCK
    ldr     h16, [x9], #2
    fcvt    s16, h16
    sxtl    v2.8h, v0.8b
    sxtl2   v3.8h, v0.16b
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    sxtl    v17.4s, v2.4h
    sxtl2   v18.4s, v2.8h
    sxtl    v19.4s, v3.4h
    sxtl2   v20.4s, v3.8h
    sxtl    v21.4s, v4.4h
    sxtl2   v22.4s, v4.8h
    sxtl    v23.4s, v5.4h
    sxtl2   v24.4s, v5.8h
    .irp    reg, 17, 18, 19, 20, 21, 22, 23, 24
    scvtf   v\reg\().4s, v\reg\().4s
    .endr
    .irp    reg, 17, 18, 19, 20, 21, 22, 23, 24
    fmul    v\reg\().4s, v\reg\().4s, v16.s[0]
    .endr
    stp     q17, q18, [x1]
    stp     q19, q20, [x1, #32]
    stp     q21, q22, [x1, #64]
    stp     q23, q24, [x1, #96]
    add     x1, x1, #(Q8_BLOCK * 4)
    subs    x2, x2, #1
    b.ne    Ldequant_block
Ldequant_done:
    ret

    .globl  _dot_f32
    .p2align 4
_dot_f32:
    movi    v0.16b, #0
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    cbz     x2, Ldot_reduce
Ldot_step:
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    subs    x2, x2, #16
    b.hi    Ldot_step
Ldot_reduce:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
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
