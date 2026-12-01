#include "defs.h"

#define ctx          x19
#define head         x20
#define head_end     x21
#define head_vec     x22
#define key_row      x23
#define value_row    x24
#define mix_index    x23
#define scores       x25
#define position     x26
#define head_dim     x27
#define head_bytes   x28
#define LAST_POS     96
#define FRAME        112

.macro score_row row, a0, a1, a2, a3
    ldp     q28, q29, [\row], #32
    ldp     q30, q31, [\row], #32
    fmla    v\a0\().4s, v24.4s, v28.4s
    fmla    v\a1\().4s, v25.4s, v29.4s
    fmla    v\a2\().4s, v26.4s, v30.4s
    fmla    v\a3\().4s, v27.4s, v31.4s
.endm

.macro score_fold a0, a1, a2, a3
    fadd    v\a0\().4s, v\a0\().4s, v\a1\().4s
    fadd    v\a2\().4s, v\a2\().4s, v\a3\().4s
    fadd    v\a0\().4s, v\a0\().4s, v\a2\().4s
.endm

.macro mix_row row, lane
    ldp     q4, q5, [\row], #32
    ldp     q6, q7, [\row], #32
    fmla    v0.4s, v4.4s, v20.s[\lane]
    fmla    v1.4s, v5.4s, v20.s[\lane]
    fmla    v2.4s, v6.4s, v20.s[\lane]
    fmla    v3.4s, v7.4s, v20.s[\lane]
.endm

    .text

    .globl  _attn_heads
    .p2align 4
_attn_heads:
    stp     x29, x30, [sp, #-FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     ctx, x0
    mov     head, x1
    mov     head_end, x2
    cmp     head, head_end
    b.hs    Lattn_done
    ldr     head_dim, [ctx, #CTX_HEAD_DIM]
    lsl     head_bytes, head_dim, #2
    ldr     x8, [ctx, #CTX_POS]
    ldr     x9, [ctx, #CTX_BLOCK_N]
    add     x8, x8, x9
    lsl     x8, x8, #2
    add     x8, x8, #15
    and     x8, x8, #-16
    sub     sp, sp, x8
    mov     scores, sp
Lattn_head:
    ldr     x9, [ctx, #CTX_BLOCK_N]
    udiv    x10, head, x9
    msub    x11, x10, x9, head
    ldr     x8, [ctx, #CTX_POS]
    add     x8, x8, x11
    str     x8, [x29, #LAST_POS]
    ldr     x12, [ctx, #CTX_Q_DIM]
    ldr     x13, [ctx, #CTX_KV_DIM]
    add     x13, x12, x13, lsl #1
    mul     x13, x13, x11
    ldr     x8, [ctx, #CTX_BUF_QKV]
    add     x8, x8, x13, lsl #2
    madd    head_vec, x10, head_bytes, x8
    ldr     x8, [ctx, #CTX_GROUP]
    udiv    x8, x10, x8
    ldr     x9, [ctx, #CTX_KV_HEAD_BYTES]
    mul     x8, x8, x9
    ldr     x9, [ctx, #CTX_LAYER_K]
    add     key_row, x9, x8
    ldr     x9, [ctx, #CTX_LAYER_V]
    add     value_row, x9, x8
    mov     position, #0
Lattn_score4:
    ldr     x8, [x29, #LAST_POS]
    add     x9, position, #3
    cmp     x9, x8
    b.hi    Lattn_score_rest
    .irp    reg, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23
    movi    v\reg\().16b, #0
    .endr
    mov     x12, head_vec
    mov     x13, key_row
    add     x14, x13, head_bytes
    add     x15, x14, head_bytes
    add     x16, x15, head_bytes
    mov     x17, head_dim
Lattn_score4_step:
    ldp     q24, q25, [x12], #32
    ldp     q26, q27, [x12], #32
    score_row x13, 0, 1, 2, 3
    score_row x14, 4, 5, 6, 7
    score_row x15, 16, 17, 18, 19
    score_row x16, 20, 21, 22, 23
    subs    x17, x17, #16
    b.hi    Lattn_score4_step
    score_fold 0, 1, 2, 3
    score_fold 4, 5, 6, 7
    score_fold 16, 17, 18, 19
    score_fold 20, 21, 22, 23
    faddp   v0.4s, v0.4s, v4.4s
    faddp   v16.4s, v16.4s, v20.4s
    ldr     s1, [ctx, #CTX_ATT_SCALE]
    faddp   v0.4s, v0.4s, v16.4s
    fmul    v0.4s, v0.4s, v1.s[0]
    add     x9, scores, position, lsl #2
    str     q0, [x9]
    mov     key_row, x16
    add     position, position, #4
    b       Lattn_score4
Lattn_score_rest:
    cmp     position, x8
    b.hi    Lattn_scored
Lattn_score:
    mov     x0, head_vec
    mov     x1, key_row
    mov     x2, head_dim
    bl      _dot_f32
    ldr     s1, [ctx, #CTX_ATT_SCALE]
    fmul    s0, s0, s1
    str     s0, [scores, position, lsl #2]
    add     key_row, key_row, head_bytes
    add     position, position, #1
    ldr     x8, [x29, #LAST_POS]
    cmp     position, x8
    b.ls    Lattn_score
Lattn_scored:
    mov     x0, scores
    mov     x1, position
    bl      _softmax_f32
    ldr     x9, [ctx, #CTX_BLOCK_N]
    udiv    x10, head, x9
    msub    x11, x10, x9, head
    ldr     x12, [ctx, #CTX_Q_DIM]
    mul     x12, x12, x11
    ldr     x8, [ctx, #CTX_BUF_ATT]
    add     x8, x8, x12, lsl #2
    madd    head_vec, x10, head_bytes, x8
    movi    v0.16b, #0
    mov     x8, head_vec
    mov     x9, head_dim
Lattn_clear:
    stp     q0, q0, [x8], #32
    subs    x9, x9, #8
    b.hi    Lattn_clear
    mov     mix_index, #0
Lattn_mix4:
    add     x8, mix_index, #4
    cmp     x8, position
    b.hi    Lattn_mix_rest
    add     x9, scores, mix_index, lsl #2
    ldr     q20, [x9]
    mov     x12, head_vec
    mov     x13, value_row
    add     x14, x13, head_bytes
    add     x15, x14, head_bytes
    add     x16, x15, head_bytes
    mov     x17, head_dim
Lattn_mix4_step:
    ldp     q0, q1, [x12]
    ldp     q2, q3, [x12, #32]
    mix_row x13, 0
    mix_row x14, 1
    mix_row x15, 2
    mix_row x16, 3
    stp     q0, q1, [x12], #32
    stp     q2, q3, [x12], #32
    subs    x17, x17, #16
    b.hi    Lattn_mix4_step
    mov     value_row, x16
    mov     mix_index, x8
    b       Lattn_mix4
Lattn_mix_rest:
    cmp     mix_index, position
    b.hs    Lattn_mixed
Lattn_mix:
    ldr     s0, [scores, mix_index, lsl #2]
    mov     x0, head_vec
    mov     x1, value_row
    mov     x2, head_dim
    bl      _saxpy_f32
    add     value_row, value_row, head_bytes
    add     mix_index, mix_index, #1
    cmp     mix_index, position
    b.lo    Lattn_mix
Lattn_mixed:
    add     head, head, #1
    cmp     head, head_end
    b.lo    Lattn_head
Lattn_done:
    mov     sp, x29
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #FRAME
    ret
