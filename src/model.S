#include "defs.h"

#define ctx          x19

    .globl  _g_ctx
.zerofill __DATA,__bss,_g_ctx,CTX_SIZE,CACHE_LINE_SHIFT

    .section __TEXT,__cstring
error_open:
    .asciz  "cannot open or map the model file"
error_format:
    .asciz  "the model is not an .asmbin v2 file with fp16 scales, or its size differs from the header"
error_shape:
    .asciz  "unsupported model shape"
error_memory:
    .asciz  "cannot allocate the work memory"

.macro arena_slot offset, size
    str     x24, [ctx, #\offset]
    add     x24, x24, \size
    add     x24, x24, #(ARENA_ALIGN - 1)
    and     x24, x24, #-ARENA_ALIGN
.endm

.macro ctx_from_header32 header_offset, ctx_offset, reg
    ldr     w\reg, [x23, #\header_offset]
    str     x\reg, [ctx, #\ctx_offset]
.endm

.macro ctx_from_file_offset header_offset, ctx_offset
    ldr     x8, [x23, #\header_offset]
    add     x8, x23, x8
    str     x8, [ctx, #\ctx_offset]
.endm

    .text

    .globl  _model_load
    .p2align 4
_model_load:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     d8, d9, [sp, #64]
    mov     x22, x1
    load_address ctx, _g_ctx
    mov     w1, #SYS_O_RDONLY
    bl      _open
    tbnz    w0, #31, Lload_error_open
    mov     w20, w0
    mov     x1, #0
    mov     w2, #SYS_SEEK_END
    bl      _lseek
    mov     x21, x0
    cmp     x21, #HDR_SIZE
    b.lt    Lload_error_short
    mov     x0, #0
    mov     x1, x21
    mov     w2, #SYS_PROT_READ
    mov     w3, #SYS_MAP_PRIVATE
    mov     w4, w20
    mov     x5, #0
    bl      _mmap
    mov     x23, x0
    mov     w0, w20
    bl      _close
    cmn     x23, #1
    b.eq    Lload_error_open

    ldr     w8, [x23]
    mov     w9, #ASMBIN_MAGIC_LO
    movk    w9, #ASMBIN_MAGIC_HI, lsl #16
    cmp     w8, w9
    b.ne    Lload_error_format
    ldr     w8, [x23, #HDR_VERSION]
    cmp     w8, #ASMBIN_VERSION
    b.ne    Lload_error_format
    ldr     w8, [x23, #HDR_FLAGS]
    tbz     w8, #FLAG_FP16_SCALES_BIT, Lload_error_format
    ldr     x8, [x23, #HDR_FILE_SIZE]
    cmp     x8, x21
    b.ne    Lload_error_format

    str     x23, [ctx, #CTX_BASE]
    ctx_from_header32 HDR_DIM, CTX_DIM, 0
    ctx_from_header32 HDR_HIDDEN, CTX_HIDDEN, 1
    ctx_from_header32 HDR_N_LAYERS, CTX_N_LAYERS, 2
    ctx_from_header32 HDR_N_HEADS, CTX_N_HEADS, 3
    ctx_from_header32 HDR_N_KV_HEADS, CTX_N_KV_HEADS, 4
    ctx_from_header32 HDR_HEAD_DIM, CTX_HEAD_DIM, 5
    ctx_from_header32 HDR_VOCAB, CTX_VOCAB, 6
    ctx_from_header32 HDR_EOS_1, CTX_EOS_1, 8
    ctx_from_header32 HDR_EOS_2, CTX_EOS_2, 8
    ctx_from_header32 HDR_HT_MASK, CTX_HT_MASK, 8
    ldr     w7, [x23, #HDR_MAX_SEQ]
    cmp     x22, x7
    csel    x7, x22, x7, lo
    str     x7, [ctx, #CTX_SEQ]
    mul     x10, x3, x5
    mul     x11, x4, x5
    str     x10, [ctx, #CTX_Q_DIM]
    str     x11, [ctx, #CTX_KV_DIM]

    orr     x8, x0, x1
    orr     x8, x8, x5
    tst     x8, #(MATMUL_STEP - 1)
    b.ne    Lload_error_shape
    cbz     x0, Lload_error_shape
    cbz     x1, Lload_error_shape
    cbz     x2, Lload_error_shape
    cbz     x4, Lload_error_shape
    cbz     x5, Lload_error_shape
    cbz     x6, Lload_error_shape
    cbz     x7, Lload_error_shape
    udiv    x8, x3, x4
    msub    x9, x8, x4, x3
    cbnz    x9, Lload_error_shape
    cbz     x8, Lload_error_shape
    str     x8, [ctx, #CTX_GROUP]

    ldr     s0, [x23, #HDR_RMS_EPS]
    str     s0, [ctx, #CTX_RMS_EPS]
    ucvtf   s0, x5
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    str     s0, [ctx, #CTX_ATT_SCALE]

    ldr     x8, [x23, #HDR_OFF_TOKENIZER]
    add     x8, x23, x8
    ldp     x12, x13, [x8, #TOKHDR_BYTE_TO_TOK]
    add     x12, x8, x12
    add     x13, x8, x13
    str     x12, [ctx, #CTX_BYTE_TO_TOK]
    str     x13, [ctx, #CTX_TOK_OFFSETS]
    ldp     x12, x13, [x8, #TOKHDR_BYTES]
    add     x12, x8, x12
    add     x13, x8, x13
    str     x12, [ctx, #CTX_TOK_BYTES]
    str     x13, [ctx, #CTX_HT]
    ctx_from_file_offset HDR_OFF_EMBED, CTX_EMBED
    ctx_from_file_offset HDR_OFF_LAYERS, CTX_LAYERS
    ctx_from_file_offset HDR_OFF_FINAL_NORM, CTX_FINAL_NORM
    ldr     x9, [x23, #HDR_LAYER_STRIDE]
    str     x9, [ctx, #CTX_LAYER_STRIDE]
    ldr     x8, [x23, #HDR_OFF_LAYERS]
    orr     x8, x8, x9
    tst     x8, #63
    b.ne    Lload_error_shape

    add     x12, x0, x0, lsr #Q8_SCALE_SHIFT
    add     x8, x0, x5
    lsl     x8, x8, #3
    add     x8, x8, #63
    and     x8, x8, #-64
    str     x8, [ctx, #CTX_LOFF_QKV]
    add     x13, x10, x11, lsl #1
    madd    x8, x13, x12, x8
    str     x8, [ctx, #CTX_LOFF_O]
    add     x13, x10, x10, lsr #Q8_SCALE_SHIFT
    madd    x8, x0, x13, x8
    str     x8, [ctx, #CTX_LOFF_GATE_UP]
    lsl     x13, x1, #1
    madd    x8, x13, x12, x8
    str     x8, [ctx, #CTX_LOFF_DOWN]
    add     x13, x1, x1, lsr #Q8_SCALE_SHIFT
    madd    x8, x0, x13, x8
    cmp     x8, x9
    b.ne    Lload_error_shape

    mul     x8, x7, x5
    lsl     x8, x8, #2
    str     x8, [ctx, #CTX_KV_HEAD_BYTES]
    mul     x8, x8, x4
    str     x8, [ctx, #CTX_KV_LAYER_BYTES]

    mov     x24, #0
    lsl     x12, x0, #(2 + MAX_BLOCK_SHIFT)
    arena_slot CTX_BUF_X, x12
    arena_slot CTX_BUF_XB, x12
    add     x12, x10, x11, lsl #1
    lsl     x12, x12, #(2 + MAX_BLOCK_SHIFT)
    arena_slot CTX_BUF_QKV, x12
    lsl     x12, x10, #(2 + MAX_BLOCK_SHIFT)
    arena_slot CTX_BUF_ATT, x12
    lsl     x12, x1, #(3 + MAX_BLOCK_SHIFT)
    arena_slot CTX_BUF_GATE_UP, x12
    lsl     x12, x6, #2
    arena_slot CTX_BUF_LOGITS, x12
    cmp     x0, x10
    csel    x12, x0, x10, hi
    cmp     x12, x1
    csel    x12, x12, x1, hi
    lsl     x12, x12, #MAX_BLOCK_SHIFT
    arena_slot CTX_BUF_XQ, x12
    arena_slot CTX_BUF_XP, x12
    lsr     x12, x12, #(Q8_BLOCK_SHIFT - 2)
    arena_slot CTX_BUF_XS, x12
    lsl     x12, x12, #1
    arena_slot CTX_BUF_SP, x12
    lsl     x12, x5, #(1 + MAX_BLOCK_SHIFT)
    arena_slot CTX_ROPE_COS, x12
    arena_slot CTX_ROPE_SIN, x12
    lsl     x12, x5, #2
    arena_slot CTX_INV_FREQ, x12
    mov     x12, #(MAX_PROMPT_TOKENS * 4)
    arena_slot CTX_BUF_PROMPT, x12
    lsl     x12, x7, #2
    add     x12, x12, #64
    arena_slot CTX_BUF_GEN, x12
    mul     x12, x8, x2
    arena_slot CTX_KV_K, x12
    arena_slot CTX_KV_V, x12
    lsl     x12, x6, #2
    arena_slot CTX_BUF_PROBS, x12

    mov     x0, #0
    mov     x1, x24
    mov     w2, #SYS_PROT_READ_WRITE
    mov     w3, #SYS_MAP_ANON_PRIVATE
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lload_error_memory
    add     x8, ctx, #CTX_ARENA_FIRST
    mov     x9, #CTX_ARENA_SLOTS
Lload_rebase:
    ldr     x10, [x8]
    add     x10, x10, x0
    str     x10, [x8], #8
    subs    x9, x9, #1
    b.ne    Lload_rebase

    ldr     s0, [x23, #HDR_ROPE_THETA]
    fcvt    d8, s0
    ldr     x21, [ctx, #CTX_HEAD_DIM]
    ucvtf   d9, x21
    lsr     x21, x21, #1
    mov     x20, #0
Lload_inv_freq:
    lsl     x8, x20, #1
    ucvtf   d1, x8
    fneg    d1, d1
    fdiv    d1, d1, d9
    fmov    d0, d8
    bl      _pow
    ldr     x8, [ctx, #CTX_INV_FREQ]
    str     d0, [x8, x20, lsl #3]
    add     x20, x20, #1
    cmp     x20, x21
    b.lo    Lload_inv_freq
    mov     x0, #0
    b       Lload_return
Lload_error_short:
    mov     w0, w20
    bl      _close
Lload_error_format:
    load_address x0, error_format
    b       Lload_return
Lload_error_open:
    load_address x0, error_open
    b       Lload_return
Lload_error_shape:
    load_address x0, error_shape
    b       Lload_return
Lload_error_memory:
    load_address x0, error_memory
Lload_return:
    ldp     d8, d9, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

    .p2align 4
matmul_job:
    mov     x4, x1
    mov     x5, x2
    ldr     x6, [x0, #CTX_MM_K]
    ldr     x3, [x0, #CTX_MM_OUT]
    ldr     x1, [x0, #CTX_BUF_XQ]
    ldr     x2, [x0, #CTX_BUF_XS]
    ldr     x0, [x0, #CTX_MM_W]
    b       _matmul_q8_rows

    .p2align 4
matmul_tokens_job:
    ldr     x5, [x0, #CTX_MM_K]
    add     x8, x5, x5, lsr #Q8_SCALE_SHIFT
    ldr     x9, [x0, #CTX_MM_W]
    madd    x9, x1, x8, x9
    ldr     x3, [x0, #CTX_MM_OUT]
    add     x3, x3, x1, lsl #2
    sub     x4, x2, x1
    ldr     x6, [x0, #CTX_BLOCK_N]
    add     x6, x6, #1
    lsr     x6, x6, #1
    ldr     x7, [x0, #CTX_MM_OUT_STRIDE]
    ldr     x1, [x0, #CTX_BUF_XP]
    ldr     x2, [x0, #CTX_BUF_SP]
    mov     x0, x9
    b       _matmul_q8_tokens

#define token        x20
#define token_end    x21
#define token_first  x22

.macro token_job name
    .p2align 4
\name:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     ctx, x0
    mov     token, x1
    mov     token_end, x2
    mov     token_first, x1
1:
.endm

.macro token_job_next
    add     token, token, #1
    cmp     token, token_end
    b.lo    1b
.endm

.macro token_job_return
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
.endm

token_job rmsnorm_job
    ldr     x3, [ctx, #CTX_DIM]
    mul     x8, token, x3
    ldr     x0, [ctx, #CTX_BUF_XB]
    add     x0, x0, x8, lsl #2
    ldr     x1, [ctx, #CTX_BUF_X]
    add     x1, x1, x8, lsl #2
    ldr     x2, [ctx, #CTX_OP_W]
    ldr     s0, [ctx, #CTX_RMS_EPS]
    bl      _rmsnorm_f32
    token_job_next
    token_job_return

token_job residual_job
    ldr     x2, [ctx, #CTX_DIM]
    mul     x8, token, x2
    ldr     x0, [ctx, #CTX_BUF_X]
    add     x0, x0, x8, lsl #2
    ldr     x1, [ctx, #CTX_BUF_XB]
    add     x1, x1, x8, lsl #2
    bl      _vec_add_f32
    token_job_next
    token_job_return

token_job silu_job
    ldr     x2, [ctx, #CTX_HIDDEN]
    mul     x8, token, x2
    ldr     x0, [ctx, #CTX_BUF_GATE_UP]
    add     x0, x0, x8, lsl #3
    add     x1, x0, x2, lsl #2
    bl      _silu_mul_f32
    token_job_next
    token_job_return

token_job quantize_job
    ldr     x3, [ctx, #CTX_MM_K]
    ldr     x0, [ctx, #CTX_MM_SRC]
    ldr     x8, [ctx, #CTX_MM_SRC_STRIDE]
    madd    x0, token, x8, x0
    mul     x8, token, x3
    ldr     x1, [ctx, #CTX_BUF_XQ]
    add     x1, x1, x8
    ldr     x2, [ctx, #CTX_BUF_XS]
    add     x2, x2, x8, lsr #(Q8_BLOCK_SHIFT - 2)
    bl      _quantize_x_q8
    token_job_next
    ldr     x7, [ctx, #CTX_BLOCK_N]
    cmp     x7, #1
    b.eq    Lquantize_job_done
    add     x7, x7, #1
    lsr     x7, x7, #1
    lsr     x5, token_first, #1
    add     x6, token_end, #1
    lsr     x6, x6, #1
    ldr     x0, [ctx, #CTX_BUF_XQ]
    ldr     x1, [ctx, #CTX_BUF_XS]
    ldr     x2, [ctx, #CTX_BUF_XP]
    ldr     x3, [ctx, #CTX_BUF_SP]
    ldr     x4, [ctx, #CTX_MM_K]
    bl      _pack_q8_pairs
Lquantize_job_done:
    token_job_return

token_job qk_job
    ldr     x25, [ctx, #CTX_HEAD_DIM]
    ldr     x8, [ctx, #CTX_Q_DIM]
    ldr     x9, [ctx, #CTX_KV_DIM]
    add     x8, x8, x9, lsl #1
    mul     x8, x8, token
    ldr     x22, [ctx, #CTX_BUF_QKV]
    add     x22, x22, x8, lsl #2
    mov     x23, x22
    ldr     x24, [ctx, #CTX_OP_W]
    ldr     x26, [ctx, #CTX_N_HEADS]
2:
    mov     x0, x23
    mov     x1, x23
    mov     x2, x24
    mov     x3, x25
    ldr     s0, [ctx, #CTX_RMS_EPS]
    bl      _rmsnorm_f32
    add     x23, x23, x25, lsl #2
    subs    x26, x26, #1
    b.ne    2b
    add     x24, x24, x25, lsl #2
    ldr     x26, [ctx, #CTX_N_KV_HEADS]
3:
    mov     x0, x23
    mov     x1, x23
    mov     x2, x24
    mov     x3, x25
    ldr     s0, [ctx, #CTX_RMS_EPS]
    bl      _rmsnorm_f32
    add     x23, x23, x25, lsl #2
    subs    x26, x26, #1
    b.ne    3b
    mul     x8, token, x25
    ldr     x23, [ctx, #CTX_ROPE_COS]
    add     x23, x23, x8, lsl #1
    ldr     x24, [ctx, #CTX_ROPE_SIN]
    add     x24, x24, x8, lsl #1
    mov     x0, x22
    mov     x1, x23
    mov     x2, x24
    ldr     x3, [ctx, #CTX_N_HEADS]
    mov     x4, x25
    bl      _rope_apply_f32
    ldr     x8, [ctx, #CTX_Q_DIM]
    add     x0, x22, x8, lsl #2
    mov     x1, x23
    mov     x2, x24
    ldr     x3, [ctx, #CTX_N_KV_HEADS]
    mov     x4, x25
    bl      _rope_apply_f32
    token_job_next
    token_job_return

token_job kv_store_job
    ldr     x8, [ctx, #CTX_Q_DIM]
    ldr     x9, [ctx, #CTX_KV_DIM]
    ldr     x16, [ctx, #CTX_HEAD_DIM]
    add     x10, x8, x9, lsl #1
    mul     x10, x10, token
    ldr     x0, [ctx, #CTX_BUF_QKV]
    add     x0, x0, x10, lsl #2
    add     x0, x0, x8, lsl #2
    add     x1, x0, x9, lsl #2
    ldr     x8, [ctx, #CTX_POS]
    add     x8, x8, token
    mul     x8, x8, x16
    ldr     x9, [ctx, #CTX_LAYER_K]
    add     x9, x9, x8, lsl #2
    ldr     x10, [ctx, #CTX_LAYER_V]
    add     x10, x10, x8, lsl #2
    ldr     x11, [ctx, #CTX_KV_HEAD_BYTES]
    ldr     x12, [ctx, #CTX_N_KV_HEADS]
2:
    mov     x13, x16
    mov     x14, x9
    mov     x15, x10
3:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x1], #32
    stp     q0, q1, [x14], #32
    stp     q2, q3, [x15], #32
    subs    x13, x13, #8
    b.hi    3b
    add     x9, x9, x11
    add     x10, x10, x11
    subs    x12, x12, #1
    b.ne    2b
    token_job_next
    token_job_return

    .p2align 4
per_token:
    mov     x3, #1
per_token_aligned:
    ldr     x2, [ctx, #CTX_BLOCK_N]
    mov     x1, ctx
    cmp     x2, #1
    b.eq    Lper_token_direct
    b       _pool_run
Lper_token_direct:
    mov     x8, x0
    mov     x0, ctx
    mov     x1, #0
    br      x8

    .p2align 4
model_matmul:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x20, [sp, #16]
    str     x0, [ctx, #CTX_MM_SRC]
    str     x5, [ctx, #CTX_MM_SRC_STRIDE]
    str     x1, [ctx, #CTX_MM_W]
    str     x2, [ctx, #CTX_MM_OUT]
    str     x3, [ctx, #CTX_MM_K]
    lsl     x8, x4, #2
    str     x8, [ctx, #CTX_MM_OUT_STRIDE]
    mov     x20, x4
    load_address x0, quantize_job
    mov     x3, #2
    bl      per_token_aligned
    load_address x0, matmul_job
    load_address x8, matmul_tokens_job
    ldr     x9, [ctx, #CTX_BLOCK_N]
    cmp     x9, #1
    csel    x0, x0, x8, eq
    mov     x1, ctx
    mov     x2, x20
    mov     x3, #ALIGN_ROWS
    bl      _pool_run
    ldr     x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

#define position     x20
#define want_logits  w21
#define layer_index  x22
#define layer        x23
#define dim          x24
#define head_dim     x25
#define cursor       x26
#define count        x27
#define tokens       x28

.macro run_per_token job, op
    load_address x0, \job
    bl      per_token
    prof_lap \op
.endm

    .globl  _model_forward
    .p2align 4
_model_forward:
    sub     sp, sp, #112
    stp     x29, x30, [sp]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    load_address ctx, _g_ctx
    mov     tokens, x0
    mov     position, x1
    mov     count, x2
    mov     want_logits, w3
    str     position, [ctx, #CTX_POS]
    str     count, [ctx, #CTX_BLOCK_N]
    ldr     dim, [ctx, #CTX_DIM]
    ldr     head_dim, [ctx, #CTX_HEAD_DIM]

    mov     cursor, #0
Lforward_embed:
    add     x8, dim, dim, lsr #Q8_SCALE_SHIFT
    ldr     x9, [ctx, #CTX_EMBED]
    ldr     w10, [tokens, cursor, lsl #2]
    umaddl  x0, w10, w8, x9
    mul     x8, cursor, dim
    ldr     x1, [ctx, #CTX_BUF_X]
    add     x1, x1, x8, lsl #2
    mov     x2, dim
    bl      _dequant_row_q8
    add     cursor, cursor, #1
    cmp     cursor, count
    b.lo    Lforward_embed
    prof_lap PROF_EMBED

    mov     layer_index, #0
Lforward_rope_token:
    add     x8, position, layer_index
    ucvtf   d8, x8
    mul     x8, layer_index, head_dim
    lsr     layer, x8, #1
    mov     cursor, #0
Lforward_rope_table:
    ldr     x8, [ctx, #CTX_INV_FREQ]
    ldr     d0, [x8, cursor, lsl #3]
    fmul    d9, d8, d0
    fmov    d0, d9
    bl      _cos
    fcvt    s0, d0
    ldr     x8, [ctx, #CTX_ROPE_COS]
    add     x9, layer, cursor
    str     s0, [x8, x9, lsl #2]
    fmov    d0, d9
    bl      _sin
    fcvt    s0, d0
    ldr     x8, [ctx, #CTX_ROPE_SIN]
    add     x9, layer, cursor
    str     s0, [x8, x9, lsl #2]
    add     cursor, cursor, #1
    cmp     cursor, head_dim, lsr #1
    b.lo    Lforward_rope_table
    add     layer_index, layer_index, #1
    cmp     layer_index, count
    b.lo    Lforward_rope_token
    prof_lap PROF_ROPE_TABLE

    mov     layer_index, #0
    ldr     layer, [ctx, #CTX_LAYERS]
    ldr     x8, [ctx, #CTX_KV_K]
    ldr     x9, [ctx, #CTX_KV_V]
    str     x8, [ctx, #CTX_LAYER_K]
    str     x9, [ctx, #CTX_LAYER_V]
Lforward_layer:
    str     layer, [ctx, #CTX_OP_W]
    run_per_token rmsnorm_job, PROF_RMSNORM

    ldr     x0, [ctx, #CTX_BUF_XB]
    ldr     x8, [ctx, #CTX_LOFF_QKV]
    add     x1, layer, x8
    ldr     x2, [ctx, #CTX_BUF_QKV]
    mov     x3, dim
    ldr     x8, [ctx, #CTX_Q_DIM]
    ldr     x9, [ctx, #CTX_KV_DIM]
    add     x4, x8, x9, lsl #1
    lsl     x5, dim, #2
    bl      model_matmul
    prof_lap PROF_QKV

    add     x8, layer, dim, lsl #2
    str     x8, [ctx, #CTX_OP_W]
    run_per_token qk_job, PROF_QKNORM_ROPE
    run_per_token kv_store_job, PROF_KV_STORE

    load_address x0, _attn_heads
    mov     x1, ctx
    ldr     x2, [ctx, #CTX_N_HEADS]
    mul     x2, x2, count
    mov     x3, #ALIGN_HEADS
    bl      _pool_run
    prof_lap PROF_ATTENTION

    ldr     x0, [ctx, #CTX_BUF_ATT]
    ldr     x8, [ctx, #CTX_LOFF_O]
    add     x1, layer, x8
    ldr     x2, [ctx, #CTX_BUF_XB]
    ldr     x3, [ctx, #CTX_Q_DIM]
    mov     x4, dim
    lsl     x5, x3, #2
    bl      model_matmul
    prof_lap PROF_O_PROJ
    run_per_token residual_job, PROF_RESIDUAL

    add     x8, layer, dim, lsl #2
    add     x8, x8, head_dim, lsl #3
    str     x8, [ctx, #CTX_OP_W]
    run_per_token rmsnorm_job, PROF_RMSNORM

    ldr     x0, [ctx, #CTX_BUF_XB]
    ldr     x8, [ctx, #CTX_LOFF_GATE_UP]
    add     x1, layer, x8
    ldr     x2, [ctx, #CTX_BUF_GATE_UP]
    mov     x3, dim
    ldr     x8, [ctx, #CTX_HIDDEN]
    lsl     x4, x8, #1
    lsl     x5, dim, #2
    bl      model_matmul
    prof_lap PROF_GATE_UP
    run_per_token silu_job, PROF_SILU

    ldr     x0, [ctx, #CTX_BUF_GATE_UP]
    ldr     x8, [ctx, #CTX_LOFF_DOWN]
    add     x1, layer, x8
    ldr     x2, [ctx, #CTX_BUF_XB]
    ldr     x3, [ctx, #CTX_HIDDEN]
    mov     x4, dim
    lsl     x5, x3, #3
    bl      model_matmul
    prof_lap PROF_DOWN
    run_per_token residual_job, PROF_RESIDUAL

    ldr     x8, [ctx, #CTX_LAYER_STRIDE]
    add     layer, layer, x8
    ldr     x8, [ctx, #CTX_KV_LAYER_BYTES]
    ldr     x9, [ctx, #CTX_LAYER_K]
    ldr     x10, [ctx, #CTX_LAYER_V]
    add     x9, x9, x8
    add     x10, x10, x8
    str     x9, [ctx, #CTX_LAYER_K]
    str     x10, [ctx, #CTX_LAYER_V]
    add     layer_index, layer_index, #1
    ldr     x8, [ctx, #CTX_N_LAYERS]
    cmp     layer_index, x8
    b.lo    Lforward_layer

    cbz     want_logits, Lforward_return
    sub     x8, count, #1
    mul     x8, x8, dim
    ldr     cursor, [ctx, #CTX_BUF_X]
    add     cursor, cursor, x8, lsl #2
    mov     x0, cursor
    mov     x1, cursor
    ldr     x2, [ctx, #CTX_FINAL_NORM]
    mov     x3, dim
    ldr     s0, [ctx, #CTX_RMS_EPS]
    bl      _rmsnorm_f32
    prof_lap PROF_FINAL_NORM
    mov     x8, #1
    str     x8, [ctx, #CTX_BLOCK_N]
    mov     x0, cursor
    ldr     x1, [ctx, #CTX_EMBED]
    ldr     x2, [ctx, #CTX_BUF_LOGITS]
    mov     x3, dim
    ldr     x4, [ctx, #CTX_VOCAB]
    mov     x5, #0
    bl      model_matmul
    prof_lap PROF_LM_HEAD
Lforward_return:
    ldp     d8, d9, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp]
    add     sp, sp, #112
    ret

    .globl  _model_argmax
    .p2align 4
_model_argmax:
    load_address x8, _g_ctx
    ldr     x9, [x8, #CTX_BUF_LOGITS]
    ldr     x10, [x8, #CTX_VOCAB]
    ld1r    {v0.4s}, [x9]
    mov     x11, x9
    lsr     x12, x10, #4
    cbz     x12, Largmax_max_tail
    mov     v1.16b, v0.16b
    mov     v2.16b, v0.16b
    mov     v3.16b, v0.16b
Largmax_max_step:
    ldp     q4, q5, [x11], #32
    ldp     q6, q7, [x11], #32
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v2.4s, v2.4s, v6.4s
    fmax    v3.4s, v3.4s, v7.4s
    subs    x12, x12, #1
    b.ne    Largmax_max_step
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v0.4s, v0.4s, v2.4s
Largmax_max_tail:
    fmaxv   s0, v0.4s
    ands    x12, x10, #15
    b.eq    Largmax_find
Largmax_max_single:
    ldr     s4, [x11], #4
    fmax    s0, s0, s4
    subs    x12, x12, #1
    b.ne    Largmax_max_single
Largmax_find:
    dup     v1.4s, v0.s[0]
    mov     x0, #0
    lsr     x12, x10, #4
    cbz     x12, Largmax_find_single
Largmax_find_step:
    add     x11, x9, x0, lsl #2
    ldp     q4, q5, [x11]
    ldp     q6, q7, [x11, #32]
    fcmeq   v4.4s, v4.4s, v1.4s
    fcmeq   v5.4s, v5.4s, v1.4s
    fcmeq   v6.4s, v6.4s, v1.4s
    fcmeq   v7.4s, v7.4s, v1.4s
    orr     v4.16b, v4.16b, v5.16b
    orr     v6.16b, v6.16b, v7.16b
    orr     v4.16b, v4.16b, v6.16b
    umaxv   s4, v4.4s
    fmov    w13, s4
    cbnz    w13, Largmax_find_single
    add     x0, x0, #16
    subs    x12, x12, #1
    b.ne    Largmax_find_step
Largmax_find_single:
    ldr     s4, [x9, x0, lsl #2]
    fcmp    s4, s0
    b.eq    Largmax_found
    add     x0, x0, #1
    cmp     x0, x10
    b.lo    Largmax_find_single
    mov     x0, #0
Largmax_found:
    ret
