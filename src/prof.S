#include "defs.h"

#define VARARGS 0
#define SAVED 48
#define FRAME 144

.zerofill __DATA,__bss,prof_state,PROF_ENTRIES + PROF_OPS * PROF_ENTRY,CACHE_LINE_SHIFT

    .section __DATA,__const
    .p2align 3
prof_names:
    .quad   name_embed, name_rope_table, name_rmsnorm, name_qkv, name_qknorm_rope, name_kv_store
    .quad   name_attention, name_o_proj, name_residual, name_gate_up, name_silu, name_down
    .quad   name_final_norm, name_lm_head, name_sampling, name_output

    .section __TEXT,__const
    .p2align 3
prof_units:
    .double 1.0e3
    .double 1.0e9
    .double 100.0

    .section __TEXT,__cstring
name_embed:        .asciz "embed"
name_rope_table:   .asciz "rope table"
name_rmsnorm:      .asciz "rmsnorm"
name_qkv:          .asciz "qkv"
name_qknorm_rope:  .asciz "qk-norm+rope"
name_kv_store:     .asciz "kv store"
name_attention:    .asciz "attention"
name_o_proj:       .asciz "o_proj"
name_residual:     .asciz "residual"
name_gate_up:      .asciz "gate+up"
name_silu:         .asciz "silu"
name_down:         .asciz "down"
name_final_norm:   .asciz "final norm"
name_lm_head:      .asciz "lm_head"
name_sampling:     .asciz "sampling"
name_output:       .asciz "output"
format_header:     .asciz "[asm-llm] profile %s: %.2f ms, of it %.2f ms main thread waiting for the pool after its own share\n"
format_op:         .asciz "  %-13s %9.2f ms, %5.2f %%, %llu calls, pool wait %.2f ms\n"
format_matmul:     .asciz "  %-13s %9.2f ms, %5.2f %%, %llu calls, pool wait %.2f ms, %.2f GB/s\n"

    .text

    .globl  _prof_start
    .p2align 4
_prof_start:
    load_address x8, prof_state
    mov     x9, #((PROF_ENTRIES + PROF_OPS * PROF_ENTRY) / 16)
    mov     x10, x8
Lstart_clear:
    stp     xzr, xzr, [x10], #16
    subs    x9, x9, #1
    b.ne    Lstart_clear
    load_address x9, _pool_prof
    mov     x10, #1
    stp     x10, xzr, [x9, #POOL_PROF_ON]
    load_address x9, _g_ctx
    ldr     x10, [x9, #CTX_DIM]
    add     x11, x10, x10, lsr #Q8_SCALE_SHIFT
    ldr     x12, [x9, #CTX_Q_DIM]
    ldr     x13, [x9, #CTX_KV_DIM]
    add     x14, x12, x13, lsl #1
    mul     x14, x14, x11
    str     x14, [x8, #(PROF_ENTRIES + PROF_QKV * PROF_ENTRY + PROF_BYTES)]
    add     x14, x12, x12, lsr #Q8_SCALE_SHIFT
    mul     x14, x14, x10
    str     x14, [x8, #(PROF_ENTRIES + PROF_O_PROJ * PROF_ENTRY + PROF_BYTES)]
    ldr     x13, [x9, #CTX_HIDDEN]
    mul     x14, x13, x11
    lsl     x14, x14, #1
    str     x14, [x8, #(PROF_ENTRIES + PROF_GATE_UP * PROF_ENTRY + PROF_BYTES)]
    add     x14, x13, x13, lsr #Q8_SCALE_SHIFT
    mul     x14, x14, x10
    str     x14, [x8, #(PROF_ENTRIES + PROF_DOWN * PROF_ENTRY + PROF_BYTES)]
    ldr     x13, [x9, #CTX_VOCAB]
    mul     x14, x13, x11
    str     x14, [x8, #(PROF_ENTRIES + PROF_LM_HEAD * PROF_ENTRY + PROF_BYTES)]
    mrs     x10, cntvct_el0
    str     x10, [x8, #PROF_LAST_TICK]
    ret

    .globl  _prof_lap
    .p2align 4
_prof_lap:
    load_address x9, _pool_prof
    ldr     x10, [x9, #POOL_PROF_ON]
    cbz     x10, Llap_off
    mrs     x11, cntvct_el0
    load_address x12, prof_state
    ldp     x13, x14, [x12, #PROF_LAST_TICK]
    ldr     x15, [x9, #POOL_PROF_WAIT]
    stp     x11, x15, [x12, #PROF_LAST_TICK]
    sub     x11, x11, x13
    sub     x15, x15, x14
    add     x12, x12, #PROF_ENTRIES
    add     x12, x12, x0, lsl #PROF_ENTRY_SHIFT
    ldp     x13, x14, [x12, #PROF_TICKS]
    ldr     x16, [x12, #PROF_WAIT]
    add     x13, x13, x11
    add     x14, x14, #1
    add     x16, x16, x15
    stp     x13, x14, [x12, #PROF_TICKS]
    str     x16, [x12, #PROF_WAIT]
Llap_off:
    ret

    .globl  _prof_print
    .p2align 4
_prof_print:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #SAVED]
    add     x29, sp, #SAVED
    stp     x19, x20, [sp, #(SAVED + 16)]
    stp     x21, x22, [sp, #(SAVED + 32)]
    stp     d8, d9, [sp, #(SAVED + 48)]
    stp     d10, d11, [sp, #(SAVED + 64)]
    str     x23, [sp, #(SAVED + 80)]
    mov     x19, x0
    load_address x20, prof_state
    mrs     x8, cntfrq_el0
    ucvtf   d0, x8
    load_address x9, prof_units
    ldp     d1, d2, [x9]
    ldr     d11, [x9, #16]
    fdiv    d9, d1, d0
    fdiv    d10, d0, d2
    add     x9, x20, #PROF_ENTRIES
    mov     x10, #PROF_OPS
    mov     x11, #0
Lprint_total:
    ldr     x12, [x9], #PROF_ENTRY
    add     x11, x11, x12
    subs    x10, x10, #1
    b.ne    Lprint_total
    ucvtf   d8, x11
    load_address x9, _pool_prof
    ldr     x10, [x9, #POOL_PROF_WAIT]
    ucvtf   d0, x10
    fmul    d0, d0, d9
    fmul    d2, d8, d9
    str     x19, [sp, #VARARGS]
    str     d2, [sp, #(VARARGS + 8)]
    str     d0, [sp, #(VARARGS + 16)]
    mov     w0, #FD_STDERR
    load_address x1, format_header
    bl      _dprintf
    mov     x21, #0
    add     x22, x20, #PROF_ENTRIES
    load_address x23, prof_names
Lprint_op:
    ldp     x8, x9, [x22, #PROF_TICKS]
    cbz     x9, Lprint_next
    ldp     x10, x11, [x22, #PROF_WAIT]
    ldr     x12, [x23, x21, lsl #3]
    ucvtf   d0, x8
    fmul    d1, d0, d9
    fdiv    d2, d0, d8
    fmul    d2, d2, d11
    ucvtf   d3, x10
    fmul    d3, d3, d9
    str     x12, [sp, #VARARGS]
    str     d1, [sp, #(VARARGS + 8)]
    str     d2, [sp, #(VARARGS + 16)]
    str     x9, [sp, #(VARARGS + 24)]
    str     d3, [sp, #(VARARGS + 32)]
    load_address x1, format_op
    cbz     x11, Lprint_line
    mul     x11, x11, x9
    ucvtf   d4, x11
    fdiv    d4, d4, d0
    fmul    d4, d4, d10
    str     d4, [sp, #(VARARGS + 40)]
    load_address x1, format_matmul
Lprint_line:
    mov     w0, #FD_STDERR
    bl      _dprintf
Lprint_next:
    add     x22, x22, #PROF_ENTRY
    add     x21, x21, #1
    cmp     x21, #PROF_OPS
    b.lo    Lprint_op
    ldr     x23, [sp, #(SAVED + 80)]
    ldp     d10, d11, [sp, #(SAVED + 64)]
    ldp     d8, d9, [sp, #(SAVED + 48)]
    ldp     x21, x22, [sp, #(SAVED + 32)]
    ldp     x19, x20, [sp, #(SAVED + 16)]
    ldp     x29, x30, [sp, #SAVED]
    add     sp, sp, #FRAME
    ret
