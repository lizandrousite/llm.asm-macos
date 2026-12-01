#include "defs.h"

    .section __TEXT,__const
    .p2align 2
chat_prefix:
    .long   TOK_IM_START, TOK_USER, TOK_NL
chat_suffix:
    .long   TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL
    .long   TOK_THINK_START, TOK_NL2, TOK_THINK_END, TOK_NL2

    .text

#define input        x0
#define count        x1
#define tokens       x2
#define byte_to_tok  x4
#define merge_table  x5
#define slot_mask    x6
#define fib_mult     x7
#define best_rank    w8
#define best_merged  w9
#define best_index   x10
#define index        x11
#define pair_key     x12
#define slot         x13
#define entry        x14
#define pair_count   x15
#define entry_rank   w16
#define scratch      x17

    .globl  _tok_encode
    .p2align 4
_tok_encode:
    cmp     count, x3
    csel    count, count, x3, lo
    load_address x8, _g_ctx
    ldr     byte_to_tok, [x8, #CTX_BYTE_TO_TOK]
    ldr     merge_table, [x8, #CTX_HT]
    ldr     slot_mask, [x8, #CTX_HT_MASK]
    mov     fib_mult, #HT_FIB_W0
    movk    fib_mult, #HT_FIB_W1, lsl #16
    movk    fib_mult, #HT_FIB_W2, lsl #32
    movk    fib_mult, #HT_FIB_W3, lsl #48
    mov     index, #0
Lencode_bytes:
    cmp     index, count
    b.hs    Lencode_merge
    ldrb    w12, [input, index]
    ldr     w12, [byte_to_tok, x12, lsl #2]
    str     w12, [tokens, index, lsl #2]
    add     index, index, #1
    b       Lencode_bytes
Lencode_merge:
    cmp     count, #2
    b.lo    Lencode_done
    mov     best_rank, #-1
    mov     index, #0
    sub     pair_count, count, #1
Lencode_pair:
    add     scratch, tokens, index, lsl #2
    ldp     w12, w13, [scratch]
    orr     pair_key, x13, x12, lsl #32
    mul     slot, pair_key, fib_mult
    lsr     slot, slot, #HT_HASH_SHIFT
Lencode_probe:
    add     entry, merge_table, slot, lsl #HT_ENTRY_SHIFT
    ldr     entry_rank, [entry, #HT_RANK]
    cmn     entry_rank, #1
    b.eq    Lencode_next_pair
    ldr     scratch, [entry, #HT_KEY]
    cmp     scratch, pair_key
    b.eq    Lencode_found
    add     slot, slot, #1
    and     slot, slot, slot_mask
    b       Lencode_probe
Lencode_found:
    cmp     entry_rank, best_rank
    b.hs    Lencode_next_pair
    mov     best_rank, entry_rank
    ldr     best_merged, [entry, #HT_MERGED]
    mov     best_index, index
Lencode_next_pair:
    add     index, index, #1
    cmp     index, pair_count
    b.lo    Lencode_pair
    cmn     best_rank, #1
    b.eq    Lencode_done
    str     best_merged, [tokens, best_index, lsl #2]
    add     index, best_index, #2
Lencode_shift:
    cmp     index, count
    b.hs    Lencode_shifted
    ldr     w12, [tokens, index, lsl #2]
    sub     scratch, index, #1
    str     w12, [tokens, scratch, lsl #2]
    add     index, index, #1
    b       Lencode_shift
Lencode_shifted:
    sub     count, count, #1
    b       Lencode_merge
Lencode_done:
    mov     x0, count
    ret

    .globl  _tok_build_prompt
    .p2align 4
_tok_build_prompt:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    bl      _strlen
    mov     x1, x0
    mov     x0, x19
    cbz     x21, Lprompt_chat
    mov     x2, x20
    mov     x3, #MAX_PROMPT_TOKENS
    bl      _tok_encode
    b       Lprompt_return
Lprompt_chat:
    load_address x8, chat_prefix
    ldp     w9, w10, [x8]
    ldr     w11, [x8, #8]
    stp     w9, w10, [x20]
    str     w11, [x20, #8]
    add     x2, x20, #(CHAT_PREFIX_TOKENS * 4)
    mov     x3, #(MAX_PROMPT_TOKENS - CHAT_RESERVED_TOKENS)
    bl      _tok_encode
    add     x0, x0, #CHAT_PREFIX_TOKENS
    load_address x8, chat_suffix
    add     x9, x20, x0, lsl #2
    mov     x12, #CHAT_SUFFIX_TOKENS
    mov     x13, #(CHAT_SUFFIX_TOKENS - CHAT_THINK_TOKENS)
    cmp     x22, #0
    csel    x12, x12, x13, eq
    mov     x10, #0
Lprompt_suffix:
    ldr     w11, [x8, x10, lsl #2]
    str     w11, [x9, x10, lsl #2]
    add     x10, x10, #1
    cmp     x10, x12
    b.lo    Lprompt_suffix
    add     x0, x0, x12
Lprompt_return:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .globl  _tok_parse_csv
    .p2align 4
_tok_parse_csv:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #0
    load_address x8, _g_ctx
    ldr     x22, [x8, #CTX_VOCAB]
Lcsv_item:
    ldrb    w8, [x19]
    cbz     w8, Lcsv_done
    cmp     x21, #MAX_PROMPT_TOKENS
    b.hs    Lcsv_done
    mov     x0, x19
    add     x1, sp, #48
    mov     w2, #10
    bl      _strtoul
    ldr     x8, [sp, #48]
    cmp     x8, x19
    b.eq    Lcsv_bad
    cmp     x0, x22
    b.hs    Lcsv_bad
    str     w0, [x20, x21, lsl #2]
    add     x21, x21, #1
    ldrb    w9, [x8]
    cbz     w9, Lcsv_done
    cmp     w9, #','
    b.ne    Lcsv_bad
    add     x19, x8, #1
    b       Lcsv_item
Lcsv_bad:
    mov     x21, #-1
Lcsv_done:
    mov     x0, x21
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .globl  _tok_write
    .p2align 4
_tok_write:
    load_address x8, _g_ctx
    ldr     x9, [x8, #CTX_TOK_OFFSETS]
    add     x9, x9, w0, uxtw #2
    ldp     w10, w11, [x9]
    ldr     x1, [x8, #CTX_TOK_BYTES]
    add     x1, x1, x10
    sub     x2, x11, x10
    mov     w0, #FD_STDOUT
    b       _write
