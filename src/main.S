#include "defs.h"

#define FLAG_BOOL 0
#define FLAG_STRING 1
#define FLAG_INT 2
#define FLAG_HELP 3
#define FLAG_FLOAT 4
#define FLAG_ENTRY_SIZE 24

#define OPT_MODEL 0
#define OPT_PROMPT 8
#define OPT_MAX_NEW 16
#define OPT_THREADS 24
#define OPT_CTX 32
#define OPT_RAW 40
#define OPT_TOKENS 48
#define OPT_DUMP 56
#define OPT_PRINT 64
#define OPT_PROFILE 72
#define OPT_TEMP 80
#define OPT_TOPP 88
#define OPT_SEED 96
#define OPT_THINK 104
#define OPT_CHAT 112
#define OPT_CHAT_POS 120
#define OPT_PREFILL_BLOCK 128

#define CMD_QUIT 0
#define CMD_CLEAR 1
#define CMD_NOTHINK 2
#define CMD_ENTRY_SIZE 16

#define VARARGS 0
#define LOCAL_VALUE 32
#define LOCAL_SIZE 40
#define SAVED 48
#define FRAME 144

#define ctx          x19
#define generated    x20
#define position     x21
#define next_token   x22
#define options      x23
#define token_buf    x24
#define prompt_count x25
#define prefill_ns   x26
#define decode_start x27
#define decode_steps x28

    .section __DATA,__data
    .p2align 3
option_values:
    .quad   0
    .quad   default_prompt
    .quad   DEFAULT_MAX_NEW
    .quad   0
    .quad   DEFAULT_CTX
    .quad   0
    .quad   0
    .quad   0
    .quad   0
    .quad   0
    .float  0.0, 0.0
    .float  DEFAULT_TOPP, 0.0
    .quad   DEFAULT_SEED
    .quad   0
    .quad   0
    .quad   0
    .quad   MAX_BLOCK
flag_table:
    .quad   flag_model, FLAG_STRING, option_values + OPT_MODEL
    .quad   flag_prompt, FLAG_STRING, option_values + OPT_PROMPT
    .quad   flag_max_new, FLAG_INT, option_values + OPT_MAX_NEW
    .quad   flag_threads, FLAG_INT, option_values + OPT_THREADS
    .quad   flag_ctx, FLAG_INT, option_values + OPT_CTX
    .quad   flag_raw, FLAG_BOOL, option_values + OPT_RAW
    .quad   flag_tokens, FLAG_STRING, option_values + OPT_TOKENS
    .quad   flag_dump, FLAG_STRING, option_values + OPT_DUMP
    .quad   flag_print, FLAG_BOOL, option_values + OPT_PRINT
    .quad   flag_profile, FLAG_BOOL, option_values + OPT_PROFILE
    .quad   flag_temp, FLAG_FLOAT, option_values + OPT_TEMP
    .quad   flag_topp, FLAG_FLOAT, option_values + OPT_TOPP
    .quad   flag_seed, FLAG_INT, option_values + OPT_SEED
    .quad   flag_think, FLAG_BOOL, option_values + OPT_THINK
    .quad   flag_chat, FLAG_BOOL, option_values + OPT_CHAT
    .quad   flag_prefill_block, FLAG_INT, option_values + OPT_PREFILL_BLOCK
    .quad   flag_help_short, FLAG_HELP, 0
    .quad   flag_help_long, FLAG_HELP, 0
    .quad   0
command_table:
    .quad   command_quit, CMD_QUIT
    .quad   command_exit, CMD_QUIT
    .quad   command_exit_word, CMD_QUIT
    .quad   command_clear, CMD_CLEAR
    .quad   command_new, CMD_CLEAR
    .quad   command_reset, CMD_CLEAR
    .quad   command_nothink, CMD_NOTHINK
    .quad   command_think, CMD_NOTHINK + 1
    .quad   0

    .section __TEXT,__const
    .p2align 3
ns_per_ms:
    .double 1.0e6
ns_per_s:
    .double 1.0e9

    .section __TEXT,__cstring
flag_model:         .asciz "-m"
flag_prompt:        .asciz "-p"
flag_max_new:       .asciz "-n"
flag_threads:       .asciz "-t"
flag_ctx:           .asciz "-c"
flag_raw:           .asciz "--raw"
flag_tokens:        .asciz "--tokens"
flag_dump:          .asciz "--dump-logits"
flag_print:         .asciz "--print-tokens"
flag_profile:       .asciz "--profile"
flag_temp:          .asciz "--temp"
flag_topp:          .asciz "--topp"
flag_seed:          .asciz "--seed"
flag_think:         .asciz "--think"
flag_chat:          .asciz "--chat"
flag_prefill_block: .asciz "--prefill-block"
command_quit:       .asciz "/quit"
command_exit:       .asciz "/exit"
command_exit_word:  .asciz "exit"
command_clear:      .asciz "/clear"
command_new:        .asciz "/new"
command_reset:      .asciz "/reset"
command_nothink:    .asciz "/nothink"
command_think:      .asciz "/think"
chat_banner:        .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
chat_prompt:        .asciz "\nasm-llm> "
chat_cleared:       .asciz "[chat] history cleared (ctx=0/%llu)\n"
chat_full:          .asciz "[chat] context full, resetting KV-cache\n"
chat_mode:          .asciz "[mode] think=%llu\n"
label_prefill:      .asciz "prefill"
label_decode:       .asciz "decode"
flag_help_short:    .asciz "-h"
flag_help_long:     .asciz "--help"
default_prompt:     .asciz "Hello!"
sysctl_p_cores:     .asciz "hw.perflevel0.physicalcpu"
mode_write_binary:  .asciz "wb"
newline:            .asciz "\n"
label_prompt:       .asciz "PROMPT_TOKENS:"
label_generated:    .asciz "GEN_TOKENS:"
format_first_token: .asciz "%u"
format_next_token:  .asciz ",%u"
format_string:      .asciz "%s"
format_error:       .asciz "error: %s\n"
format_prefill:     .asciz "[asm-llm] prefill: %llu tok in %.2f ms (%.2f tok/s)\n"
format_decode:      .asciz "[asm-llm] decode : %llu tok in %.2f ms (%.2f tok/s, threads=%llu)\n"
format_decode_chat: .asciz "[asm-llm] decode : %llu tok in %.2f ms (%.2f tok/s, threads=%llu) ctx=%llu/%llu\n"
error_threads:      .asciz "cannot start the worker threads"
error_tokens:       .asciz "bad token id or separator in --tokens"
error_empty:        .asciz "empty prompt"
error_too_long:     .asciz "the prompt has more tokens than the context (-c)"
error_dump:         .asciz "cannot write the --dump-logits file"
usage_text:
    .ascii  "asm-llm (AArch64 NEON Qwen3-0.6B Q8_0, macOS)\n"
    .ascii  "Usage: asm-llm -m <model.asmbin> [options]\n"
    .ascii  "  -m <path>            Path to the .asmbin model (required)\n"
    .ascii  "  -p <prompt>          Prompt text (default: Hello!)\n"
    .ascii  "  -n <max_tokens>      Max generated tokens (default: 128)\n"
    .ascii  "  -t <threads>         Thread count (default: number of P-cores)\n"
    .ascii  "  -c <ctx_len>         Max context / KV cache length (default: 2048)\n"
    .ascii  "  --chat               Interactive multi-turn chat on stdin, the KV cache is kept\n"
    .ascii  "  --think              Enable the Qwen3 <think> reasoning mode\n"
    .ascii  "  --raw                Do not wrap the prompt in the Qwen3 chat template\n"
    .ascii  "  --tokens <csv>       Pass exact comma-separated token IDs\n"
    .ascii  "  --temp <float>       Temperature (0 = greedy, default: 0)\n"
    .ascii  "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
    .ascii  "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
    .ascii  "  --print-tokens       Print PROMPT_TOKENS and GEN_TOKENS to stderr\n"
    .ascii  "  --dump-logits <path> Write the fp32 logits after prefill to a file\n"
    .ascii  "  --profile            Print time per operation for prefill and decode to stderr\n"
    .ascii  "  --prefill-block <n>  Prompt tokens per forward pass, 1 to 64 (default: 64)\n"
    .asciz  "  -h, --help           Show this help\n"

    .text

    .p2align 4
print_tokens:
    sub     sp, sp, #64
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    stp     x19, x20, [sp, #32]
    str     x21, [sp, #48]
    mov     x19, x1
    mov     x20, x2
    mov     x1, x0
    mov     w0, #FD_STDERR
    bl      _dprintf
    mov     x21, #0
Lprint_token:
    cmp     x21, x20
    b.hs    Lprint_end
    ldr     w8, [x19, x21, lsl #2]
    str     x8, [sp]
    load_address x1, format_first_token
    load_address x9, format_next_token
    cmp     x21, #0
    csel    x1, x1, x9, eq
    mov     w0, #FD_STDERR
    bl      _dprintf
    add     x21, x21, #1
    b       Lprint_token
Lprint_end:
    mov     w0, #FD_STDERR
    load_address x1, newline
    bl      _dprintf
    ldr     x21, [sp, #48]
    ldp     x19, x20, [sp, #32]
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #64
    ret

    .p2align 4
clock_ns:
    mov     w0, #SYS_CLOCK_UPTIME_RAW
    b       _clock_gettime_nsec_np

    .p2align 4
fatal:
    sub     sp, sp, #16
    str     x0, [sp]
    mov     w0, #FD_STDERR
    load_address x1, format_error
    bl      _dprintf
    mov     w0, #1
    bl      _exit

    .p2align 4
pick_next_token:
    load_address x8, option_values
    ldr     s0, [x8, #OPT_TEMP]
    fcmp    s0, #0.0
    b.gt    Lpick_sample
    b       _model_argmax
Lpick_sample:
    load_address x9, _g_ctx
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_BUF_PROBS]
    ldr     x2, [x9, #CTX_VOCAB]
    ldr     s1, [x8, #OPT_TOPP]
    add     x3, x8, #OPT_SEED
    b       _sample_top_p

.macro feed_position
    str     w0, [sp, #LOCAL_VALUE]
    add     x0, sp, #LOCAL_VALUE
    mov     x1, position
    mov     x2, #1
    mov     w3, #0
    bl      _model_forward
    add     position, position, #1
.endm

    .p2align 4
run_tokens:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #SAVED]
    add     x29, sp, #SAVED
    stp     x19, x20, [sp, #(SAVED + 16)]
    stp     x21, x22, [sp, #(SAVED + 32)]
    stp     x23, x24, [sp, #(SAVED + 48)]
    stp     x25, x26, [sp, #(SAVED + 64)]
    stp     x27, x28, [sp, #(SAVED + 80)]
    mov     prompt_count, x0
    load_address ctx, _g_ctx
    load_address options, option_values
    ldr     token_buf, [ctx, #CTX_BUF_PROMPT]
    ldr     x8, [options, #OPT_PRINT]
    cbz     x8, Lrun_prefill_start
    load_address x0, label_prompt
    mov     x1, token_buf
    mov     x2, prompt_count
    bl      print_tokens
Lrun_prefill_start:
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lrun_prefill_clock
    bl      _prof_start
Lrun_prefill_clock:
    bl      clock_ns
    mov     prefill_ns, x0
    ldr     position, [options, #OPT_CHAT_POS]
    mov     generated, #0
Lrun_prefill:
    sub     x2, prompt_count, generated
    ldr     x8, [options, #OPT_PREFILL_BLOCK]
    cmp     x2, x8
    csel    x2, x2, x8, lo
    add     x0, token_buf, generated, lsl #2
    mov     x1, position
    add     generated, generated, x2
    add     position, position, x2
    cmp     generated, prompt_count
    cset    w3, eq
    bl      _model_forward
    cmp     generated, prompt_count
    b.lo    Lrun_prefill
    bl      clock_ns
    sub     prefill_ns, x0, prefill_ns
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lrun_prefill_done
    load_address x0, label_prefill
    bl      _prof_print
Lrun_prefill_done:

    ldr     x0, [options, #OPT_DUMP]
    cbz     x0, Lrun_decode_start
    load_address x1, mode_write_binary
    bl      _fopen
    mov     x20, x0
    load_address x0, error_dump
    cbz     x20, fatal
    ldr     x0, [ctx, #CTX_BUF_LOGITS]
    mov     x1, #4
    ldr     x2, [ctx, #CTX_VOCAB]
    mov     x3, x20
    bl      _fwrite
    mov     x22, x0
    mov     x0, x20
    bl      _fclose
    ldr     x8, [ctx, #CTX_VOCAB]
    cmp     x22, x8
    ccmp    w0, #0, #0, eq
    load_address x0, error_dump
    b.ne    fatal

Lrun_decode_start:
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lrun_first_token
    bl      _prof_start
Lrun_first_token:
    bl      pick_next_token
    mov     next_token, x0
    prof_lap PROF_SAMPLING
    bl      clock_ns
    mov     decode_start, x0
    mov     generated, #0
    mov     decode_steps, #0
    ldr     token_buf, [ctx, #CTX_BUF_GEN]
Lrun_decode:
    ldr     x8, [options, #OPT_MAX_NEW]
    cmp     generated, x8
    b.hs    Lrun_decode_done
    ldr     x8, [ctx, #CTX_EOS_1]
    cmp     next_token, x8
    b.eq    Lrun_decode_done
    ldr     x8, [ctx, #CTX_EOS_2]
    cmp     next_token, x8
    b.eq    Lrun_decode_done
    str     w22, [token_buf, generated, lsl #2]
    add     generated, generated, #1
    mov     w0, w22
    bl      _tok_write
    prof_lap PROF_OUTPUT
    ldr     x8, [options, #OPT_MAX_NEW]
    cmp     generated, x8
    b.hs    Lrun_decode_done
    ldr     x8, [ctx, #CTX_SEQ]
    cmp     position, x8
    b.hs    Lrun_decode_done
    add     x0, token_buf, generated, lsl #2
    sub     x0, x0, #4
    mov     x1, position
    mov     x2, #1
    mov     w3, #1
    bl      _model_forward
    add     position, position, #1
    add     decode_steps, decode_steps, #1
    bl      pick_next_token
    mov     next_token, x0
    prof_lap PROF_SAMPLING
    b       Lrun_decode
Lrun_decode_done:
    bl      clock_ns
    sub     decode_start, x0, decode_start
    mov     w0, #FD_STDOUT
    load_address x1, newline
    mov     x2, #1
    bl      _write
    ldr     x8, [options, #OPT_PROFILE]
    cbz     x8, Lrun_close_turn
    load_address x0, label_decode
    bl      _prof_print

Lrun_close_turn:
    ldr     x8, [options, #OPT_CHAT]
    cbz     x8, Lrun_print_generated
    ldr     x8, [ctx, #CTX_SEQ]
    cmp     generated, decode_steps
    ccmp    position, x8, #2, ne
    b.hs    Lrun_close_template
    mov     w0, w22
    feed_position
Lrun_close_template:
    ldr     x8, [options, #OPT_RAW]
    cbnz    x8, Lrun_turn_closed
    ldr     x8, [ctx, #CTX_SEQ]
    add     x9, position, #2
    cmp     x9, x8
    b.hs    Lrun_turn_closed
    mov     w0, #(TOK_IM_END & 0xFFFF)
    movk    w0, #(TOK_IM_END >> 16), lsl #16
    feed_position
    mov     w0, #TOK_NL
    feed_position
Lrun_turn_closed:
    str     position, [options, #OPT_CHAT_POS]

Lrun_print_generated:
    ldr     x8, [options, #OPT_PRINT]
    cbz     x8, Lrun_report
    load_address x0, label_generated
    mov     x1, token_buf
    mov     x2, generated
    bl      print_tokens
Lrun_report:
    load_address x8, ns_per_ms
    ldp     d4, d5, [x8]
    cmp     prefill_ns, #1
    csinc   x9, prefill_ns, xzr, hs
    ucvtf   d0, x9
    fdiv    d1, d0, d4
    ucvtf   d2, prompt_count
    fmul    d2, d2, d5
    fdiv    d2, d2, d0
    str     prompt_count, [sp, #VARARGS]
    str     d1, [sp, #(VARARGS + 8)]
    str     d2, [sp, #(VARARGS + 16)]
    mov     w0, #FD_STDERR
    load_address x1, format_prefill
    bl      _dprintf

    load_address x8, ns_per_ms
    ldp     d4, d5, [x8]
    cmp     decode_start, #1
    csinc   x9, decode_start, xzr, hs
    ucvtf   d0, x9
    fdiv    d1, d0, d4
    ucvtf   d2, decode_steps
    fmul    d2, d2, d5
    fdiv    d2, d2, d0
    ldr     x8, [options, #OPT_THREADS]
    ldr     x9, [ctx, #CTX_SEQ]
    str     generated, [sp, #VARARGS]
    str     d1, [sp, #(VARARGS + 8)]
    str     d2, [sp, #(VARARGS + 16)]
    str     x8, [sp, #(VARARGS + 24)]
    stp     position, x9, [sp, #(VARARGS + 32)]
    load_address x1, format_decode
    load_address x10, format_decode_chat
    ldr     x8, [options, #OPT_CHAT]
    cmp     x8, #0
    csel    x1, x1, x10, eq
    mov     w0, #FD_STDERR
    bl      _dprintf
    ldp     x27, x28, [sp, #(SAVED + 80)]
    ldp     x25, x26, [sp, #(SAVED + 64)]
    ldp     x23, x24, [sp, #(SAVED + 48)]
    ldp     x21, x22, [sp, #(SAVED + 32)]
    ldp     x19, x20, [sp, #(SAVED + 16)]
    ldp     x29, x30, [sp, #SAVED]
    add     sp, sp, #FRAME
    ret

    .globl  _main
    .p2align 4
_main:
    sub     sp, sp, #FRAME
    stp     x29, x30, [sp, #SAVED]
    add     x29, sp, #SAVED
    stp     x19, x20, [sp, #(SAVED + 16)]
    stp     x21, x22, [sp, #(SAVED + 32)]
    stp     x23, x24, [sp, #(SAVED + 48)]
    stp     x25, x26, [sp, #(SAVED + 64)]
    stp     x27, x28, [sp, #(SAVED + 80)]
    mov     w19, w0
    mov     x20, x1
    mov     w21, #1
Lmain_next_arg:
    cmp     w21, w19
    b.ge    Lmain_args_done
    ldr     x22, [x20, w21, sxtw #3]
    load_address x23, flag_table
Lmain_match_flag:
    ldr     x1, [x23]
    cbz     x1, Lmain_usage_error
    mov     x0, x22
    bl      _strcmp
    cbz     w0, Lmain_flag_found
    add     x23, x23, #FLAG_ENTRY_SIZE
    b       Lmain_match_flag
Lmain_flag_found:
    ldp     x8, x24, [x23, #8]
    cmp     x8, #FLAG_HELP
    b.eq    Lmain_help
    cmp     x8, #FLAG_BOOL
    b.ne    Lmain_flag_value
    mov     x9, #1
    str     x9, [x24]
    b       Lmain_arg_consumed
Lmain_flag_value:
    add     w21, w21, #1
    cmp     w21, w19
    b.ge    Lmain_usage_error
    ldr     x0, [x20, w21, sxtw #3]
    cmp     x8, #FLAG_STRING
    b.ne    Lmain_flag_number
    str     x0, [x24]
    b       Lmain_arg_consumed
Lmain_flag_number:
    mov     x25, x0
    add     x1, sp, #LOCAL_VALUE
    cmp     x8, #FLAG_FLOAT
    b.eq    Lmain_flag_float
    mov     w2, #10
    bl      _strtol
    tbnz    x0, #63, Lmain_usage_error
    str     x0, [x24]
    b       Lmain_flag_parsed
Lmain_flag_float:
    bl      _strtof
    str     s0, [x24]
Lmain_flag_parsed:
    ldr     x8, [sp, #LOCAL_VALUE]
    cmp     x8, x25
    b.eq    Lmain_usage_error
    ldrb    w9, [x8]
    cbnz    w9, Lmain_usage_error
Lmain_arg_consumed:
    add     w21, w21, #1
    b       Lmain_next_arg

Lmain_args_done:
    load_address options, option_values
    ldr     x8, [options, #OPT_MODEL]
    cbz     x8, Lmain_usage_error
    ldr     x8, [options, #OPT_CTX]
    cbz     x8, Lmain_usage_error
    ldr     x8, [options, #OPT_SEED]
    cmp     x8, #0
    csinc   x8, x8, xzr, ne
    str     x8, [options, #OPT_SEED]
    ldr     x8, [options, #OPT_PREFILL_BLOCK]
    sub     x9, x8, #1
    cmp     x9, #MAX_BLOCK
    b.hs    Lmain_usage_error
    ldr     x8, [options, #OPT_THREADS]
    cbnz    x8, Lmain_threads_known
    str     xzr, [sp, #LOCAL_VALUE]
    mov     x9, #4
    str     x9, [sp, #LOCAL_SIZE]
    load_address x0, sysctl_p_cores
    add     x1, sp, #LOCAL_VALUE
    add     x2, sp, #LOCAL_SIZE
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname
    ldr     w8, [sp, #LOCAL_VALUE]
    cmp     w0, #0
    csel    x8, x8, xzr, eq
    cmp     x8, #1
    csinc   x8, x8, xzr, hs
Lmain_threads_known:
    mov     x9, #MAX_THREADS
    cmp     x8, x9
    csel    x8, x8, x9, lo
    str     x8, [options, #OPT_THREADS]

    ldr     x0, [options, #OPT_MODEL]
    ldr     x1, [options, #OPT_CTX]
    bl      _model_load
    cbnz    x0, fatal
    ldr     x0, [options, #OPT_THREADS]
    bl      _pool_init
    load_address x8, error_threads
    cmp     w0, #0
    csel    x0, x8, xzr, ne
    cbnz    x0, fatal

    load_address ctx, _g_ctx
    ldr     token_buf, [ctx, #CTX_BUF_PROMPT]
    ldr     x8, [options, #OPT_CHAT]
    cbnz    x8, Lmain_chat
    ldr     x0, [options, #OPT_TOKENS]
    cbz     x0, Lmain_prompt_text
    mov     x1, token_buf
    bl      _tok_parse_csv
    b       Lmain_prompt_ready
Lmain_prompt_text:
    ldr     x0, [options, #OPT_PROMPT]
    mov     x1, token_buf
    ldr     x2, [options, #OPT_RAW]
    ldr     x3, [options, #OPT_THINK]
    bl      _tok_build_prompt
Lmain_prompt_ready:
    mov     x21, x0
    load_address x0, error_tokens
    tbnz    x21, #63, fatal
    load_address x0, error_empty
    cbz     x21, fatal
    load_address x0, error_too_long
    ldr     x8, [ctx, #CTX_SEQ]
    cmp     x21, x8
    b.hi    fatal
    mov     x0, x21
    bl      run_tokens
Lmain_quit:
    mov     w0, #0
    b       Lmain_return

Lmain_chat:
    mov     w0, #FD_STDERR
    load_address x1, chat_banner
    bl      _dprintf
    stp     xzr, xzr, [sp, #LOCAL_VALUE]
    ldr     x20, [options, #OPT_PROMPT]
    load_address x8, default_prompt
    cmp     x20, x8
    b.ne    Lchat_turn
Lchat_prompt:
    mov     w0, #FD_STDERR
    load_address x1, chat_prompt
    bl      _dprintf
    add     x0, sp, #LOCAL_VALUE
    add     x1, sp, #LOCAL_SIZE
    adrp    x8, ___stdinp@GOTPAGE
    ldr     x8, [x8, ___stdinp@GOTPAGEOFF]
    ldr     x2, [x8]
    bl      _getline
    cmp     x0, #0
    b.le    Lmain_quit
    ldr     x20, [sp, #LOCAL_VALUE]
    add     x9, x20, x0
Lchat_trim_tail:
    cmp     x9, x20
    b.eq    Lchat_prompt
    ldrb    w8, [x9, #-1]
    cmp     w8, #' '
    b.hi    Lchat_trim_head
    strb    wzr, [x9, #-1]!
    b       Lchat_trim_tail
Lchat_trim_head:
    ldrb    w8, [x20]
    cmp     w8, #' '
    b.hi    Lchat_command
    add     x20, x20, #1
    b       Lchat_trim_head
Lchat_command:
    load_address x21, command_table
Lchat_match:
    ldr     x1, [x21]
    cbz     x1, Lchat_turn
    mov     x0, x20
    bl      _strcmp
    cbz     w0, Lchat_command_found
    add     x21, x21, #CMD_ENTRY_SIZE
    b       Lchat_match
Lchat_command_found:
    ldr     x8, [x21, #8]
    cbz     x8, Lmain_quit
    cmp     x8, #CMD_CLEAR
    b.ne    Lchat_think
    str     xzr, [options, #OPT_CHAT_POS]
    ldr     x8, [ctx, #CTX_SEQ]
    load_address x1, chat_cleared
    b       Lchat_say
Lchat_think:
    sub     x8, x8, #CMD_NOTHINK
    str     x8, [options, #OPT_THINK]
    load_address x1, chat_mode
Lchat_say:
    str     x8, [sp, #VARARGS]
    mov     w0, #FD_STDERR
    bl      _dprintf
    b       Lchat_prompt
Lchat_turn:
    mov     x0, x20
    mov     x1, token_buf
    ldr     x2, [options, #OPT_RAW]
    ldr     x3, [options, #OPT_THINK]
    bl      _tok_build_prompt
    mov     x21, x0
    ldr     x9, [ctx, #CTX_SEQ]
    load_address x8, error_too_long
    load_address x1, format_error
    cmp     x21, x9
    b.hi    Lchat_say
    ldr     x8, [options, #OPT_CHAT_POS]
    cbz     x8, Lchat_run
    add     x8, x8, x21
    add     x8, x8, #CHAT_ROOM_TOKENS
    cmp     x8, x9
    b.lo    Lchat_run
    str     xzr, [options, #OPT_CHAT_POS]
    mov     w0, #FD_STDERR
    load_address x1, chat_full
    bl      _dprintf
Lchat_run:
    mov     x0, x21
    bl      run_tokens
    b       Lchat_prompt

Lmain_help:
    mov     w0, #FD_STDOUT
    load_address x1, format_string
    load_address x8, usage_text
    str     x8, [sp, #VARARGS]
    bl      _dprintf
    mov     w0, #0
    b       Lmain_return
Lmain_usage_error:
    mov     w0, #FD_STDERR
    load_address x1, format_string
    load_address x8, usage_text
    str     x8, [sp, #VARARGS]
    bl      _dprintf
    mov     w0, #1
    b       Lmain_return
Lmain_return:
    ldp     x27, x28, [sp, #(SAVED + 80)]
    ldp     x25, x26, [sp, #(SAVED + 64)]
    ldp     x23, x24, [sp, #(SAVED + 48)]
    ldp     x21, x22, [sp, #(SAVED + 32)]
    ldp     x19, x20, [sp, #(SAVED + 16)]
    ldp     x29, x30, [sp, #SAVED]
    add     sp, sp, #FRAME
    ret
