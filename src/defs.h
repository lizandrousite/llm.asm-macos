#ifndef DEFS_H
#define DEFS_H

#define Q8_BLOCK 32
#define Q8_BLOCK_SHIFT 5
#define Q8_SCALE_SHIFT 4
#define Q8_MAX 127

#define MATMUL_STEP 128
#define MAX_BLOCK 64
#define MAX_BLOCK_SHIFT 6
#define GROUP_PAIRS 4

#define EXP_LO -87.3365447504
#define EXP_HI 88.3762626647949

#define ASMBIN_MAGIC_LO 0x5341
#define ASMBIN_MAGIC_HI 0x4C4D
#define ASMBIN_VERSION 2
#define FLAG_FP16_SCALES_BIT 2

#define HDR_VERSION 4
#define HDR_DIM 8
#define HDR_HIDDEN 12
#define HDR_N_LAYERS 16
#define HDR_N_HEADS 20
#define HDR_N_KV_HEADS 24
#define HDR_HEAD_DIM 28
#define HDR_VOCAB 32
#define HDR_MAX_SEQ 36
#define HDR_RMS_EPS 40
#define HDR_ROPE_THETA 44
#define HDR_EOS_1 48
#define HDR_EOS_2 52
#define HDR_HT_MASK 56
#define HDR_FLAGS 60
#define HDR_OFF_TOKENIZER 64
#define HDR_OFF_EMBED 72
#define HDR_OFF_LAYERS 80
#define HDR_LAYER_STRIDE 88
#define HDR_OFF_FINAL_NORM 96
#define HDR_FILE_SIZE 104
#define HDR_SIZE 128

#define TOKHDR_BYTE_TO_TOK 0
#define TOKHDR_OFFSETS 8
#define TOKHDR_BYTES 16
#define TOKHDR_HT 24

#define HT_KEY 0
#define HT_MERGED 8
#define HT_RANK 12
#define HT_ENTRY_SHIFT 4
#define HT_HASH_SHIFT 45
#define HT_FIB_W0 0x7C15
#define HT_FIB_W1 0x7F4A
#define HT_FIB_W2 0x79B9
#define HT_FIB_W3 0x9E37

#define TOK_USER 872
#define TOK_ASSISTANT 77091
#define TOK_NL 198
#define TOK_NL2 271
#define TOK_IM_START 151644
#define TOK_IM_END 151645
#define TOK_THINK_START 151667
#define TOK_THINK_END 151668
#define MAX_PROMPT_TOKENS 8192
#define CHAT_PREFIX_TOKENS 3
#define CHAT_SUFFIX_TOKENS 9
#define CHAT_THINK_TOKENS 4
#define CHAT_RESERVED_TOKENS 16
#define CHAT_ROOM_TOKENS 64

#define CTX_BASE 0
#define CTX_DIM 8
#define CTX_HIDDEN 16
#define CTX_N_LAYERS 24
#define CTX_N_HEADS 32
#define CTX_N_KV_HEADS 40
#define CTX_HEAD_DIM 48
#define CTX_VOCAB 56
#define CTX_SEQ 64
#define CTX_EOS_1 72
#define CTX_EOS_2 80
#define CTX_HT_MASK 88
#define CTX_Q_DIM 96
#define CTX_KV_DIM 104
#define CTX_GROUP 112
#define CTX_RMS_EPS 120
#define CTX_ATT_SCALE 128
#define CTX_BYTE_TO_TOK 136
#define CTX_TOK_OFFSETS 144
#define CTX_TOK_BYTES 152
#define CTX_HT 160
#define CTX_EMBED 168
#define CTX_LAYERS 176
#define CTX_LAYER_STRIDE 184
#define CTX_FINAL_NORM 192
#define CTX_LOFF_QKV 200
#define CTX_LOFF_O 208
#define CTX_LOFF_GATE_UP 216
#define CTX_LOFF_DOWN 224
#define CTX_KV_HEAD_BYTES 232
#define CTX_KV_LAYER_BYTES 240
#define CTX_MM_OUT_STRIDE 248
#define CTX_MM_W 256
#define CTX_MM_OUT 264
#define CTX_MM_K 272
#define CTX_POS 280
#define CTX_LAYER_K 288
#define CTX_LAYER_V 296
#define CTX_BUF_X 304
#define CTX_BUF_XB 312
#define CTX_BUF_QKV 320
#define CTX_BUF_ATT 328
#define CTX_BUF_GATE_UP 336
#define CTX_BUF_LOGITS 344
#define CTX_BUF_XQ 352
#define CTX_BUF_XS 360
#define CTX_ROPE_COS 368
#define CTX_ROPE_SIN 376
#define CTX_INV_FREQ 384
#define CTX_BUF_XP 392
#define CTX_BUF_PROMPT 400
#define CTX_BUF_GEN 408
#define CTX_KV_K 416
#define CTX_KV_V 424
#define CTX_BUF_PROBS 432
#define CTX_BUF_SP 440
#define CTX_BLOCK_N 448
#define CTX_MM_SRC 456
#define CTX_MM_SRC_STRIDE 464
#define CTX_OP_W 472
#define CTX_SIZE 480
#define CTX_ARENA_FIRST CTX_BUF_X
#define CTX_ARENA_SLOTS 18

#define ARENA_ALIGN 128
#define CACHE_LINE 128
#define CACHE_LINE_SHIFT 7

#define JOB_FN 0
#define JOB_ARG 8
#define JOB_TOTAL 16
#define JOB_CHUNK 24
#define JOB_WORKERS 32
#define JOB_RANGE 40
#define SLOT_BUSY 8

#define POOL_PROF_ON 0
#define POOL_PROF_WAIT 8

#define PROF_EMBED 0
#define PROF_ROPE_TABLE 1
#define PROF_RMSNORM 2
#define PROF_QKV 3
#define PROF_QKNORM_ROPE 4
#define PROF_KV_STORE 5
#define PROF_ATTENTION 6
#define PROF_O_PROJ 7
#define PROF_RESIDUAL 8
#define PROF_GATE_UP 9
#define PROF_SILU 10
#define PROF_DOWN 11
#define PROF_FINAL_NORM 12
#define PROF_LM_HEAD 13
#define PROF_SAMPLING 14
#define PROF_OUTPUT 15
#define PROF_OPS 16
#define PROF_LAST_TICK 0
#define PROF_LAST_WAIT 8
#define PROF_ENTRIES 16
#define PROF_ENTRY 32
#define PROF_ENTRY_SHIFT 5
#define PROF_TICKS 0
#define PROF_CALLS 8
#define PROF_WAIT 16
#define PROF_BYTES 24

#define MAX_THREADS 64
#define POOL_SPIN_ITERS 0x10000
#define POOL_CHUNKS_PER_RANGE_SHIFT 2
#define POOL_MAX_CHUNK 1024
#define QOS_USER_INTERACTIVE 0x21
#define WAKE_WORD_SIZE 4

#define ALIGN_ROWS 2
#define ALIGN_HEADS 1

#define DEFAULT_MAX_NEW 128
#define DEFAULT_CTX 2048
#define DEFAULT_TOPP 0.95
#define DEFAULT_SEED 42

#define XORSHIFT_A 12
#define XORSHIFT_B 25
#define XORSHIFT_C 27
#define XORSHIFT_MULT_W0 0xDD1D
#define XORSHIFT_MULT_W1 0x4F6C
#define XORSHIFT_MULT_W2 0xF491
#define XORSHIFT_MULT_W3 0x2545
#define UNIFORM_BITS 24
#define TOPP_FULL_EPS 1.0e-5

#define SYS_O_RDONLY 0
#define SYS_SEEK_END 2
#define SYS_PROT_READ 1
#define SYS_PROT_READ_WRITE 3
#define SYS_MAP_PRIVATE 2
#define SYS_MAP_ANON_PRIVATE 0x1002
#define SYS_CLOCK_UPTIME_RAW 8
#define FD_STDOUT 1
#define FD_STDERR 2

#ifdef __ASSEMBLER__
.macro load_address reg, symbol
    adrp    \reg, \symbol@PAGE
    add     \reg, \reg, \symbol@PAGEOFF
.endm

.macro prof_lap op
    mov     w0, #\op
    bl      _prof_lap
.endm
#endif

#endif
