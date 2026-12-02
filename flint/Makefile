CC = clang
CFLAGS = -O2 -arch arm64 -Wall -Wextra
ASFLAGS =
LDFLAGS = -Wl,-x -Wl,-S
MODEL = models/flint
KERNEL_OBJS = build/matmul4.o build/math.o build/attn.o build/sample.o
TOK_OBJS = build/tokenizer.o build/pretok.o build/unicode_tables.o
GPU_LIBS = -framework Metal -framework Foundation -lobjc
ENGINE_OBJS = build/main.o build/load.o build/model.o build/serve.o build/threads.o build/prof.o build/gpu.o $(KERNEL_OBJS) $(TOK_OBJS)

.PHONY: all debug tok unicode test loadtest toktest pretoktest forwardtest servetest gputest check bench serve clean
all: build/asm-llm

debug:
	$(MAKE) -B build/asm-llm ASFLAGS=-g LDFLAGS=

build/asm-llm: $(ENGINE_OBJS)
	$(CC) -arch arm64 $(LDFLAGS) $(GPU_LIBS) -o $@ $(ENGINE_OBJS)

build/%.o: src/%.S src/defs.h
	mkdir -p build
	$(CC) -arch arm64 $(ASFLAGS) -c -o $@ $<

build/gpu.o: src/gpu.metal

tok: $(MODEL)/tokenizer.bin

$(MODEL)/tokenizer.bin: tools/tokidx.mjs $(MODEL)/tokenizer.json
	node tools/tokidx.mjs $(MODEL)

unicode:
	node tools/gen_unicode.mjs

test: build/test_matmul4 build/test_math
	build/test_matmul4
	build/test_math

build/test_matmul4: tests/test_matmul4.c build/matmul4.o
	$(CC) $(CFLAGS) -o $@ tests/test_matmul4.c build/matmul4.o

build/test_math: tests/test_math.c build/math.o build/attn.o build/sample.o
	$(CC) $(CFLAGS) -o $@ tests/test_math.c build/math.o build/attn.o build/sample.o

pretoktest: build/pretok_driver
	tests/pretok_test.sh

build/pretok_driver: tests/pretok_driver.c build/pretok.o build/unicode_tables.o
	$(CC) $(CFLAGS) -o $@ tests/pretok_driver.c build/pretok.o build/unicode_tables.o

forwardtest: build/forward_driver
	build/forward_driver $(MODEL) tests/fixtures 01

build/forward_driver: tests/forward_driver.c build/load.o build/model.o build/threads.o build/prof.o build/gpu.o $(KERNEL_OBJS)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/forward_driver.c build/load.o build/model.o build/threads.o build/prof.o build/gpu.o $(KERNEL_OBJS)

servetest: build/serve_driver $(MODEL)/tokenizer.bin
	node tests/serve_test.mjs

build/serve_driver: tests/serve_driver.c build/load.o build/model.o build/serve.o build/threads.o build/prof.o build/gpu.o $(KERNEL_OBJS) $(TOK_OBJS)
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/serve_driver.c build/load.o build/model.o build/serve.o build/threads.o build/prof.o build/gpu.o $(KERNEL_OBJS) $(TOK_OBJS)

loadtest: build/load_driver
	build/load_driver $(MODEL)

build/load_driver: tests/load_driver.c build/load.o
	$(CC) $(CFLAGS) -o $@ tests/load_driver.c build/load.o

toktest: build/tok_driver $(MODEL)/tokenizer.bin
	@fail=0; for f in tests/fixtures/tok/*.txt; do \
		build/tok_driver $(MODEL) $$f | cmp -s - $${f%.txt}.ids || { echo "FAIL $$f"; fail=1; }; \
	done; [ $$fail = 0 ] && echo "toktest ok"

build/tok_driver: tests/tok_driver.c $(TOK_OBJS)
	$(CC) $(CFLAGS) -o $@ tests/tok_driver.c $(TOK_OBJS)

gputest: build/gpu_driver
	build/gpu_driver $(MODEL)

build/gpu_driver: tests/gpu_driver.c build/load.o build/matmul4.o build/gpu.o
	$(CC) $(CFLAGS) $(GPU_LIBS) -o $@ tests/gpu_driver.c build/load.o build/matmul4.o build/gpu.o

build/logitcmp: tests/logitcmp.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

check: build/asm-llm
	scripts/check.sh

bench: build/asm-llm
	scripts/bench.sh

serve: build/asm-llm $(MODEL)/tokenizer.bin
	node server/server.mjs

clean:
	rm -rf build

