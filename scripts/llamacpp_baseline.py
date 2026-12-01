# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["llama-cpp-python", "numpy"]
# ///
import argparse
import os
import time

import numpy as np
import llama_cpp
from llama_cpp import Llama

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def last_argmax(llm):
    return int(np.argmax(np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(llm.ctx, -1), shape=(llm.n_vocab(),))))


def run(llm, prompt, n):
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = llm.tokenize(text.encode(), add_bos=False, special=True)
    eos = {151645, 151643}
    llm.reset()
    t0 = time.perf_counter()
    llm.eval(ids)
    gen = [last_argmax(llm)]
    t1 = time.perf_counter()
    while len(gen) < n and gen[-1] not in eos:
        llm.eval([gen[-1]])
        gen.append(last_argmax(llm))
    t2 = time.perf_counter()
    return ids, gen, t1 - t0, t2 - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "Qwen3-0.6B-Q8_0.gguf"))
    ap.add_argument("--prompt", default="Explain how a CPU cache works in 3 concise sentences.")
    ap.add_argument("-n", type=int, default=128)
    ap.add_argument("--configs", default="cpu:1,cpu:10,metal:10")
    args = ap.parse_args()

    for cfg in args.configs.split(","):
        device, threads = cfg.split(":")
        llm = Llama(
            model_path=args.model,
            n_ctx=2048,
            n_batch=512,
            n_threads=int(threads),
            n_threads_batch=int(threads),
            n_gpu_layers=-1 if device == "metal" else 0,
            verbose=False,
        )
        run(llm, args.prompt, 8)
        ids, gen, t_pre, t_dec = run(llm, args.prompt, args.n)
        print(f"== llama.cpp {device} threads={threads} {os.path.basename(args.model)}")
        print("PROMPT_TOKENS:" + ",".join(map(str, ids)))
        print("GEN_TOKENS:" + ",".join(map(str, gen)))
        print(repr(llm.detokenize(gen).decode(errors="replace")))
        print(f"prefill: {len(ids)} tok in {t_pre * 1e3:.2f} ms ({len(ids) / t_pre:.2f} tok/s)")
        print(f"decode : {len(gen) - 1} tok in {t_dec * 1e3:.2f} ms ({(len(gen) - 1) / t_dec:.2f} tok/s)")
        del llm


if __name__ == "__main__":
    main()
