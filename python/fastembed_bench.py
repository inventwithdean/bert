"""Benchmark fastembed's cross-encoder (ONNX Runtime) on a data.jsonl.gz file.

Same protocol as the Rust bench: one request scores a query against every
document of its entry (positive + negative). The first `--warmup` entries run
first and are not timed, then `--limit` entries are timed.

What we used (full dataset):
  python fastembed_bench.py --data data/data.jsonl.gz --limit 3978 --batch-size 16
"""

import argparse
import gzip
import json
import math
import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Time fastembed's reranker on a dataset of {query, positive, negative} lines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default="data/data.jsonl.gz", help="dataset file (.jsonl or .jsonl.gz)")
    parser.add_argument("--limit", type=int, default=100, help="number of requests to time")
    parser.add_argument("--batch-size", type=int, default=16, help="documents per model call")
    parser.add_argument("--warmup", type=int, default=20, help="requests run first, not timed")
    parser.add_argument("--runs", type=int, default=1, help="how many times to repeat the timed requests")
    parser.add_argument("--model", default=MODEL, help="fastembed model name")
    parser.add_argument("--cache-dir", default=None, help="folder holding the downloaded model")
    return parser.parse_args()


def load_entries(path):
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stats(values):
    values = sorted(values)
    at = lambda p: values[round((len(values) - 1) * p)]
    return at(0.0), at(0.5), at(0.9), at(0.99), values[-1]


def rerank(model, entry, batch_size):
    documents = entry["positive"] + entry["negative"]
    # rerank() is lazy: the work happens while the generator is consumed.
    return list(model.rerank(entry["query"], documents, batch_size=batch_size))


def main():
    args = parse_args()
    entries = load_entries(args.data)
    if args.limit > len(entries):
        raise SystemExit(f"--limit {args.limit} is more than the {len(entries)} entries in {args.data}")

    model = TextCrossEncoder(model_name=args.model, cache_dir=args.cache_dir)
    inner = model.model
    session = inner.model
    options = session.get_session_options()
    print(f"model: {inner.model_description.model} | file: {inner.model_description.model_file}")
    print(f"providers: {session.get_providers()} | intra-op threads: {options.intra_op_num_threads} | inter-op: {options.inter_op_num_threads}")
    print(f"\ndataset: {args.data} | {args.limit} entries, batch_size={args.batch_size}, warmup={args.warmup}")

    start = time.perf_counter()
    for entry in entries[: args.warmup]:
        rerank(model, entry, args.batch_size)
    print(f"warmup: {args.warmup} entries in {(time.perf_counter() - start) * 1e3:.1f} ms")

    for run in range(1, args.runs + 1):
        request_ms = []
        checksum = 0.0
        start_all = time.perf_counter()
        for entry in entries[: args.limit]:
            start = time.perf_counter()
            scores = rerank(model, entry, args.batch_size)
            request_ms.append((time.perf_counter() - start) * 1e3)
            # Same checksum as the Rust bench: the sum of the sigmoid of every score.
            checksum += sum(1.0 / (1.0 + math.exp(-score)) for score in scores)
        wall = time.perf_counter() - start_all

        lo, p50, p90, p99, hi = stats(request_ms)
        if args.runs > 1:
            print(f"\n--- run {run} of {args.runs} ---")
        print(f"wall clock:  {wall:.2f}s for {args.limit} requests")
        print(f"throughput:  {args.limit / wall:.1f} requests/s")
        print("Per-request latency")
        print(f"  min: {lo:.4f}ms  p50: {p50:.4f}ms  p90: {p90:.4f}ms  p99: {p99:.4f}ms  max: {hi:.4f}ms")
        print(f"checksum:    {checksum:.4f} ({checksum:.9f})")


if __name__ == "__main__":
    main()
