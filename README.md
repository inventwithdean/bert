# Oxidizing reranking

**BERT cross-encoder inference in pure Rust with custom SIMD kernels**

#### Runs on cpu via burn's flex backend
#### Custom SIMD via macerator and multicore processing via rayon

Here is the comparison of request latencies between this repo and `fastembed (0.10.0)`
- CPU: `i5-12400F` which has AVX2 support.
- Both use the same model in full precision at batch size of 16.
- Every request is around 30 query-doc pairs.

![](./images/latency_per_request_comparison.png)


| Percentile | `fastembed` (ms) | `Ours` (ms) | Lower Latency (Reduction) | Faster (Speedup) |
| :--- | :--- | :--- | :--- | :--- |
| **p50** | 46.2 | 44.0 | **4.76%** | **5.00%** |
| **p90** | 63.7 | 57.0 | **10.52%** | **11.75%** |
| **p99** | 84.0 | 76.3 | **9.17%** | **10.09%** |


**Check [fastembed_bench.py](./python/fastembed_bench.py) and [bench.rs](./src/bin/bench.rs)**


## Setup

The model expects weights in a `weights/` directory at the project root. Download from here: [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/main)
<br>
You need the following files from your desired cross-encoder model:

* `weights/config.json`
* `weights/tokenizer.json`
* `weights/model.safetensors`

## Usage

Run the standard binary to perform a sanity check. It evaluates a hardcoded query against two sample documents to verify output logits.

```
cargo run --release --bin bert
```

## Benchmarking

The project includes a benchmarking suite (`bench.rs`) to evaluate throughput, per-request latency, and per-document latency. It implements length-sorting within batches to minimize padding waste.

```
cargo run --release --bin bench -- --batch 16
```

### Benchmark Arguments

* `--batch`: Batch size for length-sorted inference (default: 16).

* `--warmup`: Number of warmup entries to process before timing (default: 20).

* `--limit`: Maximum number of dataset entries to evaluate.

---