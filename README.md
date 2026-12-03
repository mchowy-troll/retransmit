# retrANSMIT

Lossless BF16 weight compression reduces GPU weight memory by 31% for Qwen3.5-4B, 32% for Apertus-8B, 32% for Gemma 4 12B, and 29% for Mellum 12B.

## What it is

retrANSMIT provides lossless compression of BF16 weights for llama.cpp on NVIDIA GPUs. Eligible weights stay compressed in VRAM. During token generation, threads decode the weights they need inside the original llama.cpp matrix-vector kernel. During prompt processing, the CUDA backend decodes rows into a buffer of at most 64 MiB and multiplies them with cuBLAS.

## Results

Measured with llama.cpp b12900, CUDA 13.5, and the RTX 5090 and RTX 5060 Ti. Paired values show **vanilla → compressed**. Throughput is the median of three interleaved runs. Total GPU memory is peak MiB, with savings in decimal GB; RTX 5060 Ti figures include desktop usage.

| Model / GPU | GPU weights (MiB) | Weights reduction | TG128 (tok/s) | PP512 (tok/s) | PP2048 (tok/s) | Total GPU memory used (weights + KV cache + buffers), PP512/TG128 | Total GPU memory used (weights + KV cache + buffers), PP2048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B / RTX 5090 | 8023.67 → 5539.58 | −31% | 162.98 → 114.32 | 17499.08 → 13548.37 | 18147.90 → 16905.87 | 9290 → 7140 (2.25 GB saved) | 10876 → 8740 (2.24 GB saved) |
| Apertus-8B-Instruct-2509 / RTX 5090 | 14337.05 → 9704.86 | −32% | 99.30 → 69.32 | 11716.45 → 8159.11 | 11300.77 → 9984.63 | 15382 → 10902 (4.70 GB saved) | 16508 → 12028 (4.70 GB saved) |
| Gemma 4 12B IT / RTX 5090 | 22712.94 → 15497.71 | −32% | 61.59 → 44.15 | 7143.31 → 4901.03 | 6964.87 → 5828.46 | 24118 → 17670 (6.76 GB saved) | 26302 → 19858 (6.76 GB saved) |
| Mellum 2.1 12B-A2.5B Thinking / RTX 5090 | 22750.28 → 16163.93 | −29% | 245.85 → 163.02 | 10118.65 → 5856.59 | 11998.93 → 10084.92 | 23706 → 18252 (5.72 GB saved) | 24728 → 19272 (5.72 GB saved) |
| Qwen3.5-4B / RTX 5060 Ti | 8023.67 → 5539.58 | −31% | 46.32 → 34.68 | 4685.08 → 3551.51 | 4394.90 → 4116.47 | 11896 → 9863 (2.13 GB saved) | 13403 → 11444 (2.05 GB saved) |

TG128 measures generation of 128 tokens. PP512 and PP2048 measure prompt processing at the indicated token counts.

The totals include the conversation's KV cache and working buffers; during model loading, retrANSMIT uses at most the model weights plus 64 MiB of temporary GPU memory.

## Correctness

Generation logits were bit-identical to vanilla llama.cpp for the tested dense models (Qwen, Apertus, and Gemma). For Mellum, the logits were bit-identical to a reference using the original llama.cpp vector kernel. Vanilla llama.cpp uses that vector kernel for BF16 experts only with BF16 activations.

Perplexity measures how well the model predicts text (lower is better); differences come from cuBLAS summing in a different order when weights are decoded in chunks, and the weights themselves are lossless.

Perplexity was within 0.5% of vanilla in all five configurations:

| Model / GPU | Perplexity (vanilla → compressed) | Absolute relative difference |
|---|---:|---:|
| Qwen3.5-4B / RTX 5090 | 8.4088 → 8.4088 | 0% |
| Apertus / RTX 5090 | 10.6250 → 10.6241 | 0.0085% |
| Gemma / RTX 5090 | 86.8742 → 87.3025 | 0.4930% |
| Mellum / RTX 5090 | 7.1293 → 7.1121 | 0.2413% |
| Qwen3.5-4B / RTX 5060 Ti | 8.4106 → 8.4106 | 0% |

## Requirements

- Linux, Git, CMake, and the CUDA 13.x toolkit.
- NVIDIA GPU with compute capability 12.0 (`sm_120a`). Other architectures were not tested.
- A BF16 GGUF model.

## Build

The patch is for a clean llama.cpp b12900 checkout. Replace `/path/to/retransmit` with the path to your retrANSMIT checkout.

```sh
cd llama.cpp
cp -a /path/to/retransmit ./retransmit
git apply retransmit/patches/llama.cpp-b12900.patch
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

## Usage

Add `--compression on` to `llama-cli`, `llama-server`, or `llama-bench`. Without the flag, compression is off by default.

## Limitations

- Compression applies to eligible BF16 weights on CUDA only. Other weight types are unchanged. The input token embedding table is kept by llama.cpp in system RAM, not on the GPU, so it is left unchanged; the GPU copy used as the output layer is compressed.
- With compression enabled, `--split-mode row` and `--split-mode tensor` are unsupported. `--split-mode layer` is supported.
- Loading takes longer. Median startup-to-ready times on RTX 5090 were 0.782 → 3.424 s (Qwen), 1.138 → 4.059 s (Apertus), 1.715 → 6.554 s (Gemma), and 1.615 → 43.145 s (Mellum). On RTX 5060 Ti, Qwen took 1.759 → 6.604 s.
- Compared with vanilla across the measured configurations, TG128 throughput fell by 25–34%, PP512 by 23–42%, and PP2048 by 6–16%. See the results table for absolute values.

## How it works

Each BF16 weight is split into its exponent and the remaining bits. Pairs of exponents are encoded with rANS using one model per matrix: the 128 most frequent pairs have their own symbols, and other pairs use an escape symbol. The remaining BF16 bits are stored unchanged. Each warp has 32 streams laid out for the threads of the original kernel.

## License and attribution

MIT, by [Marcin Gluziński](https://github.com/mchowy-troll). See [LICENSE](LICENSE) and the [DietGPU](LICENSES/DietGPU.txt) and [llama.cpp/ggml](LICENSES/llama.cpp.txt) notices in `LICENSES/`.
