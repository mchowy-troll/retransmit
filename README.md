# retrANSMIT

**Lossless BF16 weight compression for GPU inference in llama.cpp.**

**retrANSMIT reduces the GPU memory required to store BF16 model weights by approximately 30%, without quantization or loss of precision.**

Model weights are **compressed on the GPU during model loading and remain compressed in VRAM throughout inference**. 
Custom CUDA kernels reconstruct the original BF16 values as they are needed for computation.

Every bit of every compressed weight is preserved.

A model with 24 GB of BF16 weights requires approximately 17 GB of GPU memory to store those weights with retrANSMIT enabled.

- Lossless, bit-exact BF16 weight compression.
- No quantization or reduction in weight precision.
- On-the-fly decompression integrated into CUDA compute kernels.
- No need to store a full decompressed copy of the weights in VRAM.
- Standard BF16 GGUF files - no offline conversion required.
- Support for dense and Mixture-of-Experts (MoE) models.
- Integration with llama.cpp.

## How it works

retrANSMIT changes how model weights are stored and accessed on the GPU, rather than changing their numerical representation.

The process consists of three stages: lossless compression during model loading, storage in compressed form in GPU memory, and on-the-fly decoding during inference.

![How retrANSMIT works](docs/how-it-works.png)

### 1. Lossless BF16 compression

A BF16 value consists of 16 bits:

| Component | Bits | Storage |
|---|---:|---|
| Sign | 1 | Unchanged |
| Exponent | 8 | Entropy-coded |
| Mantissa | 7 | Unchanged |

The exponent distribution of neural network weights is generally non-uniform, making it suitable for entropy coding.

retrANSMIT separates the exponent bits from the sign and mantissa bits and encodes pairs of exponents using range Asymmetric Numeral Systems (rANS).

A separate entropy model is constructed for each weight matrix:

- The 128 most frequent exponent pairs are assigned individual symbols.
- Less frequent pairs are represented using an escape symbol and encoded with a separate single-exponent model.
- Sign and mantissa bits are stored unchanged.

For MoE weight tensors, each expert matrix is compressed independently.

The compressed representation consists of the encoded exponent streams, unmodified sign and mantissa bits, indexing metadata, and a decoding lookup table.

Decoding reconstructs the original 16-bit BF16 representation exactly. No rounding, approximation, or quantization is involved.

### 2. Model loading and GPU storage

retrANSMIT works directly with standard BF16 GGUF models through the llama.cpp model loader.

When compression is enabled, eligible BF16 weight matrices destined for the CUDA backend are compressed during loading.

Each matrix is processed on the GPU in three passes:

1. **Histogram and model construction.** CUDA kernels analyze the distribution of exponent pairs and construct the rANS entropy model.
2. **Encoded size calculation.** The encoder determines the size and layout of the compressed streams.
3. **Encoding and packing.** CUDA kernels encode the exponent pairs and write the final compressed representation.

The original weights are transferred from host memory to the GPU in portions of approximately 8 MiB. The same temporary buffer is reused across the three passes.

The entire uncompressed matrix does not need to be resident on the GPU at any point during compression. Temporary device memory used for compression is limited to 64 MiB per tensor.

Once compression is complete, temporary allocations are released. Only the compressed representation and the metadata required for decoding remain in VRAM.

The original GGUF file is not modified.

### 3. On-the-fly decoding during inference

retrANSMIT uses two CUDA execution paths depending on the size of the matrix multiplication.

#### Token generation - fused decoding and matrix-vector multiplication

During token generation, retrANSMIT uses a modified version of the llama.cpp CUDA matrix-vector multiplication kernel.

Rather than loading raw BF16 weights from GPU memory, the kernel:

1. Reads the compressed exponent streams and the corresponding sign and mantissa bits.
2. Decodes exponent pairs using the rANS lookup table.
3. Reconstructs the original BF16 weights.
4. Immediately uses the reconstructed values in the matrix-vector multiplication.

Each CUDA warp processes 32 independent rANS streams, one per thread.

Decoding is fused into the computation kernel. The reconstructed weights are consumed directly by the computation without writing a decompressed weight matrix back to global GPU memory.

This path is also used for supported multiplications with up to eight activation columns.

#### Prompt processing - row decoding and cuBLAS

Larger matrix multiplications, typically encountered during prompt processing, use a separate CUDA row-decoding kernel followed by cuBLAS.

1. The decoding kernel reconstructs a portion of the weight matrix into a temporary BF16 buffer.
2. cuBLAS performs matrix multiplication using the decoded weights.
3. The buffer is reused for subsequent portions of the matrix.

The temporary weight decoding buffer is limited to 64 MiB, independently of the total matrix size.

This allows retrANSMIT to use cuBLAS for larger matrix multiplications while keeping the persistent weight representation compressed.

Both execution paths also support eligible MoE expert matrices.

## GPU memory savings

![Weight memory reduction](docs/memory-savings.png)

| Model | Original weights | Compressed weights | Memory saved |
|---|---:|---:|---:|
| Qwen3.5-4B | 8.4 GB | 5.8 GB | 2.6 GB (31%) |
| Apertus-8B | 15.0 GB | 10.2 GB | 4.9 GB (32%) |
| Gemma 4 12B | 23.8 GB | 16.3 GB | 7.6 GB (32%) |
| Mellum 2.1 12B (MoE) | 23.9 GB | 16.9 GB | 6.9 GB (29%) |

Weights and savings are rounded separately to the nearest 0.1 GB.

These figures describe memory used for model weights, not total inference VRAM usage. KV cache, activations, compute buffers, and other runtime allocations are separate.

## Inference performance

Measured on an NVIDIA GeForce RTX 5090.

Performance is expressed as a percentage of standard llama.cpp throughput with compression disabled. Higher is better; 100% represents the uncompressed baseline.

| Model | Token generation | Prompt 512 | Prompt 2048 |
|---|---:|---:|---:|
| Qwen3.5-4B | 70% | 77% | 93% |
| Apertus-8B | 70% | 70% | 88% |
| Gemma 4 12B | 72% | 69% | 84% |
| Mellum 2.1 12B (MoE) | 66% | 58% | 84% |

Lossless compression introduces additional GPU computation for weight decoding.

In the tested models:

- Weight memory usage is reduced by 29–32%.
- Token generation retains 66–72% of the original throughput.
- Processing a 512-token prompt retains 58–77% of the original throughput.
- Processing a 2048-token prompt retains 84–93% of the original throughput.

Model loading also takes longer because the weights must be compressed before inference begins. The additional loading time is a few seconds for most tested models and approximately 40 seconds for Mellum.

The trade-off is reduced GPU memory consumption in exchange for compression and decoding overhead, rather than reduced weight precision.

## Numerical correctness

retrANSMIT is a lossless compression system, not a quantization method.

The decoded weights are bit-for-bit identical to the original BF16 weights. The codec preserves all exponent, sign, and mantissa bits.

In token generation tests, the tested dense models produced identical generated text to standard llama.cpp.

Bit-exact weight reconstruction should be distinguished from bit-exact inference results across all execution paths, since different floating-point computation paths may introduce differences in arithmetic results.

## Requirements

- Linux.
- Git and CMake.
- CUDA 13.x toolkit.
- NVIDIA GPU with compute capability 12.0 (`sm_120a`).
- A BF16 GGUF model.
- llama.cpp b12900.

Other GPU architectures have not been tested.

## Prebuilt binaries

Every GitHub release includes two downloads in its assets:

- a ready-to-use build of llama.cpp with retrANSMIT integrated, for Linux x64 and NVIDIA RTX 50-series GPUs (compute capability 12.0);
- the matching CUDA runtime libraries, as a separate archive.

Extract both archives into the same directory and run the programs from there, for example `./llama-server -m model-BF16.gguf --compression on`. No compilation is needed. The prebuilt binaries require an NVIDIA driver that supports CUDA 13.5.

## Build

retrANSMIT is integrated into llama.cpp through a patch to its CUDA backend and model-loading infrastructure.

The included patch targets a clean llama.cpp b12900 checkout.

Replace `/path/to/retransmit` with the path to your retrANSMIT checkout.

```sh
cd llama.cpp
cp -a /path/to/retransmit ./retransmit
git apply retransmit/patches/llama.cpp-b12900.patch
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

## Usage

Compression is disabled by default.

Use `--compression on` to enable lossless weight compression when loading a model.

### Interactive inference

```sh
./build/bin/llama-cli -m model-BF16.gguf --compression on
```

### Inference server

```sh
./build/bin/llama-server -m model-BF16.gguf --compression on
```

### Benchmarking

Compare inference with and without compression:

```sh
./build/bin/llama-bench -m model-BF16.gguf --compression off,on
```

### Environment variable

For `llama-cli` and `llama-server`, compression can also be enabled through:

```sh
export LLAMA_ARG_COMPRESSION=on
```

An explicit command-line compression flag overrides the environment variable.

## Limitations

Compression applies only to eligible BF16 weights assigned to the CUDA backend.

- Other weight types remain unchanged.
- The input token embedding table is kept by llama.cpp in system RAM and is not compressed. The GPU copy used as the output layer is compressed.
- KV cache and activations are not compressed by retrANSMIT.
- `--split-mode layer` is supported.
- `--split-mode row` and `--split-mode tensor` are unsupported when compression is enabled.
- The current implementation targets supported CUDA matrix multiplication paths and is not a general-purpose compressed tensor backend.

## Source code

| Directory | Description |
|---|---|
| `src/core/` | BF16 representation, rANS entropy model, encoding, decoding, and compressed stream format. |
| `src/kernels/` | CUDA matrix-vector multiplication kernels with integrated weight decoding. |
| `src/integration/` | Chunked weight compression, GPU memory management, and expert matrix support. |
| `patches/` | Integration with the llama.cpp CUDA backend and model loader. |
| `tests/` | Codec, decoding, computation kernel, and integration tests. |

## License

MIT, by [Marcin Gluziński](https://github.com/mchowy-troll).

The separation of BF16 exponents from sign and mantissa bits follows the approach used in DietGPU. 
The fused matrix-vector multiplication kernel is based on the llama.cpp CUDA implementation.

See [LICENSE](LICENSE) and the [DietGPU](LICENSES/DietGPU.txt) and [llama.cpp/ggml](LICENSES/llama.cpp.txt) notices in `LICENSES/`.
