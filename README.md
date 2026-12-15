# tgghzyh

I work on LLM inference, with a focus on request scheduling, GPU kernels, and collective communication.

## Selected upstream contributions

### vLLM

- Fixed pipeline-parallel loading and generation for LongCat-Flash-Lite by keeping n-gram embeddings on the first stage and passing intermediate tensors to later stages. [#66763](https://github.com/vllm-project/vllm/pull/66763)
- Fixed the scheduler so an external encoder-cache hit can run in the same step as a local image that exhausts the encoder compute budget. [#68866](https://github.com/vllm-project/vllm/pull/68866)
- Fixed pipeline-parallel inference in the Transformers backend by passing received hidden states directly to the next stage's first decoder layer. [#67648](https://github.com/vllm-project/vllm/pull/67648)
- Bounded the number of finished hypotheses retained between online beam-search steps. For one Dolly request with beam width 4, the peak fell from 36 to 4. [#66841](https://github.com/vllm-project/vllm/pull/66841)

### NVIDIA NCCL

| Branch | NCCL4Py change | PR | Upstream commit |
| --- | --- | --- | --- |
| `dev` | Reduced host overhead for small reductions by reusing buffer metadata and caching dtype lookups. | [#2609](https://github.com/NVIDIA/nccl/pull/2609) | [`f84202b`](https://github.com/NVIDIA/nccl/commit/f84202b0fd8876e6ec06dd570f27044c5bac364b) |
| `dev` | Skipped PyTorch and CuPy imports for collectives on raw CUDA buffers. | [#2610](https://github.com/NVIDIA/nccl/pull/2610) | [`27a903f`](https://github.com/NVIDIA/nccl/commit/27a903ff2b21a12c615f385408d66cbb86b7ceed) |
| `staging` | Converted NumPy multipliers to the requested reduction dtype before creating a `PreMulSum` operator. | [#2618](https://github.com/NVIDIA/nccl/pull/2618) | [`d5da29b`](https://github.com/NVIDIA/nccl/commit/d5da29bc134d801a85ed99d62aa2fb6afe474a85) |
| `staging` | Released host scalar references after `PreMulSum` creation so a NumPy view no longer keeps its backing array alive. | [#2678](https://github.com/NVIDIA/nccl/pull/2678) | [`95c462e`](https://github.com/NVIDIA/nccl/commit/95c462e6e88481ee0f96aae40a5d7862ff72f823) |

### SGLang

- Fixed 32-bit offset overflow in Mamba2 packed prefill so long batches read the correct rows. [#51285](https://github.com/sgl-project/sglang/pull/51285)
- Fixed Mamba2 state indexing during speculative verification by using the intermediate buffer's actual batch stride in the Triton kernel. [#51164](https://github.com/sgl-project/sglang/pull/51164)

### PyTorch

- Fixed NCCL2 `gather_single` for multidimensional tensors, with regression tests for 2D and channels-last inputs. [#205316](https://github.com/pytorch/pytorch/pull/205316) · [Mainline commit](https://github.com/pytorch/pytorch/commit/e47f90e068a41e5fc8d253e7bcf8c84b56b23e79)

### Hugging Face Transformers

- Skipped full-vocabulary allocations in prompt lookup decoding when no logits processors are active. On an A10 with Qwen2.5-1.5B-Instruct, median paired generation latency fell 1.63% with identical output tokens. [#51250](https://github.com/huggingface/transformers/pull/51250)

### Other merged contributions

- **bitsandbytes** — Removed a full copy of the scale table from 4-bit embedding lookups. On an A10 with a 65,536 × 4,096 NF4 table, median single-token lookup time fell from 263 to 104 µs. [#2128](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/2128)
- **SageAttention** — Fixed the `sageattn` dispatcher so all four backends honor `smooth_k=False` during key quantization. [#412](https://github.com/thu-ml/SageAttention/pull/412)
- **faster-whisper** — Removed a redundant float32 audio copy [#1700](https://github.com/SYSTRAN/faster-whisper/pull/1700) and fixed batched transcription for audio exactly one window long with voice activity detection disabled [#1701](https://github.com/SYSTRAN/faster-whisper/pull/1701).

![A courier carries a GPU through three animated diagrams showing causal attention during prefill, KV cache reuse, and continuous batching.](./assets/inference-cafe.webp)

![Three blue whales follow a winding path through my GitHub contribution calendar, collecting each highlighted square.](./assets/contribution-swim.webp)
