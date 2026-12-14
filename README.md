<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## This fork: vLLM on AMD Strix Halo (gfx1151)

This branch is upstream vLLM `main` plus a small set of commits for running Qwen3.8,
Flint, LFM2.5 and Inkling 2 models on a 128 GB Strix Halo APU. The gfx1151 kernels
themselves live out of tree in [libstrix](https://github.com/asf0/libstrix)
([docs & benchmarks](https://asf0.dev/libstrix/)), a vLLM
plugin. This branch carries only the changes that a plugin can't make:

- **Hybrid KV pages.** When a speculative drafter's per-token KV page is not a near
  multiple of the target's (int8 KV with per-head scales: 1040 and 2112 bytes on
  Qwen3.6-35B-A3B), hybrid blocks are sized for the drafter instead of the lcm, so GDN
  pages pay ~1.5% padding instead of 2x.
- **GDN under speculative decoding** (`--use-replayssm`). One GatedDeltaNet state per
  request instead of one per verification position: accepted tokens are replayed onto
  the checkpoint, bitwise identical to the per-slot path, with about 470 MB less state
  on Qwen3.8-27B at MTP k=2.
- **Qwen3.8-Flash-Next.** The 102 GB engram n-gram table is streamed from disk
  (`engram_config={"disk_offload": true}`), and the next chunk's rows are prefetched into
  the page cache. The model also gets a gfx1151 prefill path, and the
  hyper-connection up projection and QSA indexer are behind swappable ops for libstrix.
  See [docs/features/engram.md](docs/features/engram.md#running-qwen38-flash-next-on-gfx1151-with-libstrix).
- **Inkling 2.** Inkling 2 Small (upstream PR #67685) and Inkling 2 Mini (the looped
  model) on ROCm and RDNA: NVFP4/MXFP8 experts without FP8 hardware, gfx1151 attention
  launch shapes, DSpark drafting only the steps its batch-size schedule verifies, and
  hooks where libstrix swaps in its HIP kernels (expert GEMMs, prefill attention with
  in-kernel relative logits, the attention prologue's K/V convolutions). With libstrix,
  Inkling 2 Mini prefills 2.6-2.7k tok/s from 2.7k to 21.5k tokens and decodes 47 tok/s
  for one request (56 with DSpark), 94 / 155 tok/s total for 4 / 16; GSM8K 213-216 of 250.

Qwen3.8-Flash-Next AWQ W4A16 with libstrix, single stream, 16k prefill chunks, MTP 2:

| Prompt | Prefill tok/s | Decode tok/s |
|---|---|---|
| 5.6k | 1,539 | 43 |
| 26.9k | 1,617 | 43 |
| 100.5k | 1,572 | 40 |

Before this work, the same setup reached 684 to 806 tok/s prefill and about 18 tok/s
decode. Perplexity is 1.96 on wikitext-2.

A ready-made image with this branch, libstrix and ROCm 10.1 for gfx1151, plus one
compose recipe per tested model, is described in
[libstrix's Docker section](https://github.com/asf0/libstrix#docker):

```sh
docker pull ghcr.io/asf0/strix-vllm:latest
```

### Branches

- `dev`: upstream `main` plus the fork's commits, rebased onto upstream
  regularly (its history may be rewritten).
- `vX.Y.x`: release lines. Never rebased; they take fixes cherry-picked from
  `dev`.
- `strix/vX.Y.Z`: release tags. Immutable. The `strix/` prefix keeps them apart
  from upstream vLLM's own `vX.Y.Z` tags.
- `strix/sync-YYYY-MM-DD`: `dev` as it was before each upstream sync.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, Iluvatar CoreX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
vllm download-kernels  # precompiled kernels for faster startup
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)
