---
license: apache-2.0
base_model: sanghwa-na/bobcat-1.3
base_model_relation: quantized
library_name: transformers
language:
- en
- ko
pipeline_tag: zero-shot-classification
tags:
- typed-decisions
- fp8
- compressed-tensors
- vllm
- classification
- guardrails
---

# Bobcat 1.3 FP8

[Bobcat 1.3](https://huggingface.co/sanghwa-na/bobcat-1.3) · [Code on GitHub](https://github.com/foxl-ai/bobcat)

**Update (2026-10-14):** Bobcat 1.3 is in the #3 group (tied) on the
[Jev Decision Index 0.3.2](https://huggingface.co/spaces/multimodalart/jev-decision-index?model=bobcat-1.3)
Full score, at 62.8 against Jev's 60.1 on the same cases. The maintainers served the BF16 weights
of [sanghwa-na/bobcat-1.3](https://huggingface.co/sanghwa-na/bobcat-1.3) in FP8 at load, not this
checkpoint; the details are on that card.

A pre-quantized FP8 checkpoint of [Bobcat 1.3](https://huggingface.co/sanghwa-na/bobcat-1.3), the
typed-decision model Bobcat on Gemma 4 31B: you send a state and questions whose answers you name,
and it returns a probability for every answer you named; it never generates text. **Evaluation,
training data, limitations and the full license notes are on the main card,
[sanghwa-na/bobcat-1.3](https://huggingface.co/sanghwa-na/bobcat-1.3).**

This repository, `sanghwa-na/bobcat-1.3-fp8`, is the BF16 weights of
[sanghwa-na/bobcat-1.3](https://huggingface.co/sanghwa-na/bobcat-1.3) quantized to FP8
(33.3 GB, FP8_DYNAMIC): float8_e4m3fn weights with one scale per output channel, activations
quantized per token at run time, in the compressed-tensors format that vLLM loads as it is.

## Serve

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"   # uv
git clone https://github.com/foxl-ai/bobcat && cd bobcat
export UV_PYTHON_PREFERENCE=only-managed
uv venv --python 3.12 .venv-serve
uv pip install --no-config --python .venv-serve/bin/python vllm==0.30.0 fastapi uvicorn scipy jinja2 \
  "tokenizers>=0.21" huggingface_hub typesafe-sdk==0.7.1
export PYTHONPATH=$PWD/src PY=.venv-serve/bin/python

$PY -c "from huggingface_hub import snapshot_download as s; s('sanghwa-na/bobcat-1.3-fp8', local_dir='bobcat-1.3-fp8')"
VLLM_USE_FLASHINFER_SAMPLER=0 $PY -m bobcat.flash_server --engine vllm --model bobcat-1.3-fp8 \
  --compiler-model bobcat-1.3-fp8/compiler --quantization none \
  --temperature choice=1.007793,noul=0.445449,score=1.023435 \
  --name bobcat-1.3 --release-date 2026-10-11 --max-num-seqs 64 --max-model-len 98368 \
  --schedule all --engine-arg max_num_batched_tokens=16384 --engine-arg attention_backend=TRITON_ATTN \
  --host 127.0.0.1 --port 8000 --local
```

Then call it with the official `typesafe-sdk` as on the main card
(`TYPESAFE_BASE_URL=http://127.0.0.1:8000`, `TYPESAFE_DEFAULT_MODEL=bobcat-1.3`).

## Against the BF16 weights

| | FP8 checkpoint | BF16 weights, FP8 at load |
|---|---:|---:|
| Six-task development evaluation (3,188), minus the BF16 evaluation path [95%] | **-0.13 [-0.42, +0.18]** | -0.19 [-0.46, +0.06] |
| TypeSafe's 20 workflow examples, agreement (329 questions, per-type temperatures) | 91.79% | 92.40% |
| One decision (512 tokens, 8 candidates), engine p50, one B200 | 28.9 ms | 28.6 ms |
| Longest JevBench-format development item (96K tokens), over HTTP | answered, 35.8 s | answered, 35.9 s |

These figures are this checkpoint's own; it is a different numerical artifact from the BF16
weights that the main card's evaluation used. Use the BF16 repository where every point of
accuracy matters.

## License

Apache-2.0, as a derivative of Gemma 4 31B-it by Google DeepMind; `LICENSE` and `NOTICE` are
included. Bobcat is an independent project, not affiliated with or endorsed by Google or any other
company named here.
