<p align="center">
  <a href="https://foxl.ai"><img src="assets/readme/foxl.svg" width="64" height="64" alt="Foxl" /></a>
</p>

<h1 align="center">Bobcat</h1>

<p align="center">
  <strong>A typed-decision model.</strong><br />
  State in, typed decisions out: Choice, Noul and Score, with a probability for every answer you name.<br />
  No generated text, no per-task fine-tuning.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" /></a>
  <a href="https://huggingface.co/sanghwa-na/bobcat-1.3"><img alt="Hugging Face model: bobcat-1.3" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-bobcat--1.3-ffc107" /></a>
  <a href="https://huggingface.co/sanghwa-na/bobcat-1.2"><img alt="Hugging Face model: bobcat-1.2" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-bobcat--1.2-ffc107" /></a>
  <a href="https://huggingface.co/sanghwa-na/bobcat-1.1"><img alt="Hugging Face model: bobcat-1.1" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-bobcat--1.1-ffc107" /></a>
  <a href="https://huggingface.co/sanghwa-na/bobcat-1.1-nvfp4"><img alt="Hugging Face model: bobcat-1.1-nvfp4" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-bobcat--1.1--nvfp4-ffc107" /></a>
  <a href="https://huggingface.co/sanghwa-na/bobcat-flash-1.1"><img alt="Hugging Face model: bobcat-flash-1.1" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-bobcat--flash--1.1-ffc107" /></a>
  <a href="https://huggingface.co/sanghwa-na/bobcat-flash-1.2"><img alt="Hugging Face model: bobcat-flash-1.2" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-bobcat--flash--1.2-ffc107" /></a>
  <a href="https://huggingface.co/spaces/sanghwa-na/bobcat"><img alt="Hugging Face Space: bobcat" src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-bobcat-ffc107" /></a>
</p>

<p align="center">
  <a href="https://foxl.ai/blog/bobcat-typed-decisions#9-demos">See demo videos</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/spaces/sanghwa-na/bobcat">Try it in the browser</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a>
</p>

---

![Bobcat at a glance. Left, accuracy against the same base model zero-shot on identical inputs: four-task sealed final 94.3% against 87.9%, six-task development 93.7% against 85.5%, TypeSafe's workflow examples 92.1% against 86.9%, SemIf TypeSafe 102 87.2% against 82.0%, SemIf authored 144 91.0% against 87.6%. Right, agreement with TypeSafe's reference against median time per case on TypeSafe's 20 published workflow examples, log time axis: Jev 90.9% at 0.42 s client-side as published, Bobcat 92.1% agreement from the evaluation path at 0.56 s client-side from the same datacenter on the same architecture before the released checkpoint, Claude Opus 5 92.4% at 20.9 s, GPT-5.6 Sol 93.0% at 24.2 s. One decision takes 42.8 ms at the median server-side on one RTX PRO 6000 in NVFP4.](assets/readme/bobcat-at-a-glance.png)

<sub>Left: Bobcat vs Qwen3.8-27B zero-shot, identical inputs. Right: agreement with the mean of GPT-6 Astra and Claude
Fable 5.1 (329 questions); Jev, Opus 5 and Sol: TypeSafe's published answers and client-side times. Bobcat: the
released model on the BF16 evaluation path; time client-side, same datacenter, on the same architecture and NVFP4
setup before the released checkpoint. The released NVFP4 server: 91.2% at 0.58 s per case, server-side.</sub>

Bobcat reads a state (text or JSON), your questions and the answers you allow, and returns
typed decisions your code can threshold. It reads the logits of the offered candidates at
the first answer position of one forward pass; the host builds a closed JSON reply out of
your own names, and an independent validator refuses anything outside that contract. An
answer can be wrong, but it cannot be malformed.

The request and reply use the shapes of TypeSafe's published System One HTTP API, so the
official `typesafe-sdk` works against a Bobcat server by changing its base URL.

## News

- **2026-10-14** · Bobcat 1.3 is in the **#3 group (tied)** on the
  [Jev Decision Index 0.3.2](https://huggingface.co/spaces/multimodalart/jev-decision-index?model=bobcat-1.3)
  Full score: **62.8**, fifth by score of 166 entries and above Jev (60.1) on the same cases. 80% of
  that score is private tests that the maintainers ran themselves; the breakdown is on
  [the card](https://huggingface.co/sanghwa-na/bobcat-1.3).
- **2026-10-11** · [Bobcat 1.3](https://huggingface.co/sanghwa-na/bobcat-1.3) (Gemma 4 31B, BF16 and
  [FP8](https://huggingface.co/sanghwa-na/bobcat-1.3-fp8)): broader decision skills (tool use,
  claims against evidence, contracts, science and commonsense, stance, humor) from licensed,
  human-written public data.
- **2026-10-09** · [Bobcat 1.2](https://huggingface.co/sanghwa-na/bobcat-1.2) (Gemma 4 31B, BF16 and
  [FP8](https://huggingface.co/sanghwa-na/bobcat-1.2-fp8)): a wrong answer planted in the state wins
  6.4% of attacks, against 46.4% on its untrained base. The
  [Bobcat Space](https://huggingface.co/spaces/sanghwa-na/bobcat) serves it.
- **2026-10-07** · [Bobcat Flash 1.2](https://huggingface.co/sanghwa-na/bobcat-flash-1.2); measured by
  Benchmark Heaven on [JevBench](https://benchmarkheaven.com/jev-models) v1.6.1 at Capability 73.5
  [69.5, 76.4]. Bobcat 1.2 and 1.3 are in the JevBench queue.
- **2026-10-06** · [Bobcat Plays Pokémon Gold](https://foxl.ai/blog/bobcat-plays-pokemon-gold): 17 of
  20 new games won all 16 badges, twice (Bobcat 1.1 with Bobcat Flash 1.1 for battles; code and logs
  in [`demos/pokemon`](demos/pokemon)).
- **2026-09-26** · Bobcat 1.1 and Bobcat Flash 1.1, the first public release, with the
  [technical report](https://foxl.ai/blog/bobcat-typed-decisions).

The whole story in plain words, from the first base model to Bobcat 1.3:
[The Model That Learned to Choose](https://foxl.ai/blog/bobcat-learned-to-choose).

## Models

| Model | Weights | Base | Sealed final (1,614 decisions) | Same base, zero-shot | TypeSafe workflow agreement (329 questions) | Median time per workflow case | One decision, p50 |
|---|---|---|---:|---:|---:|---:|---:|
| **Bobcat 1.3** | [bobcat-1.3](https://huggingface.co/sanghwa-na/bobcat-1.3) (BF16), [bobcat-1.3-fp8](https://huggingface.co/sanghwa-na/bobcat-1.3-fp8) | Gemma 4 31B | 94.49%* | not run | 92.1% (served FP8) | not measured | 28.6 ms (FP8, one B200)† |
| **Bobcat 1.2** | [bobcat-1.2](https://huggingface.co/sanghwa-na/bobcat-1.2) (BF16), [bobcat-1.2-fp8](https://huggingface.co/sanghwa-na/bobcat-1.2-fp8) | Gemma 4 31B | 94.75%* | not run | 90.9% (served FP8) | 1.04 s (FP8) | 61.4 ms (FP8) |
| **Bobcat 1.1** | [bobcat-1.1](https://huggingface.co/sanghwa-na/bobcat-1.1) (BF16), [bobcat-1.1-nvfp4](https://huggingface.co/sanghwa-na/bobcat-1.1-nvfp4) | Qwen3.8-27B | 94.27% | 87.86% | 92.1% (served NVFP4: 91.2%) | 0.52-0.58 s (NVFP4) | 42.8 ms (NVFP4) |
| **Bobcat Flash 1.1** | [bobcat-flash-1.1](https://huggingface.co/sanghwa-na/bobcat-flash-1.1) (BF16) | Gemma 4 26B-A4B | 92.21% | not run | 91.2% (served FP8) | **0.283 s** (FP8) | **24.8 ms** (FP8) |
| **Bobcat Flash 1.2** | [bobcat-flash-1.2](https://huggingface.co/sanghwa-na/bobcat-flash-1.2) (BF16), [bobcat-flash-1.2-fp8](https://huggingface.co/sanghwa-na/bobcat-flash-1.2-fp8) | Gemma 4 26B-A4B | 93.92%* | not run | 90.6% (served FP8) | 0.27 s (FP8) | 25.2 ms (FP8) |

\* Bobcat 1.3, Bobcat 1.2 and Bobcat Flash 1.2 were scored on a newer sealed final (1,609
decisions, the same four tasks, opened once), where Bobcat Flash 1.1 scores 93.12% and Bobcat 1.1
94.56%. They read states of up to 98,368 tokens; see their cards. † Bobcat 1.3's latency was
measured on one B200 in the vLLM engine; it has Bobcat 1.2's architecture and serving command, so
Bobcat 1.2's RTX PRO 6000 figures are the comparable ones.

Measured on one RTX PRO 6000 Blackwell 96 GB with vLLM 0.30.0: times per case are
server-side over localhost HTTP (0.56 s on the same architecture and serving setup from a
client in the same datacenter, measured before the released checkpoint), and one decision is 512 tokens with 8 candidates in the vLLM engine. On the same
20 workflow examples Jev agrees with the reference on 90.9% at 0.42 s per case (TypeSafe's
published client-side time; Jev was never called). A wrong answer named inside the state wins
7.8% of attacks on Bobcat 1.1 and 21.0% on its untrained base. Flash answers most questions
itself; in one server (`bobcat.route_server`) it hands the ones it is unsure about, and every
question longer than 2,048 Flash tokens with its state, to Bobcat 1.1.

The weights are ready to serve: each repository holds the trained model merged into its base
(BF16), which vLLM serves in FP8, and Bobcat 1.1 also comes as the NVFP4 checkpoint behind
its latency figures (Blackwell GPUs). The model cards give every number with its conditions
and limits, including the targets that were not met and the negative results.

- **Technical report:** see the [blog post](https://foxl.ai/blog/bobcat-typed-decisions).
- **Try it:** Bobcat 1.2 runs in the [Bobcat Space](https://huggingface.co/spaces/sanghwa-na/bobcat), in the browser, with no key
  (long states included); Bobcat Flash 1.2, the fast tier for short states, in the
  [Bobcat Flash Space](https://huggingface.co/spaces/sanghwa-na/bobcat-flash).
- **Boards:** Bobcat 1.3 on the
  [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index?model=bobcat-1.3);
  Bobcat Flash 1.2 on [JevBench](https://benchmarkheaven.com/jev-models).
- **Demos:** see the [blog post](https://foxl.ai/blog/bobcat-typed-decisions), and
  [Bobcat Plays Pokémon Gold](https://foxl.ai/blog/bobcat-plays-pokemon-gold) (code and logs in
  [`demos/pokemon`](demos/pokemon)).

## Quickstart

On one Linux GPU host (an RTX PRO 6000 96 GB, or an 80 GB GPU with the FP8 KV cache below) with
the weights of [sanghwa-na/bobcat-1.3](https://huggingface.co/sanghwa-na/bobcat-1.3), as on
[its card](https://huggingface.co/sanghwa-na/bobcat-1.3):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"   # uv
git clone https://github.com/foxl-ai/bobcat && cd bobcat
export UV_PYTHON_PREFERENCE=only-managed   # a uv-managed Python ships the headers Triton compiles against
uv venv --python 3.12 .venv-serve
uv pip install --no-config --python .venv-serve/bin/python vllm==0.30.0 fastapi uvicorn scipy jinja2 \
  "tokenizers>=0.21" huggingface_hub typesafe-sdk==0.7.1
export PYTHONPATH=$PWD/src PY=.venv-serve/bin/python

# The weights (about 62 GB), then the typed-decision server on vLLM
# (TypeSafe-compatible /v1/systemone and /v1/models), FP8 at load, 96K states
$PY -c "from huggingface_hub import snapshot_download as s; s('sanghwa-na/bobcat-1.3', local_dir='bobcat-1.3')"
VLLM_USE_FLASHINFER_SAMPLER=0 $PY -m bobcat.flash_server --engine vllm --model bobcat-1.3 \
  --compiler-model bobcat-1.3/compiler --quantization fp8 \
  --temperature choice=1.007793,noul=0.445449,score=1.023435 \
  --name bobcat-1.3 --release-date 2026-10-11 --max-num-seqs 64 --max-model-len 98368 \
  --schedule all --engine-arg max_num_batched_tokens=16384 --engine-arg attention_backend=TRITON_ATTN \
  --host 127.0.0.1 --port 8000 --local
```

Then call it with the official SDK:

```python
import os
os.environ.update(TYPESAFE_BASE_URL="http://127.0.0.1:8000", TYPESAFE_API_KEY="local",
                  TYPESAFE_DEFAULT_MODEL="bobcat-1.3")
from typesafe_sdk import Choice, Noul, TypeSafeClient

client = TypeSafeClient()
result = client.system_one(
    "I was charged twice for the same order. Can someone look into this?",
    {"billing": Noul(instructions="Is this about billing?"),
     "route": Choice(instructions="Which team should handle it?",
                     criteria={"payments": "Charges and refunds", "shipping": None,
                               "account": "Login and settings"})},
)
print(result.nouls["billing"].noul, result.choices["route"].choice)
```

- `--temperature choice=,noul=,score=` applies one temperature per question type (one value also
  works); a temperature never changes an argmax. On an 80 GB GPU add
  `--engine-arg kv_cache_dtype=fp8`. A pre-quantized checkpoint is at
  [sanghwa-na/bobcat-1.3-fp8](https://huggingface.co/sanghwa-na/bobcat-1.3-fp8)
  (`--quantization none`).
- Bobcat 1.2 and Bobcat Flash 1.2 run the same server with their own settings, on
  [the Bobcat 1.2 card](https://huggingface.co/sanghwa-na/bobcat-1.2) and
  [the Bobcat Flash 1.2 card](https://huggingface.co/sanghwa-na/bobcat-flash-1.2). Bobcat 1.1 runs
  `bobcat.api_server` (`--temperature 1.2008`), and on a Blackwell GPU its NVFP4 checkpoint, as on
  [its card](https://huggingface.co/sanghwa-na/bobcat-1.1-nvfp4); Bobcat Flash 1.1 and the routing
  recipe are on [its card](https://huggingface.co/sanghwa-na/bobcat-flash-1.1).
- `vllm serve sanghwa-na/bobcat-1.3 --quantization fp8` also loads the weights, but plain vLLM
  exposes text generation; the typed-decision contract (closed JSON replies, no generated tokens)
  comes from `bobcat.flash_server` or `bobcat.api_server`, which run vLLM in-process.
- `--no-config` keeps uv from applying this repository's development constraint
  (setuptools >= 83; vLLM 0.30.0 needs < 81) to the serving environment.

## Repository

| Path | What |
|---|---|
| `src/bobcat/protocol.py` | the closed request/response contract, limits and validator |
| `src/bobcat/student_readout.py` | the compiler (single-token identifiers, piecewise encoding) and the first-position readout |
| `src/bobcat/api_server.py` | the TypeSafe-compatible server (vLLM or transformers engine), with the state tokenized once per request |
| `src/bobcat/flash_server.py`, `route_server.py` | the server for Bobcat 1.2, 1.3 and Flash (per-type temperatures, states up to 96K tokens), and one server running Flash with a fallback to Bobcat 1.1 |
| `src/bobcat/dc13_skills.py`, `dcv2_audit.py` | the Bobcat 1.3 skill rows from licensed public data, and the overlap audit against public benchmark items |
| `src/bobcat/student_train.py`, `student_merge.py` | LoRA training (cross-entropy, Brier, proper-score RL, resumable) and merging |
| `src/bobcat/student_data_v11.py` | the Bobcat 1.1 mixture: injected-answer, insufficient-evidence and long-state counterfactuals |
| `src/bobcat/flash_data.py`, `flash_teacher.py`, `flash_train.py` | the Flash corpus, teacher probabilities and distillation |
| `src/bobcat/product_eval.py`, `korean_bench.py` | the six-task evaluation builder (including fresh finals) and the public benchmark sets |
| `scripts/` | calibration, scoring, the TypeSafe workflow and SemIf comparisons, NVFP4 quantization, release staging |
| `release/` | the release manifests, the model cards and their figures |
| `configs/`, `tests/` | pinned data and model sources, and the test suite |

## Development

```bash
uv sync --all-extras   # pytest, ruff and the server packages are extras
uv run python -m pytest
uv run ruff check src tests scripts
```

## License

The code is released under the [Apache License 2.0](LICENSE). The Bobcat 1.3 and 1.2 weights
and their FP8 checkpoints are released under Apache-2.0 as derivatives of Gemma 4 31B-it
(Apache-2.0), the Bobcat 1.1 weights and their NVFP4 checkpoint under Apache-2.0 as derivatives
of Qwen3.8-27B, and the Bobcat Flash 1.1 and 1.2 weights under Apache-2.0 as derivatives of
Gemma 4 26B-A4B-it (Apache-2.0).
Datasets keep their own licenses; third-party notices are in [THIRD_PARTY.md](THIRD_PARTY.md)
and [licenses/](licenses/).

Bobcat is an independent project. It is not affiliated with or endorsed by TypeSafe AI,
Benchmark Heaven, the Decision Index maintainers, Google, the Qwen team or any other company
named here; product names are their owners'
trademarks and are used only to identify the models compared.

## Citation

```bibtex
@misc{bobcat13,
  title        = {Bobcat 1.3},
  author       = {{The Bobcat Authors}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/sanghwa-na/bobcat-1.3}}
}

@misc{bobcat11,
  title        = {Bobcat 1.1},
  author       = {{The Bobcat Authors}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/sanghwa-na/bobcat-1.1}}
}
```
