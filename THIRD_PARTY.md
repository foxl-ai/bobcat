# Third-party notices

## TypeSafe public adapter confidence

The Choice and Score confidence functions in `src/bobcat/protocol.py` follow the
formulas in TypeSafe AI's `system-one-adapter-python`,
`src/system_one_adapter/_utils/confidence_metrics.py`, revision
`fb52b1030b7fc1f4f1cf39910afa5da54f9835e3`.

Source: https://github.com/typesafe-ai/system-one-adapter-python/tree/fb52b1030b7fc1f4f1cf39910afa5da54f9835e3

The implementation adds input validation and numerical-bound handling. The
original MIT notice is preserved in
[`licenses/typesafe-system-one-adapter-MIT.txt`](licenses/typesafe-system-one-adapter-MIT.txt).

This attribution does not imply TypeSafe affiliation, endorsement, access to
Jev weights, or identical Jev probabilities. Bobcat identifies the confidence
profile separately from the model that produced the probability distribution.

## GLM-5.3-Flash base weights

The original `zai-org/GLM-5.3-Flash` weights, revision
`eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`, have been downloaded and checksum
verified for the reference experiments. Bobcat 1.1 and Bobcat Flash 1.1 are not derived
from GLM weights; they served as a quality reference and in comparison experiments only.

The exact upstream MIT notice is preserved in
[`licenses/GLM-5.3-Flash-MIT.txt`](licenses/GLM-5.3-Flash-MIT.txt).
The file identities and byte counts are pinned in
[`configs/glm-5.3-flash-source.json`](configs/glm-5.3-flash-source.json).
Any adapted release must retain its base-weight provenance and notice.

Research comparisons with other models do not grant a right to redistribute or
combine their weights. In particular, `openjev/openjev`'s CC BY-NC 4.0 weights
are not a base for Bobcat, and no openjev weights or outputs were used.

## KLUE Korean judgment data

Sungjoon Park et al., *KLUE: Korean Language Understanding Evaluation* (2021),
arXiv:2105.09680. Upstream project: `KLUE-benchmark/KLUE`, revision
`3efd98708a40ff49251fddde35453f8fbb11f536`; dataset: `klue/klue`, revision
`349481ec73fff722f88e0453ca05c77a447d967c`.

Source: https://github.com/KLUE-benchmark/KLUE/tree/3efd98708a40ff49251fddde35453f8fbb11f536

The project and dataset identify the data as **CC BY-SA 4.0**. Its full notice is
preserved in [`licenses/KLUE-CC-BY-SA-4.0.txt`](licenses/KLUE-CC-BY-SA-4.0.txt).
The derived Bobcat dataset retains that license and attribution. Changes are
NFC normalization, typed Korean Choice/Noul instructions, exact-input/article
grouping, duplicate quarantine and additional training/calibration partitions.
The original validation set is public development data, not a fresh final test.

[`configs/korean-decisions-klue-v1.json`](configs/korean-decisions-klue-v1.json)
pins four NLI/YNAT Parquet files and the class-label mapping.
[`src/bobcat/klue.py`](src/bobcat/klue.py) does not pass source IDs, labels,
article URLs or annotation metadata to a model. NLI yes/no views are deterministic
reformulations of the original annotation, not independent human judgments or
empirical uncertainty distributions. No Jev predictions are used.

This data notice is not a blanket license determination for future trained
weights; their actual dependencies and release terms must be recorded separately.

## NVIDIA NeMo AutoModel research dependency

The CPU architecture/adapter probes import NVIDIA NeMo AutoModel revision
`2a372db01d5b98aaa01b15747887852f074667ce`, including its `glm5_next` model,
native LoRA implementation, and small random test fixture. The regular source
files were checked against the pinned Git blobs. The source checkout and
separate probe dependencies remain local research artifacts, rather than being
vendored into Bobcat's model implementation.

The upstream [Apache 2.0 license](licenses/NVIDIA-AutoModel-Apache-2.0.txt)
is preserved. Relevant source files identify NVIDIA CORPORATION as copyright
holder. The Bobcat probe adds frozen-backbone controls, explicit adapter targets,
parameter/buffer checks, and checkpoint/optimizer/RNG comparisons.
This use does not imply NVIDIA endorsement or successful CUDA, large-weight,
distributed-training, or model-quality validation.

## Public Korean/English decision expansion

[`configs/public-decisions-v1.json`](configs/public-decisions-v1.json) pins the
original source files, dataset cards, revisions, sizes and SHA256 hashes.
[`src/bobcat/public_decisions.py`](src/bobcat/public_decisions.py) normalizes input
text, adds typed instructions, keeps all offered choices, groups shared source
inputs, and creates additional training/calibration/development partitions.
Validation and test annotations are public development diagnostics only.

- **KLUE STS:** Park et al. (2021), the same KLUE revisions and CC BY-SA 4.0 notice
  above. `labels.real-label` is retained as an observed annotator mean. Rounded
  labels and binary labels do not become invented categorical vote distributions.
- **Banking77:** Casanueva et al. (2020), *Efficient Intent Detection with Dual
  Sentence Encoders*, PolyAI Ltd. Publisher repository
  `PolyAI-LDN/task-specific-datasets@57ec275d8078af65b7731c2a98be812d844a6d6b`.
  All 77 original categories are retained. The publisher's
  [CC BY 4.0 notice](licenses/Banking77-CC-BY-4.0.txt) is preserved.
- **BoolQ:** Clark et al. (2019), *BoolQ: Exploring the Surprising Difficulty of
  Natural Yes/No Questions*. `google/boolq@35b264d03638db9f4ce671b711558bf7ff0f80d5`.
  The publisher's card declares CC BY-SA 3.0; the
  [license text](licenses/BoolQ-CC-BY-SA-3.0.txt) is preserved. Passage and question
  are model inputs; the original boolean answer is supervision only.
- **ARC Easy/Challenge:** Clark et al. (2018), *Think you have Solved Question
  Answering? Try ARC, the AI2 Reasoning Challenge*.
  `allenai/ai2_arc@210d026faf9955653af8916fad021475a3f00453`.
  The publisher's card YAML declares CC BY-SA 4.0; its body licensing subsection
  is unspecified. This distinction is recorded in the source manifest.
  The [CC BY-SA 4.0 text](licenses/KLUE-CC-BY-SA-4.0.txt) applies to that declared
  license; the attribution here remains ARC's own authorship.

The combined data retains per-source terms and attribution. It is not
relicensed as a single Apache/MIT dataset, and it is not a blanket determination
of the license for future trained weights. No Jev predictions or inferred
annotator vote histograms are used as targets.

## KoBEST Korean external evaluation

Kim et al. (2022), *KoBEST: Korean Balanced Evaluation of Significant Tasks*,
arXiv:2204.04541, SKT-LSL. Dataset `skt/kobest_v1`, revision
`a5ea15e3ac77ed694b79f6204eb31889a2ba989f`.

The publisher's pinned dataset card declares **CC BY-SA 4.0**.
[`configs/kobest-evaluation-v1.json`](configs/kobest-evaluation-v1.json)
records source URLs, full file hashes, attribution and card identity.
The [CC BY-SA 4.0 text](licenses/KLUE-CC-BY-SA-4.0.txt) is the same license text;
KoBEST's attribution remains its own authorship.

[`src/bobcat/kobest_eval.py`](src/bobcat/kobest_eval.py) creates a derived,
CC BY-SA 4.0 diagnostic subset with normalized text, Korean typed instructions,
source-component grouping and deterministic sampling. Original labels and
candidate meanings are preserved. Test data is used only for evaluation,
never optimization or calibration. The `test_originated` source training
reviews are excluded. This subset is not the full official benchmark or a
fresh release test, and no absence of language-pretraining exposure is claimed.

## Calibrated decision reinforcement learning

Anthony Maio's **eve-rlcd**, revision
`57a179b7b1bedc80f65bf42ccda129dd1888272f`, is the method reference for
Bobcat's sampled-correctness reward `c - stop_gradient(p(a))`, IID action
groups, and leave-one-out REINFORCE. The upstream
[MIT notice](licenses/Eve-RLCD-MIT.txt) is preserved. Bobcat's GLM attention
adapters, separate retention objective, distributed execution, and evaluation
constitute a different training setup. No Eve checkpoint or Jev-generated
training labels are imported.

Research references also include Bani-Harouni et al., *Rewarding Doubt*
(`arXiv:2503.02623v6`), and Damani et al., *Beyond Binary Rewards*
(`arXiv:2507.16806v2`). Both study verbalized confidence, which differs from
Bobcat's direct categorical probabilities. These references do not establish
TypeSafe's proprietary architecture, reward function, or training loop.

## Qwen3.8-27B base model

Bobcat 1.1 is a LoRA adapter trained on `Qwen/Qwen3.8-27B`, revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, released by the Qwen team under the Apache
License 2.0, and is published merged into that model (BF16, and an NVFP4 build). The
weights are derivatives of the base model and are released under the same license, with
the upstream LICENSE file and a NOTICE in each Hugging Face repository.

## Gemma 4 26B-A4B base model

Bobcat Flash 1.1 is a LoRA adapter trained on `google/gemma-4-26B-A4B-it`, revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, released by Google DeepMind. That revision's
model card declares `license: apache-2.0` and links the
[Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license) page, which is the
Apache License 2.0 text (checked 2026-09-26). It is published merged into that model (BF16);
the weights are a derivative of the base model and are released under the same license, with
the license text and a NOTICE in the Hugging Face repository. Bobcat Flash was distilled from
Bobcat adapters of Qwen3.8-27B (Apache-2.0); no Jev output was used. Bobcat Flash 1.2 is on the
same base and revision (two LoRA adapters merged, below), under the same license.

## Further training data

In addition to the sources above, Bobcat 1.1's training decisions draw on the
following public data. Each keeps its own license and attribution; the derived
decisions are not relicensed.

- **KLUE NLI, YNAT, MRC and Wizard of Seoul:** Park et al. (2021), CC BY-SA 4.0
  (notice above).
- **KorNLI:** Ham et al. (2020), *KorNLI and KorSTS: New Benchmark Datasets for Korean
  Natural Language Understanding*, Kakao Brain, CC BY-SA 4.0.
- **NSMC:** Lucy Park, *Naver Sentiment Movie Corpus*, CC0 1.0.
- **MASSIVE:** FitzGerald et al. (2022), *MASSIVE: A 1M-Example Multilingual Natural
  Language Understanding Dataset*, CC BY 4.0.
- **HelpSteer 2 and 3:** Wang et al. (2024, 2025), NVIDIA, CC BY 4.0. Only the mean
  attribute ratings are used, as observed means.

Also used for Bobcat 1.1 (derived decisions keep each source's license and attribution):

- **SNLI:** Bowman et al. (2015), *A large annotated corpus for learning natural language
  inference*, Stanford NLP, CC BY-SA 4.0 (`stanfordnlp/snli`, revision `cdb5c3d5`).
  Premise/hypothesis pairs as relation and evidence/claim decisions, and unrelated-premise
  copies whose gold is the abstain label.
- **SQuAD 2.0:** Rajpurkar, Jia and Liang (2018), *Know What You Don't Know: Unanswerable
  Questions for SQuAD*, CC BY-SA 4.0 (`rajpurkar/squad_v2`, revision `3ffb306f`).
  Answerable and unanswerable questions on the same Wikipedia passage as "is the answer
  stated?" decisions.

Bobcat Flash 1.1's training corpus draws on the sources above (except SQuAD 2.0) and adds:

- **MultiNLI:** Williams, Nangia and Bowman (2018), *A Broad-Coverage Challenge Corpus for
  Sentence Understanding through Inference* (`nyu-mll/multi_nli`, revision `da70db2a`).
  The dataset card states that most of the corpus is released under the Open American
  National Corpus license; in the fiction section, *Seven Swords* is under CC BY-SA 3.0,
  *Living History* and *Password Incorrect* are under CC BY 3.0, and the remaining works are
  in the public domain in the United States. Premise/hypothesis training pairs as
  evidence/claim decisions.
- **SNLI** (above) training pairs, the same way.

## Bobcat Flash 1.2

Bobcat Flash 1.2 merges two LoRA adapters on `google/gemma-4-26B-A4B-it` (revision above): the
Bobcat Flash 1.1 adapter, unchanged, and a new adapter trained on the Bobcat Flash 1.1 corpus
(sources above) plus the data below, combined tensor by tensor as 0.6 / 0.4
(`scripts/arms12_interp.py`). Each source was checked for commercial use and derived works
before use; derived decisions keep each source's license and attribution and are not
relicensed. Labels of the generated decisions are computed by code; teacher distributions come
from GLM-5.3-Flash.

Training data added:

- **CLINC150:** Larson et al. (2019), *An Evaluation Dataset for Intent Classification and
  Out-of-Scope Prediction* (`clinc/clinc_oos`, `plus` config, revision `155b9c71`; domain map
  from `clinc/oos-eval` `domains.json` at `828f8093`), CC BY 3.0. Intent decisions with up to
  151 candidates including out-of-scope, and 10-domain routing.
- **MASSIVE:** attribution above (`AmazonScience/massive`, revision `ed58ac42`), CC BY 4.0.
  Intent and scenario routing in 18 further locales.
- **OpenAssistant Conversations (oasst2):** Köpf et al. (2023) (`OpenAssistant/oasst2`,
  revision `179dd21f`), Apache-2.0. Human-written replies only; human rankings as pairwise and
  best-of decisions, and the human `fails_task` and `quality` labels.
- **HH-RLHF:** Bai et al. (2022), *Training a Helpful and Harmless Assistant with Reinforcement
  Learning from Human Feedback* (`Anthropic/hh-rlhf`, `helpful-base`, revision `09be8c5b`), MIT.
  Human preference between the last two replies as pairwise decisions.
- **GSM8K:** Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems*
  (`openai/gsm8k`, revision `740312ad`), MIT. Human-written solutions and copies with an error
  inserted by code, as "is this solution correct?" decisions.
- **TruthfulQA:** Lin, Hilton and Evans (2022) (`truthfulqa/truthful_qa`, MC1, revision
  `741b8276`), Apache-2.0. One true answer against common misconceptions.

Teachers (outputs used as soft targets beside the gold, never instead of a code gold):
**Bobcat 1.1** (`sanghwa-na/bobcat-1.1`, Apache-2.0) for the corpus decisions, and
**GLM-5.3-Flash** (`zai-org/GLM-5.3-Flash`, revision `eb9eb208`, MIT, notice above) for the
judgement decisions, read at the answer position.

Calibration and development only (never trained on): **VitaminC** (Schuster, Fisch and Barzilay,
2021, `tals/vitaminc` dev and test, revision `be6febb7`, CC BY-SA 3.0), **SQuAD 2.0** (attribution
above; validation, revision `3ffb306f`, CC BY-SA 4.0) and **WANLI** (Liu et al., 2022,
`alisawuffles/WANLI` test without the 256 SemIf rows, revision `61c95318`, CC BY 4.0; its texts
were generated by GPT-3, so it is kept out of training) in the split that fits the per-type
temperatures and in the development set; **AmbigQA** (Min et al., 2020, `sewon/ambig_qa`,
`light`, revision `e969d013`, CC BY-SA 3.0) in report-only judgement rows.

No output of Jev (TypeSafe) was used for training, distillation, reward or calibration, and no
JevBench item was used for training, calibration, selection or prompt design.

## Bobcat 1.2

Bobcat 1.2 is one LoRA adapter trained on `google/gemma-4-31B-it`, revision
`842da3794eaa0b77d5f08bae87a17459d91ff475`, released by Google DeepMind under the Apache License
2.0 (the [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license) page is the Apache
License 2.0 text); its tokenizer, tokenizer configuration and chat template are byte-identical to
those of `google/gemma-4-26B-A4B-it` above. It is published merged into that model (BF16, and an
FP8 build), with the license text and a NOTICE in each Hugging Face repository.

Its training rows (`src/bobcat/f13_data.py`) are a task-balanced sample of the Bobcat Flash 1.1
corpus, product rows of that corpus and their long padded copies, and Bobcat 1.1's derived
injection rows with the clean rows they were made from; all their sources are listed above. It
uses none of the data added for Bobcat Flash 1.2 and no output of GLM-5.3-Flash, gpt-oss or any
other third-party model: its soft targets are Bobcat 1.1's distributions (`sanghwa-na/bobcat-1.1`,
Apache-2.0), and gold labels come from the source datasets and construction rules.

Calibration only (never trained on): **typed-decisions** (`LocalLLaMA/typed-decisions`, `all` test
split, revision `d0e2f0c4`, Apache-2.0); the Choice and Score temperatures are fitted by log-loss on
its even IDs and reported on its odd IDs (`scripts/f13_td_fit.py`).

## Evaluation-only data

KoBEST (above), KMMLU, HAE-RAE Bench 1.1, CLIcK, MMLU and HellaSwag were used only
to evaluate Bobcat and are not redistributed in this repository; see each dataset's
card for its license. The comparison with Jev uses the workflow examples TypeSafe
publishes at evals.typesafe.ai; those files are fetched at run time by
`scripts/typesafe_workflow_eval.py`, verified by hash, and not redistributed. The SemIf
benchmark bundle (`TheoLeeCJ/SemIf-OpenJev`, MIT), including its Every lab rows and the
Jev figures TypeSafe released for 102 aligned rows, was used only for evaluation through
`scripts/semif_bench.py` with SemIf's own evaluators; its rows are not redistributed.
## Bobcat 1.3 skill data

Bobcat 1.3 (2026-10-11) adds questions built from these public datasets with `src/bobcat/dc13_skills.py` (one question per row, the datasets' own labels; revisions pinned). Each keeps its own license; no text written by a model was used.

| Dataset | Revision | License | Attribution |
|---|---|---|---|
| [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) | `ed58ac423a2f` | CC-BY-4.0 | FitzGerald et al. (2022), MASSIVE |
| [tau/commonsense_qa](https://huggingface.co/datasets/tau/commonsense_qa) | `94630fe30dad` | MIT | Talmor et al. (2019), CommonsenseQA |
| [allenai/qasc](https://huggingface.co/datasets/allenai/qasc) | `a34ba204eb9a` | CC-BY-4.0 | Khot et al. (2020), QASC |
| [openlifescienceai/medmcqa](https://huggingface.co/datasets/openlifescienceai/medmcqa) | `91c6572c4540` | Apache-2.0 | Pal et al. (2022), MedMCQA |
| [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | `0fb93dd23a73` | CC-BY-4.0 (upstream MIT) | Jin et al. (2021), MedQA |
| [derek-thomas/ScienceQA](https://huggingface.co/datasets/derek-thomas/ScienceQA) | `f18b0a70359e` | CC-BY-SA-4.0 | Lu et al. (2022), ScienceQA |
| [deepmind/aqua_rat](https://huggingface.co/datasets/deepmind/aqua_rat) | `33301c6a050c` | Apache-2.0 | Ling et al. (2017), AQuA-RAT |
| [coref-data/gap_raw](https://huggingface.co/datasets/coref-data/gap_raw) | `b3cb9f80cfad` | Apache-2.0 | Webster et al. (2018), GAP |
| [tasksource/wice](https://huggingface.co/datasets/tasksource/wice) | `49055086c199` | CC-BY-SA-4.0 | Kamoi et al. (2023), WiCE |
| [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc) | `be6febb761b0` | CC-BY-SA-3.0 | Schuster et al. (2021), VitaminC |
| [McGill-NLP/FaithDial](https://huggingface.co/datasets/McGill-NLP/FaithDial) | `7a414e80725e` | MIT | Dziri et al. (2022), FaithDial |
| [ibm-research/argument_quality_ranking_30k](https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k) | `590726b3765b` | CC-BY-3.0 | Gretz et al. (2020), IBM Project Debater |
| [Lots-of-LoRAs/task1488_sarcasmdetection_headline_classification](https://huggingface.co/datasets/Lots-of-LoRAs/task1488_sarcasmdetection_headline_classification) | `00a5979fea2e` | Apache-2.0 | Misra & Arora (2023) headlines; Wang et al. (2022) Super-NaturalInstructions |
| [theatticusproject/maud](https://huggingface.co/datasets/theatticusproject/maud) | `37d5c3b95d18` | CC-BY-4.0 | Wang et al. (2023), MAUD (The Atticus Project) |
| [coastalcph/lex_glue](https://huggingface.co/datasets/coastalcph/lex_glue) | `c23fdff1a6bf` | CC-BY-4.0 | Tuggener et al. (2020), LEDGAR; Chalkidis et al. (2022), LexGLUE |
| [coastalcph/lex_glue](https://huggingface.co/datasets/coastalcph/lex_glue) | `c23fdff1a6bf` | CC-BY-4.0 | Lippi et al. (2019), CLAUDETTE; Chalkidis et al. (2022), LexGLUE |
| [CreativeLang/ColBERT_Humor_Detection](https://huggingface.co/datasets/CreativeLang/ColBERT_Humor_Detection) | `2bb7d6bce15e` | CC-BY-2.0 | Annamoradnejad & Zoghi (2020), ColBERT |

Held out of every training file, used only to check generalization: [google-research-datasets/go_emotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Apache-2.0), [ChilleD/StrategyQA](https://huggingface.co/datasets/ChilleD/StrategyQA) (MIT), [allenai/quartz](https://huggingface.co/datasets/allenai/quartz) (CC-BY-4.0), [google-research-datasets/paws](https://huggingface.co/datasets/google-research-datasets/paws) (free use with attribution (Google PAWS)), [hendrycks/ethics](https://huggingface.co/datasets/hendrycks/ethics) (MIT), [sonos-nlu-benchmark/snips_built_in_intents](https://huggingface.co/datasets/sonos-nlu-benchmark/snips_built_in_intents) (CC0-1.0).

