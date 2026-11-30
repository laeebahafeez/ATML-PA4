# ATML PA4 — Efficiency of LLM inference

Code for the three PA4 tasks. Data comes from the course repository
[`atml-pa4-datasets`](https://github.com/AbDu11aHHH/atml-pa4-datasets), checked out **next to** this repo
(or point `PA4_DATA` at it). Raw datasets and checkpoints are not committed.

```
pa4/                      library code
  common.py               seeding (6304), env capture, CUDA-synchronized timing, JSON IO
  attention.py            2A: dense, tiled online-softmax (custom tiled backward), SDPA + backend detection
  mqar.py                 2B: MQAR data packing, masks, linear attention, 2-block Transformer
  stats.py                paired bootstrap CIs (pooled-NLL perplexity, per-item accuracy)
  spec/                   Task 3: exact speculative sampler, LoRA, distillation, prefix banks, benchmarks
  kv/                     Task 2C: KV quantization/packing, cache policies, per-prompt pipeline
  compress/               Task 1: model/data/eval, sequential calibration, pruning, quantization,
                          probes, allocation rules, storage + latency accounting
scripts/
  task1.py                Task 1 driver (baseline, P1–P3, 2:4, Q1–Q3, resources, compare)
  task2a_bench.py         2A: A1–A3 accuracy / latency / memory benchmark
  task2b_train.py         2B: B1/B2 training + evaluation (all runs x 3 seeds)
  task3.py                3: sampler checks, Markov chi-square, distillation, merge, banks, spec bench, compare
  task2c.py               2C: C1 validation, eviction check, 180-prompt run, C5 pack bench, compare
  task2b_infer.py         2B: theoretical pair counts/state bytes + forward-only sweep T∈{256..8192}
tests/                    pytest correctness checks (attention, MQAR models/data)
notebooks/colab_task1.ipynb  Colab runner for Task 1
notebooks/colab_task3.ipynb  Colab runner for Task 3
notebooks/colab_task2.ipynb  Colab runner for Task 2A/2B
results/                  machine-readable outputs (committed)
```

## Setup

```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets
git clone <this repo> atml-pa4 && cd atml-pa4
pip install -r requirements.txt          # torch comes from the Colab/CUDA runtime
python -m pytest tests -q
```

On Windows set `git config core.autocrlf false` in the data repo before checkout, otherwise
`verify_checksums.py` fails on CRLF-converted text files.

## Task 2A — exact attention

```bash
python scripts/task2a_bench.py           # B=2, H=4, d=64, L∈{256..8192}, fp32+fp16, 10 timed reps
```

Outputs in `results/task2a/`: `bench.jsonl` (per method/dtype/L: forward and forward+backward
times in ms, peak allocated/reserved MiB, errors vs. dense FP32 reference, status ok/oom/unsupported),
`tile_sweep.jsonl` (tiled correctness across tile sizes), `backends.jsonl` (requested vs. dispatched
SDPA kernel from the profiler), `env.json`.

Implementation notes for the report:
* `dense_attention` forms scores in the input dtype and runs the softmax in fp32 (≥ input precision).
  Rows with no allowed key return zeros instead of NaN.
* `tiled_attention` is an exact online-softmax forward plus a FlashAttention-style recomputation
  backward written as a `torch.autograd.Function`: it saves only O and the row log-sum-exp, not the
  L×L probabilities. It is a Python reference (many small kernel launches), **not** a fused kernel.
* The dense FP32 reference (with gradients) is computed up to `--ref-max-len 4096`; longer lengths
  are benchmarked without an error column rather than forcing an infeasible baseline.

## Task 2B — associative recall

```bash
python scripts/task2b_train.py --all --prepare-only   # build training-data caches (CPU, slow once)
python scripts/task2b_train.py --all                  # 13 architectures x seeds 6304/6305/6306
python scripts/task2b_infer.py                        # theory at T=256 + forward-only sweep
```

Runs (see `RUNS` in `pa4/mqar.py`): dense mixed K∈{4,8,16}, dense near K=16, window W=64 near
K∈{4,8,16}, window mixed K=16, ELU+1 linear mixed K∈{4,8,16}, local/dilated mixed K∈{4,16}
(2 heads window 64, 2 heads offsets {0,4,…,252}). Every dense model is additionally evaluated with
the W=64 mask imposed **at test time only** (`test_queries_window_control.jsonl.gz`).

Protocol: AdamW (peak 8e-4, wd 0.01 on weight matrices/embeddings, 0 on LayerNorm/bias), batch 32,
4,500 updates, 200 warmup then linear decay to 15 %, clip 1.0, dev evaluation at
500/1000/1500/2000/3000/4500 on the frozen development split, final evaluation on all 9 frozen
test cells (K × regime). Loss and accuracy are computed **only at query positions** over the 64 value
classes (chance 1/64; random choice among present values 1/K).

Training data: `make_example('train', K, regime, i)` from the supplied generator. By default every
seed sees the same indices `0..143,999` (`--stream shared`; seeds vary initialization only);
`--stream per-seed` gives each seed a disjoint index block.

## Task 3 — speculative decoding and draft distillation

Run in the order of `scripts/task3.py`'s docstring (or `notebooks/colab_task3.ipynb`).

* **Sampler** (`pa4/spec/sampler.py`): one implementation drives both real models (KV caches, `crop`
  rollback to the longest correct prefix) and toy Markov chains, so the χ²-tested code is the benchmarked
  code. Temperature 1, top-p 1, plain softmax; Hugging Face `generate()` is never used because Qwen's
  generation config would silently add top-k/top-p/repetition penalty. Proposals stop after a drafted
  EOS; output is cut after the first EOS and at the cap (a bonus token beyond the cap is discarded).
  `markov` checks joint length-3 sequence frequencies (100,000 seeded samples, 27 cells, all expected
  counts ≥ 600) for γ = 2, 4 and rejects a sampler that resamples from p instead of the residual.
* **Distillation** (`pa4/spec/distill.py`): forward KL(p_T‖q) over the full vocabulary at every response
  position; LoRA r = 8, α = 16 on q/k/v/o (own implementation, explicit merge); 40,000 teacher-scored
  tokens (30k math / 10k short); one update per 256 tokens, splitting a presentation at update boundaries
  (all of its gradients are computed before the step); FP16 autocast with explicit dynamic loss scaling
  (GradScaler rules: start 2¹⁶, halve and skip on inf/NaN, double after 2,000 good steps); constant LR 3e-4.
  The off-policy teacher collection holds one response per reached prompt (generated in schedule order) and
  is cycled; on-policy draws a fresh response from the current student for each presentation. Every
  presentation (source id, seed, response ids, termination, scored tokens, quota truncation) and update
  (tokens, mean KL, grad norm, loss scale, skipped) is logged; teacher collection, student rollouts, teacher
  scoring, student fwd/bwd, optimizer and merge times are reported separately.
* **Banks**: the course teacher / original-draft banks plus bank (iii) generated with our sampler
  (original draft, γ = 4) and one own-policy bank per trained student, all with the course position rule.
  `make-spec-bank` compares bank (iii) with the teacher bank (paired over prompts: mean target log-prob of
  the banked tokens, source length, EOS rate; intervals should cover 0).
* **Speculative benchmark**: every condition (draft × γ × prompt × repetition) is followed by an adjacent
  target-only run with the same seed; condition order rotates and reverses across prompts; per-round
  synchronized timers split draft / verify / accept-residual / rollback. Speedups are per output token
  (lengths differ under EOS-aware sampling); c and v_γ come from `cost-profile`; `compare` gives predicted vs
  measured speedup, break-even α, paired bootstrap intervals over prompts, and the number of requests
  needed to amortize distillation + merging against the original draft.

## Task 2C — KV-cache memory (Qwen2.5-1.5B-Instruct, FP16, greedy)

```bash
python scripts/task2c.py validate        # C1
python scripts/task2c.py eviction-check  # exact eviction/position check vs a masked full forward
python scripts/task2c.py run             # 180 prompts x {fp16, evict_recent, evict_qaware, int4_token, int4_kchan, hybrid}
python scripts/task2c.py bench           # C5 packed encode/decode, batch 1 and 8, L = 2048/4096
python scripts/task2c.py compare         # summary.json/csv + paired bootstrap over prompts
```

Pipeline per prompt: the chat-templated prompt is tokenized once; tokens before `QUESTION_BEGIN` are the
pre-question context (L, recorded per prompt), the rest is the question suffix. The context is
prefilled once in FP16; each method compresses a copy of that cache, then the suffix is prefilled
**on the compressed cache** (also for FP16) and the answer is greedy-decoded (≤ 16 tokens; extractor =
first 5-digit run). Compressed caches keep rotary-encoded keys at their original positions: new tokens
get position IDs L, L+1, … while the causal mask uses storage indices (`eviction-check` verifies this
against a full forward with a 4-D mask).

Budget per prompt = actual packed bytes of the INT4 channel-wise-K / token-wise-V reference, M_4(L):
64-element groups, FP16 scale + FP16 offset (= group min, no integer zero-point), only complete
64-token blocks quantized in both layouts (trailing L mod 64 tokens FP16). Eviction keeps the most FP16
positions that fit (question-aware pays int16 indices per layer/KV head; sink+recent pays 8 bytes).
The hybrid keeps 8 sinks + 64 recent + top question-attention positions in FP16 and stores the
lowest-scored positions in INT2 complete 64-token groups (incomplete residual → FP16).
Question-aware scores: FP32 softmax attention of the suffix's rotary-positioned queries over the cached
keys, summed over suffix positions and the 6 query heads per KV head; selection per (layer, KV head);
no pooling (a simplification of SnapKV). The scoring pass is discarded and timed separately.
Suffix and generated tokens stay FP16 for eviction/hybrid; for the INT4 methods each newly completed
64-token block is quantized as it forms. Gold evidence offsets are only used to measure retention.

## Task 1 — pruning and quantization (Qwen2.5-1.5B base, FP16)

Run the commands in the order listed in `scripts/task1.py` (or `notebooks/colab_task1.ipynb`).
Every condition reloads the unchanged FP16 checkpoint (revision from the data repo's lock file) and
writes `results/task1/<condition>/`: `eval.json`, per-window NLL (`wikitext2_windows.jsonl.gz`,
`c4_windows.jsonl.gz`), per-example HellaSwag scores, `projections.jsonl` (per-matrix sparsity/bits,
calibration output error) and `storage.json`.

Conventions:
* **Eligible weights**: q/k/v/o/gate/up/down of all 28 blocks; embeddings (tied, counted once),
  norms, biases and LM head stay FP16.
* **Calibration**: 128 × 512 C4 sequences, processed block by block. For each projection input,
  X^T X is accumulated; output errors are exact, ||ΔW X||² = tr(ΔW XᵀX ΔWᵀ).
  Wanda prunes block i using inputs from already-pruned blocks < i (as in the Wanda code); AWQ
  searches on FP16 inputs (as in the AWQ code).
* **Pruning**: per output row, exact integer counts; magnitude |W|, Wanda |W|·‖X_j‖₂; 2:4 keeps the two
  best Wanda scores in every 4 contiguous input channels.
* **Quantizer (Q1–Q3)**: group 128 along inputs, asymmetric, FP16 scale + uint8 zero-point,
  round-half-even, payload bit-packed (8 values → b bytes); bytes/group = 16b + 3. Packing is
  performed and its byte count asserted equal to the formula. Models are evaluated with
  dequantized FP16 weights (fake quantization) and run on dense FP16 kernels.
* **AWQ (Q2)**: s = mean|x|^α / √(max·min), α ∈ {0, 0.05, …, 0.95}, chosen per input group by the
  summed exact calibration output error of the group's projections (α = 0 is RTN, so AWQ ≤ RTN on
  this objective). Scales are folded into input_layernorm (qkv), post_attention_layernorm (gate/up),
  up_proj rows (down) and v_proj rows + bias (o; one scale per v channel shared by the 6 query heads of
  a GQA group), so no extra bytes are stored. `awq-check` verifies the rescaled FP16 model's logits.
  Not reproduced from published AWQ: the weight-clipping search, and using the full attention/MLP
  block output (rather than per-projection linear outputs) as the search objective.
* **P3**: unit = block; sensitivities = OWL outlier ratio (M = 5) and the isolated per-block Wanda
  probe ΔNLL at s ∈ {0.10, 0.25, 0.50, 0.75, 0.85} on 16 calibration sequences; rules = linear
  (λ grid) and Lagrangian knapsack; chosen by C4-development perplexity; clip [0.10, 0.85] and exact
  integer budget. Every candidate is logged in `sensitivity/p3_selection_*.jsonl`.
* **Q3**: unit = projection or block; sensitivity = isolated AWQ-quantization probe ΔNLL at
  b ∈ {2, 3, 4, 8} (made monotone in b); rule = knapsack on packed bytes ≤ the Q2 uniform INT4 / INT3
  total, with leftover bytes spent greedily; chosen by C4-development perplexity.
* **Statistics**: `compare` writes `summary.json/csv` and paired bootstrap 95 % CIs (10,000 resamples)
  for P3−P2, Q3−Q2 and 2:4−unstructured: perplexity resamples whole windows and recomputes pooled NLL;
  HellaSwag resamples examples (differences in percentage points).



## Environment actually used

All reported results were produced on Kaggle (Tesla T4, 15 GB) with Python 3.13.16, PyTorch 2.11.0+cu130
(CUDA 13.0, cuDNN 9.27), `transformers==4.57.1`, `huggingface_hub==0.36.2`. Every result folder stores
its own `env.json`/`config.json`/`eval.json` with these fields. Dataset and checkpoint commits are in
`results/local_source_revisions.json` (C4 `1588ec45…`, WikiText `b08601e0…`, HellaSwag `218ec52e…`,
GSM8K `740312ad…`, Qwen2.5-1.5B `8faed761…`, Qwen2.5-1.5B-Instruct `989aa798…`, Qwen2.5-0.5B-Instruct
`7ae55760…`).

## Running on Kaggle

`kaggle/` contains one notebook per stage; run them in order with Internet on:

| Notebook | GPU | Inputs to attach |
|---|---|---|
| `pa4-00-data` | T4 | dataset `pa4-code` (built by `kaggle/build_code_zip.py`) |
| `pa4-01-task2` | T4 | `pa4-code`, output of `pa4-00-data` |
| `pa4-02-task1` | T4 | `pa4-code`, output of `pa4-00-data` |
| `pa4-02b-fixes-b3` | T4 | `pa4-code`, outputs of `pa4-00-data`, `pa4-01-task2`, `pa4-02-task1` |
| `pa4-03-task3a` | T4 x2 | `pa4-code`, output of `pa4-00-data` |
| `pa4-04-task3b` | T4 | `pa4-code`, outputs of `pa4-00-data`, `pa4-03-task3a` |

The first cell of each notebook copies the code, the prepared data and any earlier results from the
attached inputs, so a stage can be re-run (it resumes) by also attaching its own previous output.
`python scripts/make_figures.py` regenerates every figure in `figures/` from `results/`.
`python scripts/make_report_tables.py` regenerates every appendix table of the report (`report/tables/*.tex`) from `results/` (HellaSwag text for the qualitative table is read from the local Hugging Face cache if present). The report source is in `report/` (compile `main.tex` with pdfLaTeX after copying `figures/*.png` into `report/figures/`).

## Deviations, choices and things to state in the report

* Task 1 Q3 selection was first run with "lowest dev perplexity among all candidates"; at the INT4
  budget that picked the per-block allocation, which was all-4-bit (= Q2). The rule was changed to "best
  non-uniform candidate", the same rule P3 used from the start, using development data only; both
  selection logs are kept in `results/task1/sensitivity/`.
* Task 1 P3 at 50 % was first scored on the 512-example HellaSwag subset and re-scored on all 2,000 (the
  manual requires it for the three 50 % pruning methods); the pruned model is identical.
* Task 3 course prefix banks: the data repo's `setup_data.py --prefix-banks` cannot run under the pinned
  `transformers==4.57.1` (`generate()` rejects its `generator=` argument), so it writes no file.
  `task3.py make-course-banks` builds the teacher and original-draft banks with our exact temperature-1
  sampler using the course definitions (same 120 prompts and order, seeds 6304 + 10007 j / +123, 192-token
  cap, same position rule and schema); sequences therefore differ from what the course script would draw
  but follow the same sampling law.
* Task 3 speculative benchmark: the original-draft rows of `spec_main.jsonl` were timed in notebook 03 and
  the four students in notebook 04 (a different Kaggle session; its target-only decode was ~5 % slower).
  Every run has its own adjacent target-only run, so all draft comparisons use per-run throughput ratios
  (spec vs adjacent target), never absolute milliseconds across sessions; the distillation break-even
  (`distillation_costs`) converts these normalized differences with each student's own target time.
* 2B training data: one shared stream across seeds (`--stream shared`); seeds change initialization.
* 2B B3: K curriculum (K = 4 → 8 → 16 in equal thirds of the same 4,500 updates) for ELU+1 linear
  attention; the schedule and the prediction (`B3_PREDICTION` in `pa4/mqar.py`, also stored in each run's
  `config.json`) were fixed before any B3 result; parameters and recurrent state equal the baseline.
* Window / dilated attention and all compressed weights/caches run on dense kernels (masks, zeros,
  dequantized values); storage numbers are packed-format accounting verified by real packing, not
  measured GPU savings.

## Attribution

No external implementation code was copied. Methods follow the cited papers (FlashAttention online
softmax; Wanda; AWQ; OWL; SnapKV-style question scoring; KIVI layouts; Leviathan et al. speculative
sampling; DistillSpec / on-policy distillation; LoRA). The data-preparation scripts and MQAR generator are
the course's (`atml-pa4-datasets`) and are used unmodified. LoRA, quantization, packing, cache policies and
the speculative sampler are our own implementations; Hugging Face `transformers` provides the models and
`DynamicCache`, and PyTorch provides SDPA.

## Reproducibility

Every result directory stores `env.json`/`config.json` with Python, torch, CUDA, GPU and arguments.
Seed 6304 is the common reference seed.
