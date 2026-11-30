"""Generates the 5 Kaggle notebooks (run: python make_notebooks.py)."""
import json

SETUP = r'''# ===== SETUP (same in every notebook; just run it) =====
import os, glob, shutil, subprocess
W = "/kaggle/working"
os.chdir(W)
os.environ["HF_HOME"] = "/tmp/hf"          # model downloads stay out of the saved output

def inputs(marker):
    return sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))

# 1) code: from the attached 'pa4-code' dataset
if not os.path.exists(f"{W}/atml-pa4"):
    hits = [h for h in inputs("atml-pa4/scripts/task1.py") if "pa4-code" in h] or inputs("atml-pa4/scripts/task1.py")
    assert hits, "Attach the pa4-code dataset (Add Input -> Your Datasets -> pa4-code)"
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), f"{W}/atml-pa4")

# 2) data repo: from the attached output of notebook 00, else clone it (notebook 00 only)
if not os.path.exists(f"{W}/atml-pa4-datasets"):
    hits = inputs("atml-pa4-datasets/data/local_source_revisions.json")
    if hits:
        shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), f"{W}/atml-pa4-datasets")
    else:
        assert NOTEBOOK == "00", "Attach the output of notebook pa4-00-data (Add Input -> Notebook Output)"
        subprocess.run(["git", "clone", "https://github.com/AbDu11aHHH/atml-pa4-datasets"], check=True)

# 3) earlier results/checkpoints from any attached notebook output (lets a later notebook continue)
for sub in ("results", "checkpoints", "cache"):
    for h in inputs(f"atml-pa4/{sub}"):
        if "pa4-code" not in h:
            shutil.copytree(h, f"{W}/atml-pa4/{sub}", dirs_exist_ok=True)

subprocess.run("pip -q install transformers==4.57.1 huggingface_hub==0.36.2 'datasets>=3,<5'", shell=True, check=True)
os.chdir(f"{W}/atml-pa4")
print("Setup done. GPU:"); os.system("nvidia-smi --query-gpu=name,memory.total --format=csv")
'''

NOTEBOOKS = {
    "pa4-00-data": {
        "id": "00",
        "intro": "# PA4 · 00 — prepare data (run this first)\n"
                 "**Settings:** Accelerator = GPU T4 x2 (or T4), Internet = On.  \n"
                 "**Add Input:** your dataset `pa4-code`.  \n"
                 "**Run:** Save Version → *Save & Run All (Commit)*. Takes ~1–3 h (C4 download is slow).  \n"
                 "Its output (the prepared data) is attached to every later notebook.",
        "cells": [
            ("Download/tokenize the fixed public data (C4, WikiText-2, HellaSwag, GSM8K)",
             "%cd /kaggle/working/atml-pa4-datasets\n!python scripts/setup_data.py --public"),
            ("Generate the teacher / original-draft prefix banks (GPU, ~1 h)",
             "!python scripts/setup_data.py --prefix-banks"),
            ("Check everything is there", "!python scripts/check_setup.py\n!python scripts/validate_assets.py\n%cd /kaggle/working/atml-pa4\n!python -m pytest tests -q"),
        ],
    },
    "pa4-01-task2": {
        "id": "01",
        "intro": "# PA4 · 01 — Task 2 (2A attention, 2B MQAR, 2C KV cache)\n"
                 "**Settings:** GPU T4, Internet On.  \n"
                 "**Add Input:** `pa4-code` + Notebook Output of `pa4-00-data`.  \n"
                 "**Run:** Save & Run All (Commit). ~3–5 h. Re-running continues where it stopped "
                 "(attach this notebook's own previous output to resume).",
        "cells": [
            ("Tests (includes the CUDA-only ones)", "!python -m pytest tests -q"),
            ("2A: dense / tiled / SDPA benchmark", "!python scripts/task2a_bench.py"),
            ("2B: build training caches, train all 13 models x 3 seeds, inference sweep",
             "!python scripts/task2b_train.py --all --prepare-only\n!python scripts/task2b_train.py --all 2>&1 | grep -v USDT\n!python scripts/task2b_infer.py"),
            ("2C: KV-cache checks, 180-prompt run, packing benchmark, summary",
             "!python scripts/task2c.py validate\n!python scripts/task2c.py eviction-check\n!python scripts/task2c.py run\n"
             "!python scripts/task2c.py bench\n!python scripts/task2c.py compare"),
        ],
    },
    "pa4-02-task1": {
        "id": "02",
        "intro": "# PA4 · 02 — Task 1 (pruning and quantization)\n"
                 "**Settings:** GPU T4, Internet On.  \n"
                 "**Add Input:** `pa4-code` + Notebook Output of `pa4-00-data`.  \n"
                 "**Run:** Save & Run All (Commit). ~5–8 h. Keep the cell order: selection uses only calibration/dev data.",
        "cells": [
            ("Baseline + resources", "!python scripts/task1.py baseline\n!python scripts/task1.py resources"),
            ("P1 / P2 / 2:4", "!python scripts/task1.py prune --method magnitude\n!python scripts/task1.py prune --method wanda\n!python scripts/task1.py prune --method wanda --nm24"),
            ("P3: probes -> selection on C4 dev -> final", "!python scripts/task1.py probe-prune\n!python scripts/task1.py select-prune\n!python scripts/task1.py p3"),
            ("Q1 / Q2 + AWQ check", "!python scripts/task1.py quant --method rtn\n!python scripts/task1.py quant --method awq\n!python scripts/task1.py awq-check"),
            ("Q3: probes -> selection -> final", "!python scripts/task1.py probe-quant\n!python scripts/task1.py select-quant\n!python scripts/task1.py q3"),
            ("Summary + bootstrap", "!python scripts/task1.py compare"),
        ],
    },
    "pa4-02b-fixes-b3": {
        "id": "02b",
        "intro": "# PA4 · 02b — Task 1 fixes + B3 (short, ~45–60 min)\n"
                 "1. Q3 now picks the best *non-uniform* allocation on C4 dev (same rule as P3); at the INT4 budget the "
                 "earlier pick was all-4-bit, i.e. identical to Q2. Dev numbers from notebook 02 are reused.  \n"
                 "2. P3 at 50% is re-evaluated on the full 2,000 HellaSwag examples (manual: all three 50% pruning methods). "
                 "Its allocation is read from the saved choice, so the pruned model is the same.  \n"
                 "3. B3: linear attention with a K curriculum (K=4 → 8 → 16 over the same 4,500 updates), 3 seeds.  \n"
                 "**Settings:** GPU T4, Internet On.  \n"
                 "**Add Input:** `pa4-code` (**new version**) + Notebook Outputs of `pa4-00-data`, `pa4-01-task2` and `pa4-02-task1`.  \n"
                 "**Run:** Save & Run All (Commit).",
        "cells": [
            ("Re-select Q3 (reuses dev results), re-evaluate Q3 at the INT4 budget",
             "!python scripts/task1.py select-quant\n!python scripts/task1.py q3 --budget int4"),
            ("P3 at 50% with full HellaSwag, then rebuild the summary",
             "!python scripts/task1.py p3 --target 0.5\n!python scripts/task1.py compare"),
            ("B3: K-curriculum linear attention, seeds 6304/6305/6306 (training caches come from notebook 01)",
             "!python scripts/task2b_train.py --run linear_curric_K16 --prepare-only\n"
             "!python scripts/task2b_train.py --run linear_curric_K16 2>&1 | grep -v USDT"),
            ("Zip only the new results for download",
             "import shutil, os\nos.makedirs('/kaggle/working/new_results/task2b', exist_ok=True)\n"
             "shutil.copytree('results/task1', '/kaggle/working/new_results/task1', dirs_exist_ok=True)\n"
             "shutil.copytree('results/task2b/linear_curric_K16', '/kaggle/working/new_results/task2b/linear_curric_K16', dirs_exist_ok=True)\n"
             "shutil.make_archive('/kaggle/working/results_02b', 'zip', '/kaggle/working/new_results')\n"
             "print('download results_02b.zip from the Output panel')"),
        ],
    },
    "pa4-03-task3a": {
        "id": "03",
        "intro": "# PA4 · 03 — Task 3, part A (sampler checks, baseline, distillation)\n"
                 "**Settings:** GPU **T4 x2** (the two seeds train in parallel), Internet On.  \n"
                 "**Add Input:** `pa4-code` + Notebook Output of `pa4-00-data`.  \n"
                 "**Run:** Save & Run All (Commit). ~6–10 h.",
        "cells": [
            ("Sampler correctness", "!python scripts/task3.py check\n!python scripts/task3.py markov"),
            ("Original-draft baseline + bank (iii)",
             "!python scripts/task3.py cost-profile --drafts original\n!python scripts/task3.py spec-bench --drafts original\n!python scripts/task3.py make-spec-bank"),
            ("Off-policy distillation, seeds 6304 and 6305 on the two GPUs",
             "!CUDA_VISIBLE_DEVICES=0 python scripts/task3.py distill --method off --seed 6304 > off6304.log 2>&1 & "
             "CUDA_VISIBLE_DEVICES=1 python scripts/task3.py distill --method off --seed 6305 > off6305.log 2>&1 & wait\n!tail -3 off6304.log off6305.log"),
            ("On-policy distillation, seeds 6304 and 6305 on the two GPUs",
             "!CUDA_VISIBLE_DEVICES=0 python scripts/task3.py distill --method on --seed 6304 > on6304.log 2>&1 & "
             "CUDA_VISIBLE_DEVICES=1 python scripts/task3.py distill --method on --seed 6305 > on6305.log 2>&1 & wait\n!tail -3 on6304.log on6305.log"),
        ],
    },
    "pa4-04-task3b": {
        "id": "04",
        "intro": "# PA4 · 04 — Task 3, part B (merge, banks, speculative benchmark, accuracy)\n"
                 "**Settings:** GPU T4, Internet On.  \n"
                 "**Add Input:** `pa4-code` + Notebook Output of `pa4-00-data` + Notebook Output of `pa4-03-task3a`.  \n"
                 "**Run:** Save & Run All (Commit). ~6–10 h; `spec-bench` resumes if you re-run with this notebook's own output attached.",
        "cells": [
            ("Course teacher/original-draft prefix banks (the course's setup_data.py --prefix-banks fails under "
             "the pinned transformers) and the bank (iii) consistency check (bank (iii) is reused from notebook 03)",
             "!python scripts/task3.py make-course-banks\n!python scripts/task3.py make-spec-bank"),
            ("Merge adapters, own-policy banks, alignment metrics",
             "!python scripts/task3.py merge\n!python scripts/task3.py student-banks\n!python scripts/task3.py bank-metrics"),
            ("Speculative benchmark (all drafts, gamma 2/4, 2 reps)", "!python scripts/task3.py spec-bench"),
            ("Diagnostics: fixed-64 tokens, unmerged adapter, step costs",
             "!python scripts/task3.py spec-bench --ignore-eos-diag --drafts original on_s6304 off_s6304\n"
             "!python scripts/task3.py spec-bench --unmerged on_s6304 --limit 24 --gammas 4\n!python scripts/task3.py cost-profile"),
            ("Standalone accuracy + summary", "!python scripts/task3.py accuracy\n!python scripts/task3.py compare"),
            ("Extra evidence for Task 2 (GPU): 2A correctness file and 2C aligned examples with selection masks",
             "!python scripts/task2a_correctness.py\n!python scripts/task2c.py examples"),
            ("Zip the new results for download",
             "import shutil\nshutil.make_archive('/kaggle/working/results_04', 'zip', 'results')\nprint('download results_04.zip from the Output panel')"),
        ],
    },
}


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


for name, nb in NOTEBOOKS.items():
    cells = [cell("markdown", nb["intro"]), cell("code", f'NOTEBOOK = "{nb["id"]}"\n' + SETUP)]
    for title, code in nb["cells"]:
        cells += [cell("markdown", "## " + title), cell("code", code)]
    cells.append(cell("markdown", "## Done\nDownload `atml-pa4/results/` from the **Output** tab and copy it into your local "
                                  "`atml-pa4/results/` folder (results go in your GitHub repo; checkpoints do not)."))
    doc = {"nbformat": 4, "nbformat_minor": 5,
           "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                        "language_info": {"name": "python"}},
           "cells": cells}
    with open(f"{name}.ipynb", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print("wrote", name + ".ipynb")
