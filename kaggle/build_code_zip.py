"""Build pa4-code.zip (code only, no results/caches/checkpoints) for upload as a Kaggle dataset.
Run from the folder that contains atml-pa4/:  python atml-pa4/kaggle/build_code_zip.py"""
import os
import zipfile

SKIP = {"results_smoke", "cache", "checkpoints", "__pycache__", ".pytest_cache", ".git", "results", "figures",
        ".ipynb_checkpoints"}
with zipfile.ZipFile("pa4-code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk("atml-pa4"):
        dirs[:] = [x for x in dirs if x not in SKIP]
        for f in files:
            if not f.endswith((".pyc", ".zip")):
                z.write(os.path.join(d, f))
print("wrote pa4-code.zip")
