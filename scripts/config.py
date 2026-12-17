"""Shared paths for the Paper 2 scripts.
WORK_DIR: folder holding the input data under .cache/ (cybench/cybench_season_features.csv, ext/fao_model.pkl);
OUTPUT_DIR: where result CSVs, summaries and figures are written; V1_DIR: results of the earlier TG-FS study (v1 rules)."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WORK_DIR") or os.environ.get("CS_WORKDIR") or os.path.join(REPO, "work")
OUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(REPO, "outputs"))
V1_DIR = os.environ.get("V1_DIR", os.path.join(REPO, "results_v1"))
os.makedirs(OUT_DIR, exist_ok=True)
