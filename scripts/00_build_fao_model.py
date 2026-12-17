"""Build the FAO model table (WORK/.cache/ext/fao_model.pkl) from the Kaggle 'Crop yield prediction dataset' (R. Patel),
saved as WORK/.cache/ext/cyp/yield_df.csv. Duplicate country-crop-year rows are merged (first yield, rainfall and
pesticide value, mean temperature), zero yields dropped, and log yield and log(1 + pesticides) added.
Same steps as the earlier study (hybrid-ml-stat-crop, scripts/07_fao_validation.py)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import WORK
E = os.path.join(WORK, ".cache", "ext")
r = pd.read_csv(os.path.join(E, "cyp", "yield_df.csv"))
r = r.drop(columns=[c for c in r.columns if c.startswith("Unnamed")])
g = r.groupby(["Area", "Item", "Year"], as_index=False).agg(
    yield_hg_ha=("hg/ha_yield", "first"), rain=("average_rain_fall_mm_per_year", "first"),
    pest=("pesticides_tonnes", "first"), temp=("avg_temp", "mean"))
g["yield_t_ha"] = g.yield_hg_ha / 10000
fd = g[g.yield_t_ha > 0].reset_index(drop=True)
fd["log_yield"] = np.log(fd.yield_t_ha); fd["log_pest"] = np.log1p(fd.pest)
fd.to_pickle(os.path.join(E, "fao_model.pkl")); print("rows", len(fd), "countries", fd.Area.nunique(), "crops", fd.Item.nunique())
