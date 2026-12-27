"""Single entry point: raw MetroPT-3 CSV -> features -> models -> validation and test results.

Usage:
    python run_pipeline.py --csv "data/MetroPT3(AirCompressor).csv" --out outputs

Steps (same code as notebooks/01_data_preparation.ipynb and notebooks/02_models_and_evaluation.ipynb):
    1. clean, label, build 1-minute windows and 1-hour rolling features, chronological split
    2. fit baseline, Isolation Forest and PCA on normal training windows, tune thresholds on validation,
       evaluate once on test.
Random seed 42 is fixed. Outputs: features.parquet (or .csv.gz), meta.json, validation_results.csv,
test_results.csv and figures/.
"""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True, help="path to MetroPT3(AirCompressor).csv")
ap.add_argument("--out", default="outputs", help="output folder")
args = ap.parse_args()
CSV_PATH = args.csv
OUT_DIR = args.out
os.makedirs(OUT_DIR + "/figures", exist_ok=True)

# --- step 1, cell 1 ---
import os, json, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
sns.set_style("whitegrid")

# ---- CONFIG (edit paths only) ----

SEED = 42
FAILURES = [
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00"),
]
PRE_HOURS  = 24      # warning window before a failure starts
POST_HOURS = 12      # recovery buffer after a failure ends (excluded from training and false-alarm counts)
WINDOW     = "1min"  # aggregation window
ROLL       = 60      # rolling history length in windows (60 x 1 min = 1 h)
GAP_SEC    = 60      # a gap longer than this starts a new continuous segment
TRAIN_END  = "2020-05-15"   # train: before this date
VAL_END    = "2020-07-01"   # validation: TRAIN_END to this date; test: from this date on
np.random.seed(SEED)

# --- step 1, cell 2 ---
df = pd.read_csv(CSV_PATH)
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
TS = "timestamp"
df[TS] = pd.to_datetime(df[TS])
df = df.sort_values(TS).reset_index(drop=True)
n0 = len(df); df = df.dropna().reset_index(drop=True)
print("rows:", n0, "| dropped for missing values:", n0 - len(df), "| duplicate timestamps:", df[TS].duplicated().sum())
REDUNDANT = ["Reservoirs", "MPG"]
df = df.drop(columns=REDUNDANT)
gap = df[TS].diff().dt.total_seconds()
df["seg"] = (gap > GAP_SEC).cumsum()
print("continuous segments:", df["seg"].nunique(), "| longest gap (s):", gap.max())

# --- step 1, cell 3 ---
df["failure"] = False; df["prefailure"] = False
t = df[TS]
for s, e in FAILURES:
    s, e = pd.Timestamp(s), pd.Timestamp(e)
    df.loc[(t >= s) & (t <= e), "failure"] = True
    df.loc[(t >= s - pd.Timedelta(hours=PRE_HOURS)) & (t < s), "prefailure"] = True
print(df[["failure", "prefailure"]].mean())

# --- step 1, cell 4 ---
ANALOG  = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
df["win"] = df[TS].dt.floor(WINDOW)
g = df.groupby(["seg", "win"])
w = g[ANALOG].mean().add_suffix("_mean")
w = w.join(g[ANALOG].std().add_suffix("_std").fillna(0))
w = w.join(g[DIGITAL].mean())
w["failure"] = g["failure"].max().astype(bool)
w["prefailure"] = g["prefailure"].max().astype(bool)
w = w.reset_index().sort_values(["seg", "win"]).reset_index(drop=True)
print(w.shape)

# --- step 1, cell 5 ---
R = ["TP2_mean", "TP3_mean", "H1_mean", "DV_pressure_mean", "Oil_temperature_mean", "Motor_current_mean", "COMP", "DV_eletric"]
roll = w.groupby("seg")[R].rolling(ROLL, min_periods=ROLL // 2)
rm = roll.mean().reset_index(level=0, drop=True).add_suffix("_r1h_mean")
rs = roll.std().reset_index(level=0, drop=True).add_suffix("_r1h_std")
w = w.join(rm).join(rs)
w = w.dropna().reset_index(drop=True)      # drops the warm-up windows at the start of each segment
print(w.shape)

# --- step 1, cell 6 ---
w["state"] = np.where(w.failure, "failure", np.where(w.prefailure, "pre-failure", "normal"))
post = np.zeros(len(w), dtype=bool)
for s, e in FAILURES:
    e = pd.Timestamp(e)
    post |= ((w.win > e) & (w.win <= e + pd.Timedelta(hours=POST_HOURS))).values
w.loc[post & (w.state == "normal"), "state"] = "post-failure"
w["split"] = np.where(w.win < TRAIN_END, "train", np.where(w.win < VAL_END, "val", "test"))
print(pd.crosstab(w.split, w.state))
for name, (a, b) in {"train": ("1900", TRAIN_END), "val": (TRAIN_END, VAL_END), "test": (VAL_END, "2100")}.items():
    ev = [s for s, e in FAILURES if pd.Timestamp(a) <= pd.Timestamp(s) < pd.Timestamp(b)]
    print(name, "failure starts:", ev)

# --- step 1, cell 7 ---
FEATS = [c for c in w.columns if c not in ["seg", "win", "failure", "prefailure", "state", "split"]]
try:
    w.to_parquet(OUT_DIR + "/features.parquet", index=False); fmt = "parquet"
except Exception:
    w.to_csv(OUT_DIR + "/features.csv.gz", index=False); fmt = "csv.gz"
meta = dict(failures=FAILURES, pre_hours=PRE_HOURS, post_hours=POST_HOURS, window=WINDOW, roll=ROLL,
            train_end=TRAIN_END, val_end=VAL_END, features=FEATS, fmt=fmt, seed=SEED, redundant_dropped=REDUNDANT)
json.dump(meta, open(OUT_DIR + "/meta.json", "w"), indent=2)
print("saved", fmt, "| windows:", len(w), "| features:", len(FEATS))
FEATS

# --- step 2, cell 1 ---
import os, json, itertools, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
sns.set_style("whitegrid")
meta = json.load(open(OUT_DIR + "/meta.json"))
w = pd.read_parquet(OUT_DIR + "/features.parquet") if meta["fmt"] == "parquet" else pd.read_csv(OUT_DIR + "/features.csv.gz", parse_dates=["win"])
w["win"] = pd.to_datetime(w["win"])
FAILURES = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in meta["failures"]]
FEATS, SEED, PRE_HOURS = meta["features"], meta["seed"], meta["pre_hours"]
TARGET_FA = 1.0     # success criterion SC2: at most 1 false alert per day of normal operation
np.random.seed(SEED)
print(w.groupby("split").size())

# --- step 2, cell 2 ---
def fa_per_day(d, thr, merge_min=30):
    a = d.loc[(d.score > thr) & (d.state == "normal"), "win"].sort_values()
    days = (d.state == "normal").sum() / 1440
    if a.empty or days == 0: return 0.0
    return ((a.diff() > pd.Timedelta(minutes=merge_min)).sum() + 1) / days

def detections(d, thr, pre_hours=PRE_HOURS):
    rows = []
    for s, e in FAILURES:
        if not (d.win.min() <= s <= d.win.max()): continue
        pre = d[(d.win >= s - pd.Timedelta(hours=pre_hours)) & (d.win < s) & (d.score > thr)]
        rows.append(dict(failure_start=s, detected=len(pre) > 0,
                         lead_h=(s - pre.win.min()).total_seconds() / 3600 if len(pre) else np.nan))
    return pd.DataFrame(rows)

def tune_threshold(d, target=TARGET_FA):
    cands = np.sort(np.quantile(d.loc[d.state == "normal", "score"], np.linspace(0.90, 0.9999, 150)))
    for thr in cands:
        if fa_per_day(d, thr) <= target: return float(thr)
    return float(cands[-1])

def summarise(d, thr):
    det = detections(d, thr)
    return dict(threshold=round(thr, 4), fa_per_day=round(fa_per_day(d, thr), 3),
                detected=f"{int(det.detected.sum())}/{len(det)}", mean_lead_h=round(det.lead_h.mean(), 2) if len(det) else np.nan)

# --- step 2, cell 3 ---
tr  = w[(w.split == "train") & (w.state == "normal")]
scaler = StandardScaler().fit(tr[FEATS])
X = scaler.transform(w[FEATS]); Xtr = scaler.transform(tr[FEATS])
val_mask = (w.split == "val").values; test_mask = (w.split == "test").values

def score_baseline():
    return w["TP2_mean_r1h_mean"].values            # single sensor: 1-hour rolling mean of TP2

def score_iforest(n_estimators, max_samples):
    m = IsolationForest(n_estimators=n_estimators, max_samples=max_samples, random_state=SEED, n_jobs=-1).fit(Xtr)
    return -m.score_samples(X)

def score_pca(k):
    p = PCA(n_components=k, random_state=SEED).fit(Xtr)
    rec = p.inverse_transform(p.transform(X))
    return ((X - rec) ** 2).sum(axis=1), (X - rec) ** 2

def run(name, score, mask):
    d = w[mask].copy(); d["score"] = score[mask]; return d

# --- step 2, cell 4 ---
results, cfg_scores = [], {}
s = score_baseline(); d = run("baseline", s, val_mask); thr = tune_threshold(d)
results.append(dict(model="Baseline: TP2 1h mean", config="-", **summarise(d, thr))); cfg_scores[("Baseline: TP2 1h mean", "-")] = (s, thr)
for ne, ms in itertools.product([100, 300], [256, 1024]):
    s = score_iforest(ne, ms); d = run("if", s, val_mask); thr = tune_threshold(d)
    results.append(dict(model="Isolation Forest", config=f"n={ne}, max_samples={ms}", **summarise(d, thr))); cfg_scores[("Isolation Forest", f"n={ne}, max_samples={ms}")] = (s, thr)
for k in [3, 5, 8, 12]:
    s, _ = score_pca(k); d = run("pca", s, val_mask); thr = tune_threshold(d)
    results.append(dict(model="PCA reconstruction error", config=f"components={k}", **summarise(d, thr))); cfg_scores[("PCA reconstruction error", f"components={k}")] = (s, thr)
val_results = pd.DataFrame(results)
val_results["n_det"] = val_results.detected.str.split("/").str[0].astype(int)
val_results

# --- step 2, cell 5 ---
best = {}
for model, grp in val_results.groupby("model", sort=False):
    row = grp.sort_values(["n_det", "mean_lead_h", "fa_per_day"], ascending=[False, False, True]).iloc[0]
    best[model] = (row.config, cfg_scores[(model, row.config)])
final_val = val_results.loc[[val_results[(val_results.model == m) & (val_results.config == best[m][0])].index[0] for m in best],
                            ["model", "config", "threshold", "fa_per_day", "detected", "mean_lead_h"]]
final_val.to_csv(OUT_DIR + "/validation_results.csv", index=False)
final_val   # COPY THIS TABLE into the report (Task 4 results)

# --- step 2, cell 6 ---
rows = []
for model, (cfg, (s, thr)) in best.items():
    d = run(model, s, val_mask)
    for h in [6, 12, 24, 48]:
        det = detections(d, thr, pre_hours=h)
        rows.append(dict(model=model, warning_window_h=h, detected=f"{int(det.detected.sum())}/{len(det)}", mean_lead_h=round(det.lead_h.mean(), 2) if len(det) else np.nan))
pd.DataFrame(rows).pivot(index="warning_window_h", columns="model", values="detected")

# --- step 2, cell 7 ---
fig, axs = plt.subplots(len(best), 1, figsize=(14, 3 * len(best)), sharex=True)
for ax, (model, (cfg, (s, thr))) in zip(np.atleast_1d(axs), best.items()):
    d = run(model, s, val_mask)
    ax.plot(d.win, d.score, lw=.5); ax.axhline(thr, color="k", ls="--", lw=1)
    for a, b in FAILURES:
        if d.win.min() <= a <= d.win.max(): ax.axvspan(a - pd.Timedelta(hours=PRE_HOURS), a, color="orange", alpha=.3); ax.axvspan(a, b, color="red", alpha=.3)
    ax.set_ylabel("score"); ax.set_title(f"{model} ({cfg}); dashed = alert threshold; orange = 24 h pre-failure, red = failure")
np.atleast_1d(axs)[-1].set_xlabel("Time"); plt.tight_layout()
plt.savefig(OUT_DIR + "/figures/fig_val_scores.png", dpi=150); plt.close()

# --- step 2, cell 8 ---
for model, (cfg, (s, thr)) in best.items():
    d = run(model, s, val_mask)
    print("\n==", model, cfg); print(detections(d, thr).to_string(index=False))
    a = d.loc[(d.score > thr) & (d.state == "normal"), "win"].sort_values()
    if len(a):
        ep = (a.diff() > pd.Timedelta(minutes=30)).cumsum()
        print("false alarm episodes (start, minutes):"); print(a.groupby(ep).agg(["min", "count"]).head(15).to_string())

# --- step 2, cell 9 ---
cfg_pca, (s_pca, thr_pca) = best["PCA reconstruction error"]
k = int(cfg_pca.split("=")[1]); _, contrib = score_pca(k)
C = pd.DataFrame(contrib, columns=FEATS, index=w.index)
for a, b in FAILURES:
    m_ = ((w.win >= a - pd.Timedelta(hours=PRE_HOURS)) & (w.win < a) & val_mask).values
    if m_.sum():
        print("pre-failure", a.date(), "top features:", C[m_].mean().sort_values(ascending=False).head(4).round(2).to_dict())
fa_m = ((s_pca > thr_pca) & (w.state == "normal").values & val_mask)
print("false-alarm windows:", fa_m.sum(), "top features:", C[fa_m].mean().sort_values(ascending=False).head(4).round(2).to_dict() if fa_m.sum() else None)

# --- step 2, cell 10 ---
rows = []
for model, (cfg, (s, thr)) in best.items():
    d = run(model, s, test_mask)
    rows.append(dict(model=model, config=cfg, **summarise(d, thr)))
test_results = pd.DataFrame(rows); test_results.to_csv(OUT_DIR + "/test_results.csv", index=False)
test_results   # COPY into the report (Task 4, final results)

# --- step 2, cell 11 ---
fig, axs = plt.subplots(len(best), 1, figsize=(14, 3 * len(best)), sharex=True)
for ax, (model, (cfg, (s, thr))) in zip(np.atleast_1d(axs), best.items()):
    d = run(model, s, test_mask)
    ax.plot(d.win, d.score, lw=.5); ax.axhline(thr, color="k", ls="--", lw=1)
    for a, b in FAILURES:
        if d.win.min() <= a <= d.win.max(): ax.axvspan(a - pd.Timedelta(hours=PRE_HOURS), a, color="orange", alpha=.3); ax.axvspan(a, b, color="red", alpha=.3)
    ax.set_ylabel("score"); ax.set_title(f"TEST: {model} ({cfg})")
np.atleast_1d(axs)[-1].set_xlabel("Time"); plt.tight_layout()
plt.savefig(OUT_DIR + "/figures/fig_test_scores.png", dpi=150); plt.close()
