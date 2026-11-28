"""Train and compare plug-in predictors on held-out vehicles.

Models: logistic regression (interpretable baseline), random forest, XGBoost,
and a GRU that reads each vehicle's last 14 days as a sequence.

Usage: python -m evplug.train <outputs_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(sys.argv[1])
SEED = 7
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

panel = pd.read_parquet(OUT / "panel.parquet")
cal = pd.read_parquet(OUT / "calendar.parquet")

TODAY = ["km_today", "trips_today", "drove_today", "hours_since_last_trip", "last_trip_end_hour",
         "temp_today", "day_sessions", "day_kwh", "last_soc", "rural", "dow", "weekend", "month"]
HISTORY = ["y_prev", "night_rate_7", "night_rate_28", "km_7", "kwh_7", "active_7", "days_since_charge"]
STATIC = ["bev", "personal", "vtype"]
FEATS = TODAY + HISTORY + STATIC

panel["km_today"] = panel.km_today.clip(upper=800)
panel["days_since_charge"] = panel.days_since_charge.clip(upper=60)

# ---- split by vehicle: test vehicles are never seen in training -------------
veh = panel.vehicle_id.values
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
tr_idx, rest = next(gss.split(panel, groups=veh))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
va_r, te_r = next(gss2.split(panel.iloc[rest], groups=veh[rest]))
va_idx, te_idx = rest[va_r], rest[te_r]
split = np.empty(len(panel), dtype=object)
split[tr_idx], split[va_idx], split[te_idx] = "train", "val", "test"
panel["split"] = split
assert not set(veh[tr_idx]) & set(veh[te_idx])
print({k: (int((split == k).sum()), panel[split == k].vehicle_id.nunique()) for k in ["train", "val", "test"]})

X = panel[FEATS].astype(float)
y = panel.y.values
tr, va, te = (split == "train"), (split == "val"), (split == "test")


def evaluate(name, p_val, p_test):
    # threshold chosen on validation vehicles only
    ths = np.linspace(0.05, 0.9, 86)
    th = ths[np.argmax([f1_score(y[va], p_val >= t) for t in ths])]
    r = {"model": name,
         "auc": roc_auc_score(y[te], p_test),
         "pr_auc": average_precision_score(y[te], p_test),
         "f1": f1_score(y[te], p_test >= th),
         "accuracy": float(((p_test >= th) == y[te]).mean()),
         "brier": brier_score_loss(y[te], p_test),
         "threshold": float(th)}
    for grp, m in [("personal", panel.personal.values[te] == 1), ("fleet", panel.personal.values[te] == 0)]:
        r[f"auc_{grp}"] = roc_auc_score(y[te][m], p_test[m])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return r


results, preds = [], {}

# ---- 0. habit-only rule: "plugs in tonight at its 28-day rate" ----------------
p = panel.night_rate_28.fillna(0).values
results.append(evaluate("Habit rule (28-day rate)", p[va], p[te])); preds["habit"] = p[te]

# ---- 1. logistic regression ---------------------------------------------------
lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                   LogisticRegression(max_iter=2000, C=1.0))
lr.fit(X[tr], y[tr])
results.append(evaluate("Logistic regression", lr.predict_proba(X[va])[:, 1], lr.predict_proba(X[te])[:, 1]))
preds["logit"] = lr.predict_proba(X[te])[:, 1]
names = list(lr[0].get_feature_names_out(FEATS))
coef = pd.Series(lr[-1].coef_[0], index=names).sort_values(key=abs, ascending=False)
coef.to_csv(OUT / "logit_coefficients.csv", header=["std_coef"])

# ---- 2. random forest ---------------------------------------------------------
rf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                   RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=2, random_state=SEED))
rf.fit(X[tr], y[tr])
results.append(evaluate("Random forest", rf.predict_proba(X[va])[:, 1], rf.predict_proba(X[te])[:, 1]))
preds["rf"] = rf.predict_proba(X[te])[:, 1]

# ---- 3. XGBoost ---------------------------------------------------------------
xg = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=5, eval_metric="aucpr",
                       early_stopping_rounds=100, n_jobs=2, random_state=SEED)
xg.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
results.append(evaluate("XGBoost", xg.predict_proba(X[va])[:, 1], xg.predict_proba(X[te])[:, 1]))
preds["xgb"] = xg.predict_proba(X[te])[:, 1]
xg.save_model(OUT / "xgb.json")

# ---- 4. GRU over the last 14 days --------------------------------------------
# Daily sequence built from the full calendar (incl. days the logger was quiet),
# using only days before d. "Today" (pre-18:00) and static features join at the head.
SEQ_LEN = int(sys.argv[2]) if len(sys.argv) > 2 else 28
cal = cal.sort_values(["vehicle_id", "date"]).reset_index(drop=True)
cal["km_log"] = np.log1p(cal.km_full.clip(upper=800))
cal["kwh_log"] = np.log1p(cal.kwh_all.clip(upper=300))
cal["trips_log"] = np.log1p(cal.trips_today)
cal["day_chg"] = (cal.day_sessions > 0).astype(float)
cal["dow_sin"] = np.sin(2 * np.pi * pd.to_datetime(cal.date).dt.dayofweek / 7)
cal["dow_cos"] = np.cos(2 * np.pi * pd.to_datetime(cal.date).dt.dayofweek / 7)
SEQ_F = ["y", "day_chg", "kwh_log", "km_log", "trips_log", "observed", "dow_sin", "dow_cos"]
seq_mat = cal[SEQ_F].astype(float).values.astype(np.float32)
pos = pd.Series(np.arange(len(cal)), index=pd.MultiIndex.from_frame(cal[["vehicle_id", "date"]]))
row = pos.loc[list(zip(panel.vehicle_id, panel.date))].values
first = cal.groupby("vehicle_id").cumcount().values
# pad with zeros where a vehicle has fewer than SEQ_LEN prior days
seq_mat = np.vstack([seq_mat, np.zeros((1, seq_mat.shape[1]), np.float32)])
win = row[:, None] - np.arange(SEQ_LEN, 0, -1)[None, :]   # days d-SEQ_LEN .. d-1
win = np.where(win >= (row - first[row])[:, None], win, len(seq_mat) - 1)
SEQ = seq_mat[win]                              # (N, SEQ_LEN, F)

HEAD = TODAY + STATIC
imp = SimpleImputer(strategy="median", add_indicator=True).fit(panel.loc[tr, HEAD].astype(float))
sc = StandardScaler().fit(imp.transform(panel.loc[tr, HEAD].astype(float)))
H = sc.transform(imp.transform(panel[HEAD].astype(float))).astype(np.float32)


class PlugGRU(nn.Module):
    def __init__(self, f_seq, f_head, hid=64):
        super().__init__()
        self.gru = nn.GRU(f_seq, hid, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hid + f_head, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, s, h):
        _, z = self.gru(s)
        return self.head(torch.cat([z[-1], h], 1)).squeeze(1)


def gru_predict(model, idx):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 8192):
            b = idx[i:i + 8192]
            out.append(torch.sigmoid(model(torch.from_numpy(SEQ[b]), torch.from_numpy(H[b]))).numpy())
    return np.concatenate(out)


model = PlugGRU(len(SEQ_F), H.shape[1])
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
lossf = nn.BCEWithLogitsLoss()
tri, vai, tei = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
yt = torch.from_numpy(y.astype(np.float32))
best, best_state, bad = -1, None, 0
for ep in range(30):
    model.train(); np.random.shuffle(tri)
    for i in range(0, len(tri), 1024):
        b = tri[i:i + 1024]
        opt.zero_grad()
        loss = lossf(model(torch.from_numpy(SEQ[b]), torch.from_numpy(H[b])), yt[b])
        loss.backward(); opt.step()
    ap = average_precision_score(y[va], gru_predict(model, vai))
    print(f"epoch {ep}: val PR-AUC {ap:.4f}")
    if ap > best:
        best, best_state, bad = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= 4:
            break
model.load_state_dict(best_state)
torch.save(model.state_dict(), OUT / "gru.pt")
results.append(evaluate(f"GRU ({SEQ_LEN}-day sequence)", gru_predict(model, vai), gru_predict(model, tei)))
preds["gru"] = gru_predict(model, tei)

# blend: average of XGBoost and GRU probabilities
pv_x, pv_g = xg.predict_proba(X[va])[:, 1], gru_predict(model, vai)
results.append(evaluate("XGBoost + GRU blend", (pv_x + pv_g) / 2, (preds["xgb"] + preds["gru"]) / 2))
preds["blend"] = (preds["xgb"] + preds["gru"]) / 2

# vehicle-level bootstrap: resample test vehicles, 95% CI for PR-AUC
tv = panel.vehicle_id.values[te]
uv = np.unique(tv)
by_v = {v: np.where(tv == v)[0] for v in uv}
rng_b = np.random.default_rng(SEED)
boot = {k: [] for k in preds}
for _ in range(500):
    ix = np.concatenate([by_v[v] for v in rng_b.choice(uv, len(uv))])
    if y[te][ix].sum() == 0:
        continue
    for k, p in preds.items():
        boot[k].append(average_precision_score(y[te][ix], p[ix]))
for k in ["gru", "blend"]:
    d = np.array(boot[k]) - np.array(boot["xgb"])
    print(f"{k} - xgb PR-AUC: mean {d.mean():+.4f}, 95% CI [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")
ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
diffs = {f"{k}_minus_xgb": [float(np.percentile(np.array(boot[k]) - np.array(boot["xgb"]), q)) for q in (2.5, 97.5)]
         for k in ["gru", "blend", "logit", "rf"]}
json.dump({"pr_auc_ci": ci, "diff_ci": diffs}, open(OUT / "bootstrap.json", "w"), indent=2)

# GRU attribution: how much does PR-AUC drop when each input group is shuffled?
rng = np.random.default_rng(SEED)
base_ap = average_precision_score(y[te], preds["gru"])
gru_imp = {}
groups = {f"history: {f}": ("seq", [SEQ_F.index(f)]) for f in SEQ_F}
groups.update({f"today/static: {f}": ("head", [i for i, n in enumerate(list(imp.get_feature_names_out(HEAD)))
                                              if n == f or n == f"missingindicator_{f}"]) for f in HEAD})
for name, (kind, cols) in groups.items():
    drops = []
    for _ in range(3):
        perm = rng.permutation(len(tei))
        S2, H2 = SEQ[tei].copy(), H[tei].copy()
        if kind == "seq":
            S2[:, :, cols] = S2[perm][:, :, cols]
        else:
            H2[:, cols] = H2[perm][:, cols]
        with torch.no_grad():
            model.eval()
            p2 = torch.sigmoid(model(torch.from_numpy(S2), torch.from_numpy(H2))).numpy()
        drops.append(base_ap - average_precision_score(y[te], p2))
    gru_imp[name] = float(np.mean(drops))
pd.Series(gru_imp).sort_values(ascending=False).to_csv(OUT / "gru_permutation_importance.csv", header=["pr_auc_drop"])

# ---- save ---------------------------------------------------------------------
pd.DataFrame(results).to_csv(OUT / "metrics.csv", index=False)
test = panel.loc[te, ["vehicle_id", "date", "personal", "y"]].copy()
for k, v in preds.items():
    test[f"p_{k}"] = v
test.to_parquet(OUT / "test_predictions.parquet", index=False)
panel[["vehicle_id", "date", "split"]].to_parquet(OUT / "split.parquet", index=False)
json.dump({"features": FEATS, "seq_features": SEQ_F, "seq_len": SEQ_LEN, "seed": SEED,
           "n": {k: int((split == k).sum()) for k in ["train", "val", "test"]}},
          open(OUT / "run_config.json", "w"), indent=2)
print(pd.DataFrame(results).round(4).to_string(index=False))
