"""Post-hoc analysis of test-set predictions: calibration, segments, fleet totals.

Usage: python -m evplug.analysis <outputs_dir> <figures_dir>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

MODELS = {"p_xgb": "XGBoost", "p_gru": "GRU", "p_blend": "XGBoost + GRU"}


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Average gap between predicted probability and observed rate, weighted by bin size."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def calibration(tp: pd.DataFrame, fig_dir: Path) -> dict:
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=1, label="perfect")
    out = {}
    for col, name in MODELS.items():
        frac, mean_p = calibration_curve(tp.y, tp[col], n_bins=10, strategy="uniform")
        ax.plot(mean_p, frac, marker="o", ms=3, lw=1.3, label=name)
        out[name] = {
            "ece": expected_calibration_error(tp.y.values, tp[col].values),
            "brier": float(brier_score_loss(tp.y, tp[col])),
        }
    ax.set_xlabel("Predicted probability of plugging in")
    ax.set_ylabel("Observed share that plugged in")
    ax.set_title("Calibration on held-out vehicles", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "calibration.png", dpi=160)
    plt.close()
    return out


def segments(tp: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Accuracy by vehicle group: where is the model strong or weak?"""
    d = tp.merge(panel[["vehicle_id", "date", "bev", "vtype", "weekend"]], on=["vehicle_id", "date"])
    d["Ownership"] = np.where(d.personal == 1, "Personal", "Fleet")
    d["Powertrain"] = np.where(d.bev == 1, "BEV", "PHEV")
    d["Vehicle type"] = d.vtype.map({0: "Passenger car", 1: "MPV / SUV", 2: "Bus"})
    d["Day"] = np.where(d.weekend == 1, "Weekend", "Weekday")
    rows = []
    for seg in ["Ownership", "Powertrain", "Vehicle type", "Day"]:
        for val, g in d.groupby(seg):
            if g.y.nunique() < 2:
                continue
            rows.append(
                {
                    "segment": seg,
                    "group": val,
                    "vehicles": g.vehicle_id.nunique(),
                    "vehicle_nights": len(g),
                    "plug_in_rate": g.y.mean(),
                    "pr_auc": average_precision_score(g.y, g.p_blend),
                    "roc_auc": roc_auc_score(g.y, g.p_blend),
                }
            )
    return pd.DataFrame(rows)


def fleet_totals(tp: pd.DataFrame, fig_dir: Path) -> dict:
    """Sum of predicted probabilities per night vs the actual number of cars that plugged in.

    This is the quantity a managed-charging operator plans around.
    """
    nightly = tp.groupby("date").agg(actual=("y", "sum"), predicted=("p_blend", "sum"), cars=("y", "size"))
    nightly = nightly[nightly.cars >= 20]  # nights with enough test cars observed
    err = nightly.predicted - nightly.actual
    out = {
        "nights": int(len(nightly)),
        "mean_cars": float(nightly.cars.mean()),
        "mean_actual": float(nightly.actual.mean()),
        "mae": float(err.abs().mean()),
        "wape": float(err.abs().sum() / nightly.actual.sum()),
        "bias": float(err.mean()),
    }
    nightly.index = pd.to_datetime(nightly.index)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(nightly.index, nightly.actual, lw=0.9, label="Actual plug-ins")
    ax.plot(nightly.index, nightly.predicted, lw=0.9, label="Predicted (sum of probabilities)")
    ax.set_ylabel("Test vehicles plugging in")
    ax.set_title(f"Fleet-level nightly forecast, held-out vehicles (WAPE {out['wape']:.1%})", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fleet_forecast.png", dpi=160)
    plt.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("fig_dir", type=Path)
    args = ap.parse_args(argv)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    tp = pd.read_parquet(args.out_dir / "test_predictions.parquet")
    panel = pd.read_parquet(args.out_dir / "panel.parquet")
    result = {"calibration": calibration(tp, args.fig_dir), "fleet_totals": fleet_totals(tp, args.fig_dir)}
    seg = segments(tp, panel)
    seg.round(4).to_csv(args.out_dir / "segments.csv", index=False)
    print(seg.round(3).to_string(index=False))
    json.dump(result, open(args.out_dir / "analysis.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
