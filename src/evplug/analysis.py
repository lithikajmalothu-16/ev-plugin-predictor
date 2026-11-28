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
from sklearn.metrics import brier_score_loss  # noqa: E402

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
        out[name] = {"ece": expected_calibration_error(tp.y.values, tp[col].values),
                     "brier": float(brier_score_loss(tp.y, tp[col]))}
    ax.set_xlabel("Predicted probability of plugging in")
    ax.set_ylabel("Observed share that plugged in")
    ax.set_title("Calibration on held-out vehicles", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "calibration.png", dpi=160)
    plt.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("fig_dir", type=Path)
    args = ap.parse_args(argv)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    tp = pd.read_parquet(args.out_dir / "test_predictions.parquet")
    result = {"calibration": calibration(tp, args.fig_dir)}
    json.dump(result, open(args.out_dir / "analysis.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
