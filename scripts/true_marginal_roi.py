"""Write each channel's true average and marginal ROI for the seeds a study ran.

Average ROI is total incremental revenue over total spend; marginal ROI is what
the next dollar earns at historical spend, which is what a budget move earns.

    python scripts/true_marginal_roi.py --reports reports
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from mmmrecovery.planning import marginal_roi
from mmmrecovery.simulate import SimConfig, simulate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    seeds = json.loads((args.reports / "run_info.json").read_text())["seeds_done"]
    rows = []
    for seed in seeds:
        sim = simulate(SimConfig(), seed=seed)
        for channel, average, marginal in zip(sim.truth["channel"], sim.truth["roi"],
                                              marginal_roi(sim)):
            rows.append({"seed": seed, "channel": channel, "average_roi": average,
                         "marginal_roi": marginal})
    out = args.reports / "true_marginal_roi.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
