"""Export the window explorer's data from the backtest outputs.

Run from the repository root after `make all`, through `make explorer EXPLORER_HTML=<page>`, or:

    uv run python scripts/export_explorer_data.py --html <path to the explorer page>

The hosted page is jesstran.co/projects/commodity-tsmom/explorer.

It reads results/positions.csv, results/returns_daily.csv, results/benchmarks_daily.csv and
data/futures_panel.csv, writes data.json next to the page, and, when --html is given, replaces the
inline <script id="data"> block in that page with the fresh data.

Per-instrument contributions are weight held that day x that day's clipped return (the engine's own
return rule: change over the absolute previous price, clipped to +/-50%). Their daily sum must equal
the strategy's gross return; the script stops if it does not.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

SCALE = 1e6  # returns stored as integers in millionths to keep the file small


def build(root: Path) -> dict:
    pos = pd.read_csv(root / "results/positions.csv", index_col=0, parse_dates=True)
    prices = pd.read_csv(root / "data/futures_panel.csv", index_col=0, parse_dates=True)
    rd = pd.read_csv(root / "results/returns_daily.csv", index_col=0, parse_dates=True)
    bd = pd.read_csv(root / "results/benchmarks_daily.csv", index_col=0, parse_dates=True)

    rets = (prices.diff() / prices.shift().abs()).clip(-0.5, 0.5).reindex(pos.index).fillna(0)
    contrib = pos * rets

    gap = (contrib.sum(axis=1) - rd["gross"].reindex(pos.index)).abs().max()
    if gap > 1e-9:
        raise SystemExit(f"Contributions do not reconcile to gross returns (max gap {gap:.2e}).")

    def q(series: pd.Series) -> list:
        return [None if pd.isna(v) else int(round(v * SCALE)) for v in series.reindex(pos.index)]

    return {
        "d": [d.strftime("%Y-%m-%d") for d in pos.index],
        "net": q(rd["net"]),
        "vt": q(bd["ew_vol_targeted_net"]),
        "bc": q(bd["external"]),
        "assets": list(pos.columns),
        "c": {a: q(contrib[a]) for a in pos.columns},
        "w": {a: [int(round(v * 1e4)) for v in pos[a].fillna(0)] for a in pos.columns},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="repository root")
    ap.add_argument("--html", help="explorer page whose inline data block to replace")
    args = ap.parse_args()

    data = json.dumps(build(Path(args.root)), separators=(",", ":"))
    out_dir = Path(args.html).parent if args.html else Path(args.root)
    (out_dir / "data.json").write_text(data)

    if args.html:
        page = Path(args.html).read_text()
        pat = re.compile(r'(<script id="data" type="application/json">)(.*?)(</script>)', re.S)
        if not pat.search(page):
            raise SystemExit('No <script id="data"> block found in the page.')
        page = pat.sub(lambda m: m.group(1) + data + m.group(3), page, count=1)
        Path(args.html).write_text(page)
    print(f"Wrote {len(data) / 1e6:.2f} MB of explorer data.")


if __name__ == "__main__":
    main()
