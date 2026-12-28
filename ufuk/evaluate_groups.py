import sys

import numpy as np
import polars as pl

from ufuk.config import clean_parquet
from ufuk.evaluate import GAPS, load, pick_window, score
from ufuk.groups import group_of

Q_VALUES = [0.0003, 0.001, 0.002, 0.004, 0.007, 0.01, 0.02, 0.04, 0.08]
CUTS_PER_SHIP = 5


def ship_groups(day):
    types = (
        pl.scan_parquet(clean_parquet(day))
        .filter(pl.col("ship_type") != "Undefined")
        .group_by("mmsi")
        .agg(pl.col("ship_type").mode().sort().first())
        .collect()
    )
    return {mmsi: group_of(kind) for mmsi, kind in types.iter_rows()}


def split_windows(day, rng):
    """Her gemi ya ayar ya da test tarafına gider, ikisine birden asla."""
    groups = ship_groups(day)
    tune, test = {}, {}
    for (mmsi,), ship in load(day).group_by("mmsi", maintain_order=True):
        side = tune if rng.random() < 0.5 else test
        table = ship.drop("mmsi").to_numpy().T
        for _ in range(CUTS_PER_SHIP):
            window = pick_window(table, rng)
            if window is not None:
                side.setdefault(groups.get(mmsi, "diğer"), []).append(window)
    return tune, test


def coverage(r):
    return 100 * (r[:, :, 0] < r[:, :, 2]).mean(axis=0)


def choose_q(windows):
    return min(Q_VALUES, key=lambda q: abs(coverage(score(windows, q)) - 95).mean())


def main(day):
    tune, test = split_windows(day, np.random.default_rng(42))
    single = choose_q([w for windows in tune.values() for w in windows])
    print(f"Tek q (bütün gemiler): {single}\n")

    for group in sorted(tune):
        q = choose_q(tune[group])
        old, new = score(test[group], single), score(test[group], q)
        old_r, new_r = np.median(old[:, :, 2], axis=0), np.median(new[:, :, 2], axis=0)
        old_c, new_c = coverage(old), coverage(new)

        print(f"{group}: q = {q}, ayar anı {len(tune[group])}, test anı {len(test[group])}")
        print("  sessizlik    tek q yarıçap (içinde)     grup q yarıçap (içinde)")
        for i, gap in enumerate(GAPS):
            print(
                f"  {gap:>6} dk {old_r[i]:>12.0f} m (%{old_c[i]:.1f})"
                f" {new_r[i]:>14.0f} m (%{new_c[i]:.1f})"
            )
        print()


if __name__ == "__main__":
    main(sys.argv[1])
