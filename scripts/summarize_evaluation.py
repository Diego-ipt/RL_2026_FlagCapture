"""Consolidación verificada y estadísticas por réplica de entrenamiento."""
import argparse
import csv
from pathlib import Path

from _evaluation_files import blocks, read_block, read_plan
from ctf.checkpoint import _atomic_path

KEYS = ["experiment", "mode", "n_per_team", "algorithm", "opponent"]
SCENARIO = ["map_id", "size", "max_steps", "symmetry"]
RATES = ["win_rate", "draw_rate", "loss_rate", "score", "length", "reward",
         "pickups", "passes", "strips", "returns", "rejected_moves", "forced_moves", "bfs_calls",
         "obstacle_density"]


def perspectives(rows):
    """A y B se analizan desde su propio lado. Random–Random se cuenta una sola vez."""
    for row in rows:
        for tag, other in (("a", "b"), ("b", "a")):
            if tag == "b" and row["algorithm_a"] == row["algorithm_b"]:
                continue
            side = row[f"side_{tag}"]
            win = row["winner"] == side
            draw = row["winner"] == "draw"
            yield dict(experiment=row["experiment"], mode=row["mode"], n_per_team=int(row["n_per_team"]),
                       algorithm=row[f"algorithm_{tag}"], opponent=row[f"algorithm_{other}"],
                       replica=row["train_seed_a"] or row["train_seed_b"] or "bots",
                       color=side, **{key: row[key] for key in SCENARIO},
                       win_rate=int(win), draw_rate=int(draw), loss_rate=int(not win and not draw),
                       score=int(win) + 0.5 * draw, reward=float(row[f"return_{tag}"]),
                       **{key: int(row[f"{key}_{tag}"]) for key in ("pickups", "passes", "strips", "returns")},
                       **{key: float(row[key]) for key in ("length", "rejected_moves", "forced_moves",
                                                           "bfs_calls", "obstacle_density")})


def summarize(root):
    import pandas as pd

    plan = read_plan(root)
    dest = root / "consolidated"
    dest.mkdir(exist_ok=True)
    per_seed, per_color = [], []
    writer = None
    count = 0
    with _atomic_path(dest / "evaluation_all.csv") as tmp, tmp.open("w", newline="") as file:
        for path, name, n in blocks(root, plan):
            rows = read_block(path, plan, name, n)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            count += len(rows)
            df = pd.DataFrame(perspectives(rows))
            for extra, target in (([], per_seed), (["color"], per_color)):
                group = df.groupby(KEYS + SCENARIO + ["replica"] + extra)
                stats = group[RATES].mean()
                stats["games"] = group.size()
                target.append(stats.reset_index())

    seeds = pd.concat(per_seed, ignore_index=True)
    colors = pd.concat(per_color, ignore_index=True)

    def aggregate(frame, keys):
        group = frame.groupby(keys)
        means = group[RATES].mean()
        means["score_sd"] = group.score.std()
        means["win_rate_sd"] = group.win_rate.std()
        means["replicas"] = group.size()
        means["games"] = group.games.sum()
        return means.reset_index()

    # Primero promediar mapas por igual dentro de cada réplica y horizonte.
    teams = seeds.groupby(KEYS + ["max_steps", "replica"])
    macro = teams[RATES].mean()
    macro["games"] = teams.games.sum()
    tables = dict(seed=seeds, map=aggregate(seeds, KEYS + SCENARIO),
                  color=aggregate(colors, KEYS + SCENARIO + ["color"]),
                  team=aggregate(macro.reset_index(), KEYS + ["max_steps"]))
    for label, frame in tables.items():
        with _atomic_path(dest / f"summary_by_{label}.csv") as tmp:
            frame.to_csv(tmp, index=False)
    print(f"Verificadas y consolidadas {count} partidas en {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/evaluation_final"))
    summarize(parser.parse_args().root)
