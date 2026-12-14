"""Plan y validación de bloques CSV de la evaluación emparejada."""
import csv
import hashlib
import json
from pathlib import Path

from evaluate import suite_matches


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def blocks(root, plan):
    for name in plan["maps"]:
        for n in plan["teams"]:
            yield root / f"{n}v{n}" / f"{name}.csv", name, n


def schedule(plan, name, n):
    pairs = plan["episodes"][name] // 2
    for _, _, a, b in suite_matches([n], plan["seeds"], [name]):
        def label(spec):
            return spec if spec in ("heuristic", "random") else spec.removeprefix("rllib:") + "@600"

        match = f"{plan['experiment']}/greedy/{name}/{n}v{n}/{label(a)}/{label(b)}"
        for seed in range(plan["seed"], plan["seed"] + pairs):
            yield a, b, match, seed


def validate(rows, plan, name, n, *, partial=False):
    """Cada bloque debe ser el prefijo exacto del plan, sin duplicados ni huecos."""
    expected = list(schedule(plan, name, n))
    if len(rows) % 2 or len(rows) > 2 * len(expected) or (not partial and len(rows) != 2 * len(expected)):
        raise ValueError(f"Cantidad de partidas incorrecta en {name}/{n}v{n}")
    scenarios = {}
    cfg = plan["maps"][name]
    for i, row in enumerate(rows):
        a, b, match, seed = expected[i // 2]
        side = "red" if i % 2 else "blue"
        scenario = row["map_hash"], row["spawns"]
        winner = row["winner"]
        result = "draw" if winner == "draw" else "win" if winner == side else "loss"
        if (None in row or None in row.values() or row["pair_id"] != f"{match}/{seed}"
                or row["experiment"] != plan["experiment"] or row["mode"] != "greedy"
                or row["side_a"] != side or row["side_b"] != ("blue" if i % 2 else "red")
                or int(row["scenario_seed"]) != seed or row["map_id"] != name
                or int(row["n_per_team"]) != n or int(row["size"]) != cfg["size"]
                or int(row["max_steps"]) != cfg["max_steps"] or int(row["view_radius"]) != 3
                or scenarios.setdefault(seed, scenario) != scenario
                or winner not in ("blue", "red", "draw") or row["result"] != result
                or float(row["score"]) != {"win": 1, "loss": 0, "draw": 0.5}[result]
                or float(row["return_a"]) != -float(row["return_b"])
                or float(row["return_a"]) != 2 * float(row["score"]) - 1
                or not 0 < int(row["length"]) <= cfg["max_steps"]
                or not row["actions"].startswith("a") or set(row["actions"][1:]) - set("0123456")
                or len(row["actions"]) != 1 + 2 * n * int(row["length"])):
            raise ValueError(f"Partida inconsistente en {name}/{n}v{n}, fila {i+2}")
        for tag, spec in (("a", a), ("b", b)):
            run = spec.removeprefix("rllib:")
            if row[f"algorithm_{tag}"] != run.split("_")[0]:
                raise ValueError(f"Algoritmo incorrecto en {match}")
            if spec not in ("heuristic", "random") and (
                    row[f"run_{tag}"] != run or row[f"checkpoint_{tag}"] != "600"
                    or row[f"train_seed_{tag}"] != run[-1] or row[f"train_steps_{tag}"] != "1228800"):
                raise ValueError(f"Checkpoint incorrecto en {match}")


def read_block(path, plan, name, n):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    validate(rows, plan, name, n)
    return rows


def read_plan(root):
    return json.loads((Path(root) / "experiment_config.json").read_text())
