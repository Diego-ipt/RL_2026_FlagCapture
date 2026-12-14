"""Partidas emparejadas en CPU. Selectores RUN[:EPOCH], rllib:RUN[:EPOCH],
actors:archivo.pt, heuristic y random. --suite recorre los siete enfrentamientos.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from _load import FrozenPolicy, make_policy  # noqa: E402
from ctf.env import CTFParallelEnv, TEAMS  # noqa: E402

MAPS = yaml.safe_load((ROOT / "configs/evaluation_maps.yaml").read_text())
TEST_SEED = 50_000_000


def env_options(configs, overrides):
    base = next((cfg["env"] for cfg in configs if cfg), MAPS["M1"])
    cfg = dict(base)
    if any(k in overrides for k in ("map_type", "map_file", "map_data", "obstacle_density")):
        for key in ("map_type", "map_file", "map_data", "obstacle_density", "symmetry"):
            cfg.pop(key, None)
    cfg.update(overrides)
    cfg.update(shaping_scale=0.0, shaping_decay="none", fixed_map=False)
    for key, default in (("n_per_team", 2), ("view_radius", 3)):
        for source in configs:
            if source and source["env"].get(key, default) != cfg.get(key, default):
                raise ValueError(f"{key} incompatible con el actor de {source.get('run_name', 'checkpoint')}")
    return cfg


def metadata(policy, name, tag):
    data = dict(algorithm=name, run="", checkpoint="", train_seed="", train_steps="")
    if isinstance(policy, FrozenPolicy):
        b = policy.bundle
        data.update(algorithm=b["algorithm"], run=b["run"], checkpoint=b["epoch"],
                    train_seed=b["config"].get("seed"), train_steps=b["steps"])
    return {f"{key}_{tag}": value for key, value in data.items()}


def reset_policy(policy, seed):
    if isinstance(policy, FrozenPolicy):
        policy.generator.manual_seed(seed)
    else:
        policy.rng = np.random.default_rng(seed)


@torch.inference_mode()
def game(env, a, b, side, seed, *, record_actions=False, on_frame=None):
    start = perf_counter()
    obs, infos = env.reset(seed=seed, options={"regenerate_map": True})
    spawns = json.dumps({k: env.pos[k].tolist() for k in env.possible_agents}, separators=(",", ":"))
    map_hash = hashlib.sha256(env.walls.tobytes()).hexdigest()
    other = env.enemy(side)
    players = ((a, side), (b, other))
    trace = bytearray()
    if on_frame:
        on_frame(env)
    # Flujos distintos para A y B, idénticos al repetir la pareja con colores invertidos.
    for i, (player, _) in enumerate(players):
        reset_policy(player, 2 * seed + i)
    while env.agents:
        actions = {}
        for player, color in players:
            local = {k: v for k, v in obs.items() if env.team(k) == color}
            masks = {k: infos[k]["action_mask"] for k in local}
            context = None if isinstance(player, FrozenPolicy) else env
            chosen = player.act(local, env=context, masks=masks)
            if chosen.keys() != local.keys() or any(not (0 <= x < len(masks[k]) and masks[k][x])
                                                   for k, x in chosen.items()):
                raise RuntimeError(f"Acción ausente o inválida para {color} con semilla {seed}")
            actions.update(chosen)
        if record_actions:
            trace.extend(actions[k] for k in env.possible_agents)
        obs, _, _, _, infos = env.step(actions)
        if on_frame:
            on_frame(env)
    winner = infos["blue_0"]["winner"]
    result = "draw" if winner is None else "win" if winner == side else "loss"
    row = dict(scenario_seed=seed, map_hash=map_hash, spawns=spawns, **env.map_info,
               size=env.size, n_per_team=env.n, view_radius=env.r, max_steps=env.max_steps,
               side_a=side, side_b=other, winner=winner or "draw", result=result,
               score={"win": 1, "draw": 0.5, "loss": 0}[result], length=env.t,
               return_a=env.ret[side], return_b=env.ret[other], seconds=perf_counter() - start)
    if record_actions:
        # Un dígito por agente en el orden possible_agents, sin perder ceros en hojas de cálculo.
        row["actions"] = "a" + "".join(map(str, trace))
    for key in ("rejected_moves", "forced_moves", "bfs_calls"):
        row[key] = env.stats[key]
    for tag, color in (("a", side), ("b", other)):
        for key in ("passes", "pickups", "strips", "returns"):
            row[f"{key}_{tag}"] = env.stats[f"{key}_{color}"]
    return row


def paired_games(env, a, b, seed, pairs, match_id, *, record_actions=False):
    for index in range(pairs):
        rows = [game(env, a, b, side, seed + index, record_actions=record_actions) for side in TEAMS]
        if any(rows[0][key] != rows[1][key] for key in ("map_hash", "spawns")):
            raise RuntimeError("La pareja de partidas no comparte escenario")
        for row in rows:
            yield dict(pair_id=f"{match_id}/{seed + index}", **row)


def suite_matches(teams, seeds, maps):
    for name in maps:
        for n in teams:
            cfg = dict(MAPS[name], n_per_team=n)
            for seed in seeds:
                own = f"propio_{n}v{n}_s{seed}"
                ray = f"rllib:rllib_{n}v{n}_s{seed}"
                yield name, cfg, own, ray
                for bot in ("heuristic", "random"):
                    yield name, cfg, own, bot
                    yield name, cfg, ray, bot
            yield name, cfg, "heuristic", "random"
            yield name, cfg, "random", "random"


def matches(args):
    if args.suite:
        yield from suite_matches(args.teams, args.seeds, args.maps)
        return
    path = args.env_config
    if not path and args.a in ("random", "heuristic") and args.b in ("random", "heuristic"):
        path = args.config
    if path in MAPS:
        yield path, MAPS[path], args.a, args.b
    elif path:
        path = Path(path)
        data = yaml.safe_load(path.read_text())
        cfg = dict(data.get("env", data))
        if cfg.get("map_file"):
            cfg["map_file"] = path.parent / cfg["map_file"]
        yield path.stem, cfg, args.a, args.b
    else:
        yield "checkpoint", {}, args.a, args.b


def run(args):
    torch.set_num_threads(1)

    @lru_cache(maxsize=24)
    def load(spec):
        return make_policy(spec, stochastic=args.stochastic, root=args.runs_root)

    writer = None
    with ExitStack() as stack:
        for map_id, options, spec_a, spec_b in matches(args):
            a, name_a, ca = load(spec_a)
            # Random vs Random y autoenfrentamientos necesitan RNG independientes.
            b, name_b, cb = (load(spec_b) if spec_a != spec_b else
                             make_policy(spec_b, stochastic=args.stochastic, root=args.runs_root))
            cfg = env_options((ca, cb), options)
            if args.suite:
                for policy in (a, b):
                    if isinstance(policy, FrozenPolicy):
                        bundle = policy.bundle
                        if (bundle["epoch"] != 600 or bundle["steps"] != 600 * 2048 or
                                bundle["config"]["seed"] != int(bundle["run"].split("_s")[-1]) or
                                bundle["config"]["env"]["size"] != 10):
                            raise ValueError(f"Checkpoint definitivo incompatible para {bundle['run']}")
            mode = "stochastic" if args.stochastic else "greedy"
            with closing(CTFParallelEnv(**cfg)) as env:
                match = f"{args.experiment}/{mode}/{map_id}/{env.n}v{env.n}/{name_a}/{name_b}"
                if args.dry_run:
                    print(match)
                    continue
                if writer is None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    file = stack.enter_context(args.output.open("x", newline=""))
                header = dict(experiment=args.experiment, map_id=map_id, mode=mode,
                              **metadata(a, name_a, "a"), **metadata(b, name_b, "b"))
                counts = {key: Counter() for key in ("total", *TEAMS)}
                for row in paired_games(env, a, b, args.seed, args.episodes // 2, match):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=[*header, *row])
                        writer.writeheader()
                    writer.writerow({**header, **row})
                    if row["side_a"] == "red":
                        file.flush()
                    for key in ("total", row["side_a"]):
                        counts[key][row["result"]] += 1
                print(match, "V/E/D de A", *(f"{k}={c['win']}/{c['draw']}/{c['loss']}"
                                           for k, c in counts.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--a", "--run")
    mode.add_argument("--suite", action="store_true")
    parser.add_argument("--b", "--opponent", default="random")
    parser.add_argument("--episodes", type=int, default=200, help="partidas por cruce, número par")
    parser.add_argument("--seed", type=int, default=TEST_SEED, help="primera semilla de escenario")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--config", default="M1", help="configuración para dos bots")
    parser.add_argument("--env-config", help="ID del catálogo o archivo YAML con parámetros del entorno")
    parser.add_argument("--teams", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--maps", nargs="+", choices=MAPS, default=["M1"])
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--experiment", default="ctf")
    parser.add_argument("--output", "--csv", type=Path, default=Path("evaluation.csv"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.episodes < 2 or args.episodes % 2 or args.seed < 0:
        parser.error("se requieren partidas positivas y pares y una semilla no negativa")
    if args.suite and args.env_config:
        parser.error("usa --maps en la suite")
    if args.suite and args.seed < TEST_SEED:
        parser.error(f"la suite reserva semillas de test a partir de {TEST_SEED}")
    if any(len(values) != len(set(values)) for values in (args.maps, args.teams, args.seeds)):
        parser.error("los mapas, equipos y semillas no pueden repetirse")
    try:
        run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
