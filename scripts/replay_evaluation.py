"""Reproducir trazas verificadas de la matriz, sin volver a muestrear políticas."""
import argparse
import csv
import hashlib
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from _evaluation_files import blocks, digest, read_block, read_plan
from evaluate import CTFParallelEnv, game
from ctf.checkpoint import _atomic_path

COLORS = {"blue": "#1859bc", "red": "#c22e46"}
NAMES = {"propio": "MAPPO propio", "rllib": "MAPPO RLlib", "heuristic": "Heurístico", "random": "Random"}


@lru_cache
def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def frame(env, row):
    cell, top = 32, 90
    width = max(500, cell * env.size + 24)
    left = (width - cell * env.size) // 2
    im = Image.new("RGB", (width, top + env.size * cell + 44), "#122238")
    draw = ImageDraw.Draw(im)
    for i, team in enumerate(("blue", "red")):
        x = 10 + i * width // 2
        tag = "a" if row["side_a"] == team else "b"
        title = ("Azul" if not i else "Rojo") + "  ·  " + NAMES[row[f"algorithm_{tag}"]]
        draw.rounded_rectangle((x, 10, x + width//2 - 20, 46), 8, COLORS[team])
        draw.text((x+12, 28), title, "white", font(15), anchor="lm")
    draw.text((14, 68), f"{row['map_id']}    {env.size}×{env.size}    {env.n}v{env.n}",
              "#f1f5fc", font(15), anchor="lm")
    draw.text((width-14, 68), f"Paso {env.t} / {env.max_steps}", "#c9dcf4", font(15), anchor="rm")

    def center(pos):
        return left + int(pos[1])*cell + 16, top + int(pos[0])*cell + 16

    for r in range(env.size):
        for c in range(env.size):
            x, y = center((r, c))
            fill = "#e3ecfc" if c < env.size//2 else "#fbe6eb"
            draw.rectangle((x-16, y-16, x+15, y+15), fill, "#c7d0dd")
            if env.walls[r, c]:
                draw.rounded_rectangle((x-15, y-15, x+14, y+14), 4, "#435267")
    occupants = defaultdict(list)
    for agent in env.possible_agents:
        occupants[tuple(env.pos[agent])].append(agent)
    for team in COLORS:
        x, y = center(env.base[team])
        draw.rectangle((x-16, y-16, x+15, y+15), outline=COLORS[team], width=3)
    for pos, agents in occupants.items():
        x, y = center(pos)
        for j, agent in enumerate(agents):
            radius = 11 if len(agents) == 1 else 7
            dx = dy = 0
            if len(agents) > 1:
                dx, dy = (j % 2)*15-8, (j//2)*15-8
            cx, cy = x+dx, y+dy
            team = env.team(agent)
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), COLORS[team],
                         COLORS[env.enemy(team)] if env.carrying(agent) else "white",
                         width=3 if env.carrying(agent) else 1)
            draw.text((cx, cy), agent.split("_")[1], "white", font(radius+1), anchor="mm")
    for team in COLORS:
        if env.holder[team] is None:
            x, y = center(env.flag[team])
            draw.line((x-11, y-12, x-11, y+10), "#13243b", width=2)
            draw.polygon([(x-10, y-12), (x+7, y-6), (x-10, y)], COLORS[team], "white")
    if env.agents:
        carriers = [a for a in env.possible_agents if env.carrying(a)]
        text = "Portadores: " + (", ".join(a.replace("blue_", "Azul ").replace("red_", "Rojo ")
                                            for a in carriers) or "ninguno")
    else:
        text = {"blue": "Victoria azul", "red": "Victoria roja", "draw": "Empate"}[row["winner"]]
    draw.text((width//2, im.height-22), text, "white", font(16), anchor="mm")
    return im.convert("P", palette=Image.Palette.ADAPTIVE, colors=96)


class Recorded:
    def __init__(self, row):
        self.trace = row["actions"][1:]

    def act(self, obs, env, masks):
        return {a: int(self.trace[env.t * len(env.possible_agents) + env.possible_agents.index(a)])
                for a in obs}


def replay(row, cfg, output, fps=8):
    frames = []
    policy = Recorded(row)
    with closing(CTFParallelEnv(**cfg)) as env:
        actual = game(env, policy, policy, row["side_a"], int(row["scenario_seed"]),
                      record_actions=True, on_frame=lambda e: frames.append(frame(e, row)))
    for key, value in actual.items():
        if key != "seconds" and str(value) != row[key]:
            raise ValueError(f"Reproducción divergente en {key} para {row['pair_id']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_path(output) as tmp:
        frames[0].save(tmp, format="GIF", save_all=True, append_images=frames[1:], loop=0,
                       duration=[round(1000 / fps)] * (len(frames)-1) + [1500])


def select(rows, baselines):
    """Una partida por resultado disponible, más ejemplos de actividad o congestión."""
    direct = [r for r in rows if (r["algorithm_a"], r["algorithm_b"]) == ("propio", "rllib")]
    chosen = []
    for result in ("win", "loss", "draw"):
        candidates = sorted((r for r in direct if r["result"] == result), key=lambda r: int(r["length"]))
        if candidates:
            chosen.append((result, candidates[len(candidates)//2]))
    for key in ("passes", "strips", "rejected_moves"):
        if len(chosen) >= 3:
            break
        remaining = [r for r in direct if all(r is not prev for _, prev in chosen)]
        if remaining:
            def count(r):
                return int(r[key]) if key in r else int(r[key+"_a"]) + int(r[key+"_b"])
            chosen.append((key, max(remaining, key=count)))
    if baselines:
        groups = defaultdict(list)
        for r in rows:
            if r["algorithm_b"] in ("heuristic", "random"):
                groups[r["algorithm_a"], r["algorithm_b"]].append(r)
        for group in groups.values():
            group.sort(key=lambda r: int(r["length"]))
            chosen.append(("baseline", group[len(group)//2]))
    return chosen


def gallery(root, plan, fps):
    folder = root / "gifs"
    folder.mkdir(exist_ok=True)
    index = folder / "gif_index.csv"
    previous = {}
    if index.exists():
        with index.open(newline="") as file:
            previous = {r["file"]: r for r in csv.DictReader(file)}
    entries = []
    for path, name, n in blocks(root, plan):
        rows = read_block(path, plan, name, n)
        for reason, row in select(rows, name == "M1"):
            if (root / "STOP").exists():
                raise SystemExit(75)
            token = hashlib.sha256(str((row["pair_id"], row["side_a"], row["actions"], fps)).encode()).hexdigest()[:12]
            rel = f"{n}v{n}/{name}/{row['algorithm_a']}_{row['algorithm_b']}_{reason}_{token}.gif"
            output = folder / rel
            if not output.exists() or previous.get(rel, {}).get("sha256") != digest(output):
                print("GIF", rel, flush=True)
                replay(row, dict(plan["maps"][name], n_per_team=n, shaping_scale=0.0), output, fps)
            entries.append(dict(file=rel, reason=reason, sha256=digest(output), fps=fps,
                                **{k: v for k, v in row.items() if k != "actions"}))
        with _atomic_path(index) as tmp, tmp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    print(f"{len(entries)} GIFs verificados en {folder}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/evaluation_final"))
    p.add_argument("--fps", type=int, choices=range(1, 31), default=8)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gallery", action="store_true")
    mode.add_argument("--row", type=int, help="número de partida en evaluation_all.csv, desde 1")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    plan = read_plan(args.root)
    if args.gallery:
        gallery(args.root, plan, args.fps)
        return
    with (args.root / "consolidated/evaluation_all.csv").open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 1):
            if i == args.row:
                output = args.out or args.root / "gifs" / f"partida_{i}.gif"
                if output.exists():
                    p.error(f"Ya existe {output}")
                cfg = dict(plan["maps"][row["map_id"]], n_per_team=int(row["n_per_team"]), shaping_scale=0.0)
                replay(row, cfg, output, args.fps)
                print(output)
                return
    p.error("Fila fuera de rango")


if __name__ == "__main__":
    main()
