"""¿Se coordinan? Mide qué hace cada agente y dibuja mapas de calor de sus posiciones.

Si aparecen roles, un agente del equipo pasa más tiempo cerca de su base (defensor) y el
otro en la mitad rival, recogiendo la bandera (atacante). Todo se mide en el marco de cada
equipo: su base propia siempre queda a la IZQUIERDA (el rojo se refleja), para comparar.

python scripts/roles.py --run sp2_fix_s0                       # MAPPO azul vs MAPPO rojo del mismo run
python scripts/roles.py --run sp2_fix_s0 --b heuristic         # MAPPO vs heurístico (MAPPO de ambos colores)
python scripts/roles.py --run heuristic --b heuristic          # referencia: roles fijos del bot
Salida: runs/roles/<run>_vs_<b>.png y .csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from _load import make_policy  # noqa: E402
from _match import make_env, parse_overrides  # noqa: E402
from ctf.env import STRIP, TEAMS  # noqa: E402

# rampa secuencial de un solo tono (azul), de "casi nunca" (blanco) a "siempre" (oscuro)
CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run entrenado (o 'heuristic')")
ap.add_argument("--b", default=None, help="rival; por defecto el mismo run (self-play azul vs rojo)")
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--seed", type=int, default=2024)
ap.add_argument("--config", default="configs/selfplay_2v2_walls_fix.yaml")
ap.add_argument("--env", nargs="*", default=[], metavar="CLAVE=VALOR")
ap.add_argument("--out", default="runs/roles")
a = ap.parse_args()

pa, na, cfg = make_policy(a.run, a.seed, a.stochastic)
selfplay = a.b is None
pb, nb, cfg_b = (pa, na, cfg) if selfplay else make_policy(a.b, a.seed + 1, a.stochastic)
if cfg is None and cfg_b is None:
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
env = make_env((cfg or cfg_b)["env"], parse_overrides(a.env))
S = env.size
agents = list(env.possible_agents)
heat = {x: np.zeros((S, S)) for x in agents}
st = {x: dict(pasos=0, mitad_propia=0, dist_base=0.0, recoge=0, quita=0, porta=0, anota=0) for x in agents}

for k in range(a.episodes):
    side = "blue" if (selfplay or k % 2 == 0) else "red"  # contra otro rival, MAPPO alterna color
    obs, _ = env.reset(seed=a.seed + k)
    while env.agents:
        if selfplay:
            acts = pa.act(obs, env)
        else:
            acts = {**pa.act({x: o for x, o in obs.items() if x.startswith(side)}, env),
                    **pb.act({x: o for x, o in obs.items() if not x.startswith(side)}, env)}
        before = dict(env.holder)
        strips_before = {tm: env.stats[f"strips_{tm}"] for tm in TEAMS}
        for x in env.agents:
            tm = env.team(x)
            r, c = env.pos[x]
            cc = c if tm == "blue" else S - 1 - c  # marco del equipo: base propia a la izquierda
            if not (selfplay or tm == side):  # contra otro rival: solo se mide a MAPPO
                continue
            key = x
            heat[key][r, cc] += 1
            s = st[key]
            s["pasos"] += 1
            s["mitad_propia"] += bool(env.in_half(tm, env.pos[x]))
            s["dist_base"] += np.abs(env.pos[x] - env.base[tm]).sum()
            s["porta"] += env.carrying(x)
        carriers = {tm: env.holder[env.enemy(tm)] for tm in TEAMS}
        obs, _, _, _, info = env.step(acts)
        for x, act in acts.items():
            tm = env.team(x)
            if not (selfplay or tm == side):
                continue
            key = x
            en = env.enemy(tm)
            if env.holder[en] == x and before[en] is None:
                st[key]["recoge"] += 1
            if act == STRIP and env.stats[f"strips_{tm}"] > strips_before[tm]:
                st[key]["quita"] += 1
                strips_before[tm] += 1
            if info.get(x, info.get("blue_0", {})).get("winner") == tm and carriers[tm] == x:
                st[key]["anota"] += 1

# en partidas contra otro rival, cada color es "MAPPO jugando de ese color"
rows = []
for key in agents:
    s = st[key]
    if s["pasos"] == 0:
        continue
    n = s["pasos"]
    rows.append(dict(agente=key, **{"% tiempo en mitad propia": round(100 * s["mitad_propia"] / n, 1),
                                    "dist. media a base propia": round(s["dist_base"] / n, 2),
                                    "% tiempo portando bandera": round(100 * s["porta"] / n, 1),
                                    "recogidas de bandera": s["recoge"], "quitas": s["quita"],
                                    "anotaciones": s["anota"]}))
df = pd.DataFrame(rows)
tag = f"{na.split('@')[0]}_vs_{'self' if selfplay else nb.split('@')[0]}"
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"{tag}.csv", index=False)
print(f"{na} vs {'sí mismo' if selfplay else nb} — {a.episodes} partidas, "
      f"{'estocástico' if a.stochastic else 'greedy'}, mapa {S}x{S}"
      + ("" if selfplay else " (solo se miden los agentes de MAPPO)"))
print(df.to_string(index=False))

# mapas de calor: una fila por equipo, una columna por agente (mismo marco y misma escala)
keys = [k for k in agents if st[k]["pasos"]]
teams = [t for t in TEAMS if any(k.startswith(t) for k in keys)]
n_id = len(agents) // 2
fig, axes = plt.subplots(len(teams), n_id, figsize=(3.1 * n_id + 0.8, 3.3 * len(teams)),
                         squeeze=False, layout="constrained")
frac = {k: heat[k] / max(1, heat[k].sum()) for k in keys}
vmax = max(f.max() for f in frac.values())
for i, tm in enumerate(teams):
    for j in range(n_id):
        ax, k = axes[i][j], f"{tm}_{j}"
        im = ax.imshow(frac[k], cmap=CMAP, vmin=0, vmax=vmax)
        ax.plot(0, S // 2, marker="s", ms=9, mfc="none", mec="#d03b3b", mew=2)  # base propia
        ax.axvline(S / 2 - 0.5, color="#9c9c9c", lw=1, ls="--")  # mitad del mapa
        s = st[k]
        ax.set_title(f"{k}  ·  mitad propia {100 * s['mitad_propia'] / s['pasos']:.0f}%\n"
                     f"recoge {s['recoge']} · quita {s['quita']} · anota {s['anota']}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.8, label="fracción del tiempo en la celda")
quien = f"{na}: azul vs rojo" if selfplay else f"{na} (medido) vs {nb}"
fig.suptitle(f"Posiciones por agente — {quien}\nbase propia a la izquierda (cuadro rojo); línea = mitad del mapa",
             fontsize=10)
fig.savefig(out / f"{tag}.png", dpi=150, bbox_inches="tight")
print(f"\nGuardado en {out}/{tag}.png y .csv")
