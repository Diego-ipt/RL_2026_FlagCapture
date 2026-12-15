"""¿Qué pasa si cambia el mapa? Evalúa modelos entrenados en 10x10 en mapas que nunca vieron.

El actor recibe una ventana local alrededor del agente (mismo tamaño en cualquier mapa),
así que un modelo entrenado en 10x10 puede jugar en 8x8, 14x14, 18x18... sin reentrenar.
Cada mapa se juega contra Random y contra el bot heurístico (que también se adapta solo).

python scripts/generalize.py --runs sp2_fix_s0 sp2_fix_s1 sp2_fix_s2
python scripts/generalize.py --runs sp2_fix_s0 --episodes 50          # prueba rápida
Salida: runs/generalize/resultados.csv, resumen.csv y generalizacion.png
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

from _load import make_policy  # noqa: E402
from _match import make_env, play, summarize  # noqa: E402

# max_steps escala con el tamaño (15 pasos por celda de lado, como el 150 de 10x10);
# los obstáculos escalan con el área. Los 'asimétr.' no reflejan los obstáculos: cada equipo ve
# un mapa distinto (en 100 partidas, alternando colores, la ventaja se compensa).
MAPS = {
    "8x8":              dict(size=8, n_boxes=1, n_walls=1, max_steps=120),
    "10x10 (entren.)":  dict(),
    "10x10 + obstác.":  dict(n_boxes=4, n_walls=4),
    "10x10 asimétr.":   dict(n_boxes=4, n_walls=4, symmetric_map=False),
    "14x14":            dict(size=14, n_boxes=4, n_walls=4, max_steps=210),
    "14x14 asimétr.":   dict(size=14, n_boxes=4, n_walls=4, max_steps=210, symmetric_map=False),
    "18x18":            dict(size=18, n_boxes=6, n_walls=6, max_steps=270),
}
OPPONENTS = ("random", "heuristic")
COLORS = {"random": "#257de0", "heuristic": "#f47230"}  # paleta categórica, slots 1 y 2
LABELS = {"random": "vs Random", "heuristic": "vs Heurístico"}

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="runs entrenados (p. ej. sp2_fix_s0 sp2_fix_s1)")
ap.add_argument("--maps", nargs="+", default=list(MAPS), choices=list(MAPS))
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--out", default="runs/generalize")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

rows = []
for run in a.runs:
    pa, na, cfg = make_policy(run, a.seed, a.stochastic)
    for mname in a.maps:
        env = make_env(cfg["env"], MAPS[mname])
        for opp in OPPONENTS:
            pb, _, _ = make_policy(opp, a.seed + 1, a.stochastic)
            s = summarize(play(pa, pb, env, a.episodes, a.seed))
            rows.append(dict(run=na, mapa=mname, rival=opp, **s))
            print(f"{na:22s} {mname:16s} {LABELS[opp]:14s} win={s['win']:.0%} draw={s['draw']:.0%} "
                  f"loss={s['loss']:.0%} len={s['len']:.0f}  (azul {s['win_as_blue']:.0%} / rojo {s['win_as_red']:.0%})",
                  flush=True)

df = pd.DataFrame(rows)
df.to_csv(out / "resultados.csv", index=False)
res = (df.groupby(["mapa", "rival"], sort=False)[["win", "draw", "loss", "len"]]
       .agg(["mean", "std"]).round(3))
res.to_csv(out / "resumen.csv")
print("\nPromedio sobre runs (mean, std):\n", res)

# gráfico: % de victorias de MAPPO por mapa, una barra por rival (media ± desv. entre runs)
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(a.maps))
w = 0.38
for i, opp in enumerate(OPPONENTS):
    d = df[df.rival == opp].groupby("mapa", sort=False)["win"]
    m, sd = d.mean().reindex(a.maps) * 100, d.std().reindex(a.maps).fillna(0) * 100
    pos = x + (i - 0.5) * (w + 0.02)
    ax.bar(pos, m, w, color=COLORS[opp], label=LABELS[opp], zorder=2)
    if len(a.runs) > 1:
        ax.errorbar(pos, m, yerr=sd, fmt="none", ecolor="#444444", elinewidth=1, capsize=3, zorder=3)
    for px, v in zip(pos, m):
        ax.text(px, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color="#333333")
ax.set_xticks(x, a.maps)
ax.set_ylim(0, 110)
ax.set_ylabel("% de victorias de MAPPO")
n_runs = f"{len(a.runs)} semillas, media ± desv." if len(a.runs) > 1 else a.runs[0]
ax.set_title(f"Generalización a mapas no vistos (entrenado en 10x10; {n_runs})", fontsize=10)
ax.grid(axis="y", color="#e5e5e5", zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(out / "generalizacion.png", dpi=150)
print(f"\nGuardado en {out}/ (resultados.csv, resumen.csv, generalizacion.png)")
