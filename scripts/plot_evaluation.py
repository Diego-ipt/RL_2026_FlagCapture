"""Genera figuras PNG y tablas CSV desde los resúmenes de la evaluación CTF."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(propio="Propio", rllib="RLlib", heuristic="Heurístico", random="Random")
PAIRS = [("propio", "rllib"), ("propio", "heuristic"), ("rllib", "heuristic"),
         ("propio", "random"), ("rllib", "random"), ("heuristic", "random"), ("random", "random")]
LABELS = [f"{NAMES[a]} – {NAMES[b]}" for a, b in PAIRS]
INK, GRAY, LINE = "#142d43", "#496275", "#dbe4ea"
BLUE, RED, TEAL, ORANGE = "#275cb2", "#b6425e", "#007669", "#b74b19"
WDL = [TEAL, "#dae4ec", ORANGE]
DIV = LinearSegmentedColormap.from_list("balance", ["#a93c13", "#ffe1be", "#f7f9fa", "#a3e2d4", "#006459"])
SEQ = LinearSegmentedColormap.from_list("scale", ["#f1f6fa", "#99cde2", "#327ba9", "#103459"])
KEY = ["map_id", "n_per_team", "algorithm", "opponent"]


def read_data(folder):
    frames = []
    for suffix, extra in [("map", []), ("seed", ["replica"]), ("color", ["color"]), ("team", [])]:
        df = pd.read_csv(folder / f"summary_by_{suffix}.csv")
        keys = KEY + extra if suffix != "team" else KEY[1:] + ["max_steps"]
        if df.duplicated(keys).any() or df.empty:
            raise ValueError(f"Grupos vacíos o duplicados en summary_by_{suffix}")
        if not np.allclose(df.win_rate + df.loss_rate + df.draw_rate, 1) or not np.allclose(
                df.score, df.win_rate + df.draw_rate / 2):
            raise ValueError(f"Tasas incoherentes en summary_by_{suffix}")
        frames.append(df)
    maps, seeds, colors, teams = frames
    if len(pd.concat(frames)[["experiment", "mode"]].drop_duplicates()) != 1:
        raise ValueError("Usa un solo experimento y modo de evaluación por ejecución")
    for df, column, expected in [(seeds, "replica", maps.replicas), (colors, "color", 2)]:
        groups = df.groupby(KEY)
        idx = pd.MultiIndex.from_frame(maps[KEY])
        if (len(groups) != len(maps) or not np.all(groups[column].nunique().reindex(idx).to_numpy() == expected)
                or not np.allclose(groups.score.mean().reindex(idx), maps.score)
                or not np.array_equal(groups.games.sum().reindex(idx), maps.games)):
            raise ValueError(f"El desglose por {column} no coincide con los totales")
    raw = folder / "evaluation_all.csv"
    games = maps.set_index(["algorithm", "opponent"]).loc[PAIRS, "games"].sum()
    if raw.exists():
        counts = pd.read_csv(raw, usecols=["map_id", "n_per_team", "algorithm_a", "algorithm_b"]).groupby(
            ["map_id", "n_per_team", "algorithm_a", "algorithm_b"]).size()
        if counts.sum() != games or not np.array_equal(maps.set_index(KEY).games.reindex(counts.index), counts):
            raise ValueError("El CSV de partidas y los resúmenes no coinciden")
    return frames, int(games)


def grid(ax, table, low=0, high=100, cmap=DIV, fmt=".1f"):
    vals = table.to_numpy(float)
    img = ax.imshow(vals, cmap=cmap, vmin=low, vmax=high, aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(length=0, pad=6, labelsize=13)
    ax.set_xticks(np.arange(len(table.columns)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(table)+1)-.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for (i, j), x in np.ndenumerate(vals):
        r, g, b, _ = cmap(img.norm(x))
        color = "white" if .299*r + .587*g + .114*b < .56 else INK
        ax.text(j, i, "—" if np.isnan(x) else format(x, fmt), ha="center", va="center",
                fontsize=12, color=GRAY if np.isnan(x) else color)


def pair_rows(df, pairs=PAIRS):
    return df.set_index(["algorithm", "opponent"]).loc[pairs]


def panel(ax, name):
    ax.set_title(name, fontsize=15, fontweight="normal", pad=9)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


class Report:
    def __init__(self, args, frames):
        self.args = args
        self.maps, self.seeds, self.colors, self.teams = frames
        self.ns = sorted(self.maps.n_per_team.unique())
        self.base = args.reference
        self.ref = self.maps[self.maps.map_id == self.base]
        if self.ref.empty:
            raise ValueError(f"Falta el mapa de referencia {self.base}. Usa --reference con otro ID")
        self.count = 0
        self.rep = sorted(self.seeds.query("algorithm == 'propio'").replica.unique())

    @contextmanager
    def page(self, slug, title, *, rows=1, cols=None, height=None, legend=False):
        self.count += 1
        fig, axes = plt.subplots(rows, cols or len(self.ns), squeeze=False,
                                 figsize=(15, height or (7.6 if rows > 1 else 5.6)),
                                 layout="constrained")
        fig.suptitle(title, fontsize=17, fontweight="normal")
        try:
            yield axes
            if legend:
                # Una leyenda compartida evita repetir etiquetas en cada panel.
                items = {}
                for ax in axes.flat:
                    handles, labels = ax.get_legend_handles_labels()
                    for label, handle in zip(labels, handles):
                        items.setdefault(label, handle)
                fig.legend(list(items.values()), list(items), loc="outside lower center", ncol=len(items))
            fig.savefig(self.args.out / f"{self.count:02d}_{slug}.png", dpi=self.args.dpi)
        finally:
            plt.close(fig)

    def baseline(self):
        with self.page("enfrentamientos", f"Matriz de puntuación (%) en {self.base}",
                       height=5.2) as axs:
            for i, (ax, n) in enumerate(zip(axs[0], self.ns)):
                mat = self.ref[self.ref.n_per_team == n].pivot(index="algorithm", columns="opponent",
                                                              values="score").reindex(index=NAMES, columns=NAMES)
                mat.index = mat.columns = list(NAMES.values())
                panel(ax, f"{n}v{n}")
                grid(ax, 100*mat)
                ax.set_xlabel("Rival")
                if i:
                    ax.tick_params(axis="y", labelleft=False)
                else:
                    ax.set_ylabel("Equipo evaluado")
                ax.tick_params(axis="x", labelrotation=24)
        with self.page("resultados", f"Resultados por enfrentamiento en {self.base}", legend=True) as axs:
            for i, (ax, n) in enumerate(zip(axs[0], self.ns)):
                df = pair_rows(self.ref[self.ref.n_per_team == n])
                panel(ax, f"{n}v{n}")
                start = np.zeros(len(df))
                for j, (key, lab) in enumerate(zip(["win_rate", "draw_rate", "loss_rate"], ["Victoria", "Empate", "Derrota"])):
                    bars = ax.barh(range(len(df)), df[key], left=start, height=.68, color=WDL[j], label=lab)
                    ax.bar_label(bars, labels=[f"{v:.0%}" if v >= .12 else "" for v in df[key]],
                                 label_type="center", color=INK if j == 1 else "white", weight="normal", fontsize=12)
                    start += df[key].values
                ax.set_yticks(range(len(df)), LABELS if i == 0 else [""]*len(df))
                ax.invert_yaxis()
                ax.set_xlim(0, 1)
                ax.set_xticks([0,.5,1], ["0 %","50 %","100 %"])
        with self.page("semillas", f"Puntuación por semilla en {self.base}", legend=True) as axs:
            for i, (ax,n) in enumerate(zip(axs[0], self.ns)):
                df = self.seeds[(self.seeds.map_id == self.base) & (self.seeds.n_per_team == n)]
                panel(ax, f"{n}v{n}")
                y = np.arange(5)
                for j, seed in enumerate(self.rep):
                    x = pair_rows(df[df.replica == seed], PAIRS[:5]).score
                    ax.scatter(x, y + (j-(len(self.rep)-1)/2)*.137, color=[TEAL, BLUE, ORANGE][j%3],
                               marker=["o","s","^"][j%3], s=55, label=f"Semilla {seed}", zorder=4)
                agg = pair_rows(self.ref[self.ref.n_per_team == n], PAIRS[:5])
                ax.errorbar(agg.score, y+.30, xerr=agg.score_sd.fillna(0), fmt="D", color=INK, capsize=3, ms=5,
                            label="Media ± 1 DE")
                ax.set_yticks(y+.06, LABELS[:5] if not i else [""]*5)
                ax.invert_yaxis()
                ax.set_xticks([0,.25,.5,.75,1])
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.grid(axis="x", color=LINE)

    def scenarios(self):
        info = self.maps.drop_duplicates("map_id").copy()
        info["type"] = np.select([info.map_id.eq("M7"), info.obstacle_density.eq(0), info.symmetry],
                                 ["Corredores", "Abierto", "Simétrico"], default="Asimétrico")
        info = info.sort_values(["size","type","map_id"]).set_index("map_id")
        names = [f"{k}   {r['size']}×{r['size']} {r.type.lower()}" for k, r in info.iterrows()]
        specs = [("generalizacion", "Puntuación por escenario", "score", False),
                 ("cambio", f"Cambio de puntuación respecto a {self.base}", "score", True),
                 ("empates", "Empates por escenario", "draw_rate", False),
                 ("duracion", "Duración media de las partidas", "length", False)]
        for slug, title, metric, delta in specs:
            values = []
            for n in self.ns:
                df = self.maps[self.maps.n_per_team == n]
                cols = [df[(df.algorithm == a) & (df.opponent == b)].set_index("map_id")[metric]
                        for a,b in PAIRS[:5]]
                mat = pd.concat(cols, axis=1).reindex(info.index)
                mat.columns = ["P–L", "P–H", "L–H", "P–R", "L–R"]
                if delta:
                    mat = mat - mat.loc[self.base]
                values.append(mat if metric == "length" else mat*100)
            limit = max(1, np.nanmax(np.abs(np.stack(values))))
            unit = "puntos porcentuales" if delta else ("pasos" if metric == "length" else "%")
            with self.page(slug, f"{title} ({unit})", height=7.2) as axs:
                axs[0,0].figure.supxlabel("P = Propio     L = RLlib     H = Heurístico     R = Random", fontsize=12)
                for i,(ax,n,mat) in enumerate(zip(axs[0], self.ns, values)):
                    panel(ax, f"{n}v{n}")
                    mat.index = names if i == 0 else [""]*len(mat)
                    grid(ax, mat, -limit if delta else 0, limit if delta or metric=="length" else 100,
                         DIV if metric=="score" else SEQ, "+.1f" if delta else ".1f")

    def detail(self):
        with self.page("colores", f"Puntuación por color en {self.base}", legend=True) as axs:
            for i,(ax,n) in enumerate(zip(axs[0],self.ns)):
                panel(ax, f"{n}v{n}")
                df = self.colors[(self.colors.n_per_team == n) & (self.colors.map_id == self.base)]
                pairs = [PAIRS[0], PAIRS[0][::-1], *PAIRS[1:5]]
                y = np.arange(len(pairs))
                blue,red = [pair_rows(df[df.color == color], pairs).score for color in ("blue","red")]
                ax.hlines(y, blue, red, color="#afbdcb", linewidth=3)
                ax.scatter(blue, y-.04, s=65, color=BLUE, label="Azul", zorder=3)
                ax.scatter(red, y+.04, s=65, color=RED, marker="D", label="Rojo", zorder=3)
                ax.set_yticks(y, [f"{NAMES[a]} – {NAMES[b]}" for a,b in pairs] if i == 0 else [""]*len(y))
                ax.set_ylim(len(y)-.5,-.5)
                ax.set_xlim(-.04,1.04)
                ax.set_xticks([0,.25,.5,.75,1])
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.grid(axis="x",color=LINE)

        duels = self.seeds[((self.seeds.algorithm == "propio") & (self.seeds.opponent == "rllib")) |
                           ((self.seeds.algorithm == "rllib") & (self.seeds.opponent == "propio"))].copy()
        events = {"pickups":"Recogidas", "passes":"Pases", "strips":"Quites", "returns":"Devoluciones",
                  "rejected_moves":"Movimientos rechazados", "forced_moves":"Movimientos forzados", "bfs_calls":"Llamadas a BFS"}
        for key in events:
            duels[key+"_100"] = duels[key] * 100 / duels.length
        duels.to_csv(self.args.out / "eventos_por_semilla.csv",index=False)
        ref_duels = duels[duels.map_id == self.base]
        show_bfs = not ref_duels.forced_moves.any()
        del events["forced_moves" if show_bfs else "bfs_calls"]
        for absolute in (True,False):
            tag = "por partida" if absolute else "por 100 pasos"
            with self.page("eventos" if absolute else "tasas", f"Propio frente a RLlib en {self.base} · Eventos {tag}",
                           rows=2, cols=3, legend=True) as axs:
                for ax,(key,lab) in zip(axs.flat,events.items()):
                    panel(ax,lab)
                    field = key if absolute else key+"_100"
                    data = ref_duels.groupby(["algorithm","n_per_team"])[field].mean()
                    x = np.arange(len(self.ns))
                    for alg, dx, col in ([("propio",0,GRAY)] if key in ("rejected_moves", "forced_moves", "bfs_calls") else
                                         [("propio",-.185,TEAL),("rllib",.185,BLUE)]):
                        bars = ax.bar(x+dx, data.loc[alg].reindex(self.ns), width=.34, color=col,
                                      label=NAMES[alg] if dx else "Partida")
                        labels = [f"{v:.0f}" if v >= 100 else f"{v:.2g}" for v in bars.datavalues]
                        ax.bar_label(bars, labels=labels, padding=3, fontsize=11)
                    ax.set_xticks(x,[f"{n}v{n}" for n in self.ns])
                    ax.margins(y=.29)
                    ax.grid(axis="y",color=LINE)
        with self.page("escalabilidad", "Puntuación media por equipo (±1 DE)", cols=2,
                       rows=self.teams.max_steps.nunique(), legend=True) as axs:
            for i,h in enumerate(sorted(self.teams.max_steps.unique())):
                for j,rival in enumerate(("heuristic","random")):
                    ax = axs[i,j]
                    panel(ax, f"Contra {NAMES[rival]}    ·    {h} pasos")
                    for alg,col,dx in [("propio",TEAL,-.035),("rllib",BLUE,.035)]:
                        g = self.teams.query("algorithm == @alg and opponent == @rival and max_steps == @h").sort_values("n_per_team")
                        ax.errorbar(g.n_per_team+dx,g.score,yerr=g.score_sd.fillna(0),color=col,marker="o",
                                    linewidth=2,capsize=4,label=NAMES[alg])
                    ax.set_xticks(self.ns,[f"{n}v{n}" for n in self.ns])
                    ax.set_ylim(min(0,ax.get_ylim()[0]),max(1,ax.get_ylim()[1]))
                    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                    ax.grid(axis="y",color=LINE)

    def training(self):
        logs, rows = {}, []
        for alg in ("propio","rllib"):
            for n in self.ns:
                for seed in self.rep:
                    file = self.args.runs / f"{alg}_{n}v{n}_s{seed}" / "metrics.csv"
                    if not file.exists():
                        print(f"Se omiten las figuras de entrenamiento. Falta {file}")
                        return
                    df = pd.read_csv(file)
                    if not df.env_steps.is_monotonic_increasing or df.env_steps.duplicated().any():
                        raise ValueError(f"Pasos repetidos o desordenados en {file}")
                    last = df.iloc[-1]
                    rows.append(dict(algorithm=alg,n_per_team=n,seed=seed,env_steps=last.env_steps,
                                     agent_steps=last.agent_steps,minutes=df.sec.sum()/60,
                                     throughput=last.env_steps/df.sec.sum()))
                    window = self.args.smooth
                    games = df.episodes.rolling(window,min_periods=1).sum()
                    logs[alg,n,seed] = df[["win_blue","win_red","draw_rate"]].mul(df.episodes,axis=0).rolling(
                        window,min_periods=1).sum().div(games,axis=0).set_index(df.env_steps)
        costs = pd.DataFrame(rows)
        costs.to_csv(self.args.out/"coste_por_semilla.csv",index=False)
        if costs.env_steps.nunique() != 1:
            print("Presupuestos distintos. Se omite la comparación de entrenamientos.")
            return
        with self.page("aprendizaje", f"Resultados en self-play (media móvil de {window} bloques)",
                       rows=2, legend=True) as axs:
            for i,alg in enumerate(("propio","rllib")):
                for ax,n in zip(axs[i],self.ns):
                    panel(ax, f"{NAMES[alg]}    ·    {n}v{n}")
                    mean = pd.concat([logs[alg,n,s] for s in self.rep]).groupby(level=0).mean()
                    for k,c,lab in zip(mean,[BLUE,RED,GRAY],["Gana azul","Gana rojo","Empate"]):
                        ax.plot(mean.index/1e6, mean[k],color=c,lw=1.5,label=lab)
                    if i == 1:
                        ax.set_xlabel("Pasos de entorno (millones)")
                    ax.set_ylim(-.02,1.02)
                    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                    ax.grid(axis="y",color=LINE)
        with self.page("coste", "Coste de entrenamiento por equipo", cols=2, legend=True) as axs:
            for ax,k,lab in zip(axs[0],["minutes","throughput"],["Duración en minutos","Pasos de entorno por segundo"]):
                panel(ax,lab)
                for alg,col,dx in [("propio",TEAL,-.18),("rllib",BLUE,.18)]:
                    sub = costs[costs.algorithm == alg]
                    vals = sub.groupby("n_per_team")[k].mean()
                    ax.bar(vals.index+dx,vals,width=.33,color=col,label=NAMES[alg])
                    ax.scatter(sub.n_per_team+dx,sub[k],color="white",edgecolor=INK,zorder=4)
                ax.set_xticks(self.ns, [f"{n}v{n}" for n in self.ns])
                ax.grid(axis="y",color=LINE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"runs/evaluation_final/consolidated")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--reference",default="M1",help="mapa de referencia")
    parser.add_argument("--runs",type=Path,default=ROOT/"runs")
    parser.add_argument("--evaluation-only",action="store_true",help="omitir curvas y coste del entrenamiento")
    parser.add_argument("--smooth",type=int,default=15)
    parser.add_argument("--dpi",type=int,default=180)
    args = parser.parse_args()
    if args.smooth < 1 or args.dpi < 1:
        parser.error("smooth y dpi deben ser positivos")
    args.out = args.out or args.input.parent / f"figuras_{args.reference}"
    frames, games = read_data(args.input)
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"text.color":INK, "xtick.color":INK, "ytick.color":INK, "axes.labelcolor":INK,
                         "xtick.labelsize":13, "ytick.labelsize":13, "axes.labelsize":13, "legend.fontsize":12,
                         "axes.spines.top":False,"axes.spines.bottom":False,"axes.spines.right":False,
                         "axes.spines.left":False,"font.size":12,"legend.frameon":False})
    report = Report(args, frames)
    report.baseline()
    report.scenarios()
    report.detail()
    if not args.evaluation_only:
        report.training()
    print(f"{games} partidas · {report.count} figuras PNG y tablas CSV en {args.out}")


if __name__ == "__main__":
    main()
