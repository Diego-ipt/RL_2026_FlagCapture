"""Utilidades compartidas por los scripts de evaluación."""
from ctf.env import CTFParallelEnv


def parse_overrides(items):
    """['size=14', 'n_walls=4'] -> {'size': 14, 'n_walls': 4} (int/float/bool si se puede)."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not _:
            raise ValueError(f"override inválido '{it}', se espera clave=valor")
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        else:
            v = {"true": True, "false": False}.get(v.lower(), v)
        out[k] = v
    return out


def make_env(env_cfg, overrides=None):
    """Crea el entorno con la config del run más cambios (p. ej. otro tamaño de mapa).
    El actor funciona en cualquier tamaño porque su observación es una ventana local."""
    return CTFParallelEnv(**{**env_cfg, **(overrides or {})})


def play(pa, pb, env, episodes=200, seed=12345):
    """A y B juegan `episodes` partidas, A la mitad de azul y la mitad de rojo.
    Devuelve una lista de dicts por partida: side, result, len, ret.
    En mapas asimétricos cada mapa se juega dos veces, una con cada color, para que
    ninguno salga favorecido por el sorteo del mapa."""
    paired = getattr(env, "map_options", {}).get("symmetry") in (False, "asymmetric")
    games = []
    for k in range(episodes):
        side = "blue" if k % 2 == 0 else "red"
        obs, _ = env.reset(seed=seed + (k // 2 if paired else k))
        ret = {"blue": 0.0, "red": 0.0}
        while env.agents:
            acts = {**pa.act({x: o for x, o in obs.items() if x.startswith(side)}, env),
                    **pb.act({x: o for x, o in obs.items() if not x.startswith(side)}, env)}
            obs, r, _, _, info = env.step(acts)
            ret["blue"] += r["blue_0"]
            ret["red"] += r["red_0"]
        w = info["blue_0"]["winner"]
        games.append(dict(side=side, result="win" if w == side else "draw" if w is None else "loss",
                          len=env.t, ret=ret[side], zs=abs(ret["blue"] + ret["red"])))
    return games


def summarize(games):
    n = len(games)
    out = {r: sum(g["result"] == r for g in games) / n for r in ("win", "draw", "loss")}
    out["len"] = sum(g["len"] for g in games) / n
    for sd in ("blue", "red"):
        gs = [g for g in games if g["side"] == sd]
        out[f"win_as_{sd}"] = sum(g["result"] == "win" for g in gs) / max(1, len(gs))
    return out
