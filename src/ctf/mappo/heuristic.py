"""Bot heurístico (baseline basado en reglas) para Capture the Flag.

A diferencia de MAPPO, lee el estado completo del entorno (posiciones, banderas,
paredes): es un rival "con trampa" de información, pensado como referencia fuerte.

Roles fijos por ID (en 1v1 el único agente hace de atacante):
  - Los primeros ceil(n/2) atacan y llevan la bandera rival a su base.
  - Los demás cubren puestos distintos e interceptan intrusos.

Reglas, en orden de prioridad, para cada agente:
  1. Si lleva la bandera rival -> camino más corto a su base.
  2. Si puede quitar la bandera (acción QUITAR válida) -> la quita.
  3. Si un rival lleva mi bandera -> el compañero más cercano lo persigue.
  4. Si mi bandera está en el suelo -> el compañero más cercano la devuelve.
  5. Si no: atacante -> bandera rival; defensor -> rival más cercano en mi mitad,
     o un puesto frente a la base.
Con prob. `eps` hace una acción válida al azar (evita bloqueos entre agentes).
"""
import numpy as np

from ctf.env import MOVES, N_ACTIONS, STRIP
from ctf.paths import bfs_path

_DIR = {(-1, 0): 1, (1, 0): 2, (0, 1): 3, (0, -1): 4}  # desplazamiento -> acción (global)


class HeuristicPolicy:
    def __init__(self, seed=None, eps=0.05):
        self.rng = np.random.default_rng(seed)
        self.eps = eps

    # ---- utilidades ----
    @staticmethod
    def _to_ego(act, team):
        """Acción global -> vista egocéntrica (el rojo tiene E/O intercambiados)."""
        return {3: 4, 4: 3}.get(act, act) if team == "red" else act

    def _step_towards(self, env, a, goal, mask):
        """Acción (egocéntrica) para dar un paso por el camino más corto hacia `goal`."""
        tm = env.team(a)
        start, goal = tuple(env.pos[a]), tuple(int(x) for x in goal)
        if start == goal and mask[0]:
            return 0
        # primero esquivando a los demás agentes; si no hay camino, solo paredes
        path = bfs_path(env.walls, start, goal, env._blocking(exclude=a)) \
            or bfs_path(env.walls, start, goal)
        if path and len(path) > 1:
            act = self._to_ego(_DIR[(path[1][0] - start[0], path[1][1] - start[1])], tm)
            if mask[act]:
                return act
        # movimiento bloqueado: la acción válida que más acerca al objetivo
        best, best_d = None, None
        for k in range(1, 5):
            ego = self._to_ego(k, tm)
            if not mask[ego]:
                continue
            q = env.pos[a] + MOVES[k]
            d = abs(q[0] - goal[0]) + abs(q[1] - goal[1])
            if best_d is None or d < best_d:
                best, best_d = ego, d
        return best if best is not None else int(np.flatnonzero(mask)[0])

    @staticmethod
    def _nearest(env, agents, target):
        return min(agents, key=lambda b: np.abs(env.pos[b] - target).sum())

    # ---- política ----
    def act(self, obs: dict, env=None, masks=None) -> dict:
        assert env is not None, "HeuristicPolicy necesita el entorno"
        out = {}
        for a in obs:
            mask = masks[a] if masks is not None and a in masks else env.action_mask(a)
            if self.rng.random() < self.eps:
                out[a] = int(self.rng.choice(np.flatnonzero(mask)))
                continue
            out[a] = int(self._decide(env, a, mask))
        return out

    def _decide(self, env, a, mask):
        tm, en = env.team(a), env.enemy(env.team(a))
        mates = [b for b in env.agents if env.team(b) == tm]
        rivals = [b for b in env.agents if env.team(b) == en]
        n_attackers = (len(mates) + 1) // 2
        index = int(a.split("_")[1])

        # 1. llevo la bandera rival: a casa
        if env.carrying(a):
            return self._step_towards(env, a, env.base[tm], mask)
        # 2. puedo quitar la bandera
        if mask[STRIP]:
            return STRIP
        # 3. un rival lleva mi bandera: el más cercano lo persigue
        carrier = env.holder[tm]
        responder = None
        if carrier is not None:
            free = [b for b in mates if not env.carrying(b)]
            responder = self._nearest(env, free, env.pos[carrier])
            if responder == a:
                return self._step_towards(env, a, env.pos[carrier], mask)
        # 4. mi bandera está en el suelo: el más cercano la devuelve
        if env.flag_status(tm) == 2:
            free = [b for b in mates if not env.carrying(b)]
            responder = self._nearest(env, free, env.flag[tm])
            if responder == a:
                return self._step_towards(env, a, env.flag[tm], mask)
        # 5. roles
        if index < n_attackers:
            if env.holder[en] is not None:  # un compañero ya lleva la bandera: escoltarlo a casa
                return self._step_towards(env, a, env.base[tm], mask)
            return self._step_towards(env, a, env.flag[en], mask)
        intruders = [b for b in rivals if env.in_half(tm, env.pos[b])]
        defenders = [b for b in mates[n_attackers:] if b != responder and not env.carrying(b)]
        if len(mates) >= 4 and carrier in intruders:
            intruders.remove(carrier)
        intruders.sort(key=lambda b: np.abs(env.pos[b] - env.base[tm]).sum())
        rank = defenders.index(a)
        if rank < len(intruders):
            target = intruders[rank]
            return self._step_towards(env, a, env.pos[target], mask)
        return self._step_towards(env, a, self._guard_post(env, tm, index - n_attackers), mask)

    @staticmethod
    def _guard_post(env, tm, index=0):
        """Priorizar el puesto clásico y repartir el resto por la mitad propia."""
        r, c = env.base[tm]
        direction = 1 if tm == "blue" else -1
        columns = sorted(range(env.size // 2), key=lambda d: abs(d - 2))
        rows = sorted(range(env.size), key=lambda y: (abs(y - r), -y))
        if env.n == 2 and env.size >= 6:
            # En 2v2, si las cinco celdas clásicas están ocupadas por muros,
            # el defensor vuelve a la base, como en la referencia original.
            columns, rows = [2], rows[:5]
        for depth in columns:
            for row in rows:
                cell = (row, c + direction * depth)
                if env.walls[cell] or (row == r and depth == 0):
                    continue
                if index == 0:
                    return np.array(cell)
                index -= 1
        return env.base[tm]


assert N_ACTIONS == 7
