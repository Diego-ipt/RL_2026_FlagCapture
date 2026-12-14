import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from ctf.env import PASS, STAY, STRIP, TEAMS, CTFParallelEnv
from ctf.maps import generate_map, protected_cells
from ctf.paths import bfs_dist, bfs_path, connected

N, S, E, W = 1, 2, 3, 4  # mover (en la vista del azul)
RED_W = 3   # el rojo ve el mapa espejado: su "este" es el oeste del mundo
TEAM_SIZES = (2, 3, 4)
BOARD_SIZES = (10, 12, 16)
M1 = dict(size=10, n_boxes=2, n_walls=2, max_steps=150)


def test_api():
    parallel_api_test(CTFParallelEnv(), num_cycles=300)


@pytest.mark.parametrize("n", TEAM_SIZES)
@pytest.mark.parametrize("size", BOARD_SIZES)
def test_api_walls_episode_decay(n, size):
    env = CTFParallelEnv(**{**M1, "size": size}, n_per_team=n, shaping_decay="episode")
    parallel_api_test(env, num_cycles=300)


@pytest.mark.parametrize(
    ("size", "n", "invalid_parameter"),
    [(0, 1, "size"), (1, 1, "size"), (10.0, 2, "size"), (True, 1, "size"),
     (10, 0, "n_per_team"), (10, -1, "n_per_team"), (10, 11, "n_per_team"),
     (10, 2.5, "n_per_team"), (10, True, "n_per_team")],
)
def test_invalid_board_or_team_size(size, n, invalid_parameter):
    with pytest.raises(ValueError, match=invalid_parameter):
        CTFParallelEnv(size=size, n_per_team=n)


def test_team_can_fill_spawn_column():
    env = CTFParallelEnv(size=2, n_per_team=2)
    env.reset(seed=0)
    for team in TEAMS:
        assert len({tuple(env.pos[a]) for a in env.agents if env.team(a) == team}) == env.size


@pytest.mark.parametrize("n", TEAM_SIZES)
@pytest.mark.parametrize("size", BOARD_SIZES)
def test_map_spawns_observations_and_action_masks(n, size):
    env = CTFParallelEnv(**{**M1, "size": size}, n_per_team=n)
    agents = [f"{team}_{i}" for team in TEAMS for i in range(n)]
    assert env.possible_agents == agents
    empty_maps = 0
    for seed in range(100):
        obs, infos = env.reset(seed=seed)
        assert env.agents == agents
        assert env.walls.shape == (size, size)
        assert connected(env.walls)
        assert np.array_equal(env.walls, env.walls[:, ::-1])
        assert not any(env.walls[p] for p in protected_cells(size, env.base.values()))
        empty_maps += not env.walls.any()
        assert len({tuple(env.pos[a]) for a in agents}) == 2 * n
        for a in agents:
            row, col = env.pos[a]
            assert 0 <= row < size
            assert col == (0 if env.team(a) == "blue" else size - 1)
            assert not env.walls[row, col]
        assert_paths_open_or_being_cleared(env, seed)

        for step in range(2):
            assert set(obs) == set(infos) == set(agents)
            actions = {}
            for a in agents:
                assert obs[a].shape == (359 + n,)
                assert obs[a].dtype == np.float32
                assert env.observation_space(a).contains(obs[a])
                assert env.action_space(a).n == 7
                mask = infos[a]["action_mask"]
                assert mask.shape == (7,) and mask.dtype == np.bool_ and mask.any()
                np.testing.assert_array_equal(mask, env.action_mask(a))
                actions[a] = int(np.flatnonzero(mask)[-1])
                assert env.action_space(a).contains(actions[a])
            if step == 0:
                obs, _, _, _, infos = env.step(actions)
    print(f"{n}v{n}, {size}×{size}: {empty_maps}/100 mapas abiertos por fallback")
    assert empty_maps == 0


def make(n=1, size=8, **kw):
    env = CTFParallelEnv(size=size, n_per_team=n, **kw)
    env.reset(seed=0)
    return env


def place(env, walls=None, **pos):
    """Coloca agentes a mano y recalcula caminos/obligaciones."""
    if walls is not None:
        env.walls = walls
        env._walls_pad = np.pad(walls.astype(np.float32), env.r, constant_values=1.0)
        env.dist = {tm: bfs_dist(env.walls, tuple(env.base[tm])) for tm in TEAMS}
    for a, p in pos.items():
        env.pos[a] = np.array(p)
    for tm in TEAMS:
        if env.holder[tm] is not None:
            env.flag[tm] = env.pos[env.holder[tm]].copy()
    env.path = {tm: None for tm in TEAMS}
    env.forced, env.virtual = set(), {}
    env._refresh_paths()


def give(env, carrier, flag_team):
    env.holder[flag_team] = carrier
    env.flag[flag_team] = env.pos[carrier].copy()
    place(env)


def stay(env, **acts):
    return {a: acts.get(a, STAY) for a in env.agents}


def path_exists(env, e):
    start, goal = env._endpoints(e)
    return bfs_path(env.walls, start, goal, env._blocking()) is not None


def assert_paths_open_or_being_cleared(env, seed):
    for team in TEAMS:
        virtual_path = env.virtual.get(team, ())
        assert path_exists(env, team) or any(
            tuple(env.pos[a]) in virtual_path for a in env.forced
        ), (seed, env.t, team)


# ---------- reglas básicas ----------
def test_pickup_at_enemy_base_and_score_without_own_flag_home():
    env = make()
    place(env, walls=np.zeros((8, 8), bool), blue_0=(4, 6), red_0=(0, 2))
    give(env, "red_0", "blue")
    env.step(stay(env, blue_0=E))  # pisa la base roja (4,7) -> recoge
    assert env.holder["red"] == "blue_0"
    place(env, blue_0=(4, 1))
    _, r, term, _, info = env.step(stay(env, blue_0=W))  # llega a su base (4,0)
    assert info["blue_0"]["winner"] == "blue" and term["blue_0"]
    assert r["blue_0"] > 0 and abs(r["blue_0"] + r["red_0"]) < 1e-9


def test_score_resolves_before_strip():
    env = make()
    # el rojo espera junto a la base azul; el azul llega con la bandera
    place(env, walls=np.zeros((8, 8), bool), blue_0=(4, 1), red_0=(3, 0))
    give(env, "blue_0", "red")
    _, _, term, _, info = env.step(stay(env, blue_0=W, red_0=STRIP))
    assert info["blue_0"]["winner"] == "blue" and term["blue_0"]


def test_strip_only_in_own_half():
    env = make()
    # portador azul en la mitad AZUL (col 2): el rojo no puede quitarle la bandera
    place(env, walls=np.zeros((8, 8), bool), blue_0=(2, 2), red_0=(2, 3))
    give(env, "blue_0", "red")
    assert not env.action_mask("red_0")[STRIP]
    env.step(stay(env, red_0=STRIP))
    assert env.holder["red"] == "blue_0"
    # portador azul en la mitad ROJA (col 5): sí se puede
    place(env, blue_0=(2, 5), red_0=(2, 6))
    assert env.action_mask("red_0")[STRIP]
    env.step(stay(env, red_0=STRIP))
    assert env.holder["red"] is None and env.flag_status("red") == 2
    assert env.cooldown["blue_0"] == 2


def test_strip_needs_adjacency():
    env = make()
    place(env, walls=np.zeros((8, 8), bool), blue_0=(2, 4), red_0=(2, 7))
    give(env, "blue_0", "red")
    env.step(stay(env, red_0=STRIP))
    assert env.holder["red"] == "blue_0"


@pytest.mark.parametrize("n", TEAM_SIZES)
def test_drop_cooldown_expires(n):
    env = make(n=n, size=M1["size"])
    place(env, blue_0=(2, 6), red_0=(2, 7))
    give(env, "blue_0", "red")
    assert env.action_mask("red_0")[STRIP]
    env.step(stay(env, red_0=STRIP))
    assert env.holder["red"] is None and env.cooldown["blue_0"] == 2
    env.step(stay(env))
    assert env.holder["red"] is None and env.cooldown["blue_0"] == 1
    env.step(stay(env))
    assert env.holder["red"] == "blue_0" and env.cooldown["blue_0"] == 0


def test_owner_returns_dropped_flag_sharing_the_cell():
    env = make()
    # la bandera roja cae donde está el portador azul (en cooldown); el rojo la pisa
    place(env, walls=np.zeros((8, 8), bool), blue_0=(2, 5), red_0=(2, 6))
    give(env, "blue_0", "red")
    env.step(stay(env, red_0=STRIP))
    env.step(stay(env, red_0=RED_W))  # entra a la celda compartida con la bandera en el suelo
    assert (env.flag["red"] == env.base["red"]).all() and env.holder["red"] is None
    assert env.stats["returns_red"] == 1


def test_rival_touching_ground_flag_picks_it_up():
    env = make()
    env.flag["red"] = np.array([2, 3])
    place(env, walls=np.zeros((8, 8), bool), blue_0=(2, 2), red_0=(6, 6))
    env.step(stay(env, blue_0=E))
    assert env.holder["red"] == "blue_0"


@pytest.mark.parametrize("n", TEAM_SIZES)
@pytest.mark.parametrize("team", TEAMS)
def test_pass_to_adjacent_ally(n, team):
    env = make(n=n, size=M1["size"])
    enemy = env.enemy(team)
    positions = [(2, 4), (2, 3), (1, 4), (3, 4)]
    if team == "red":
        positions = [(row, env.size - 1 - col) for row, col in positions]
    place(env, **{f"{team}_{i}": pos for i, pos in enumerate(positions[:n])})
    carrier, receiver = f"{team}_0", f"{team}_1"
    give(env, carrier, enemy)
    assert env.action_mask(carrier)[PASS]
    assert not env.action_mask(receiver)[PASS]
    # Una orden de pase precargada no habilita un segundo pase en el mismo paso.
    env.step(stay(env, **{carrier: PASS, receiver: PASS}))
    assert env.holder[enemy] == receiver
    assert tuple(env.flag[enemy]) == positions[1]
    assert [a for a in env.agents if env.carrying(a)] == [receiver]
    assert env.stats[f"passes_{team}"] == 1


def test_pass_without_ally_is_masked_and_noop():
    env = make(n=2)
    place(env, walls=np.zeros((8, 8), bool), blue_0=(2, 4), blue_1=(6, 1), red_0=(7, 7), red_1=(0, 7))
    give(env, "blue_0", "red")
    assert not env.action_mask("blue_0")[PASS]
    env.step(stay(env, blue_0=PASS))
    assert env.holder["red"] == "blue_0"


# ---------- ocupación y camino garantizado ----------
@pytest.mark.parametrize("n", TEAM_SIZES)
def test_agents_block_but_bases_are_shared(n):
    env = make(n=n, size=M1["size"])
    place(env, blue_0=(2, 2), blue_1=(2, 3))
    assert not env.action_mask("blue_0")[E]
    env.step(stay(env, blue_0=E))  # celda ocupada por un aliado
    assert (env.pos["blue_0"] == (2, 2)).all()
    row, col = env.base["red"]
    place(env, blue_0=(row, col - 1), red_0=(row, col))
    assert env.action_mask("blue_0")[E]
    env.step(stay(env, blue_0=E))  # el azul igual entra a la base roja (compartida)
    np.testing.assert_array_equal(env.pos["blue_0"], env.pos["red_0"])


def corridor_walls(size=8):
    """Muralla vertical en la columna 3 con un único hueco en la fila 2."""
    w = np.zeros((size, size), bool)
    w[:, 3] = True
    w[2, 3] = False
    return w


def test_cannot_close_last_corridor():
    env = make(n=2)
    place(env, walls=corridor_walls(), blue_0=(6, 1), blue_1=(7, 1), red_0=(1, 4), red_1=(0, 7))
    assert not env.forced
    # (2,4) es el único acceso al hueco desde el este: pararse ahí cerraría el camino
    assert not env.action_mask("red_0")[S]
    env.step(stay(env, red_0=S))
    assert (env.pos["red_0"] == (1, 4)).all() and env.stats["rejected_moves"] >= 1
    assert path_exists(env, "blue") and path_exists(env, "red")


def test_stepping_on_path_with_alternative_is_valid():
    env = make()
    place(env, walls=np.zeros((8, 8), bool), blue_0=(7, 1), red_0=(0, 7))
    path = env.path["blue"]
    cell = path[len(path) // 2]
    nb = (cell[0] - 1, cell[1]) if cell[0] > 0 else (cell[0] + 1, cell[1])
    env.pos["red_0"] = np.array(nb)
    calls = env.stats["bfs_calls"]
    env.step(stay(env, red_0=S if cell[0] > nb[0] else N))
    assert tuple(env.pos["red_0"]) == cell  # hay alternativa en mapa abierto: válido
    assert env.stats["bfs_calls"] > calls  # se recalculó solo porque pisó el camino
    assert cell not in env.path["blue"][1:-1] and path_exists(env, "blue")


def test_cannot_surround_base():
    env = make(n=3, size=8)
    # base azul (4,0): vecinos (3,0) (5,0) (4,1). Dos rojos ya ocupan dos de ellos.
    place(env, walls=np.zeros((8, 8), bool), blue_0=(0, 4), blue_1=(1, 4), blue_2=(7, 4),
          red_0=(3, 0), red_1=(5, 0), red_2=(4, 2))
    give(env, "blue_0", "red")
    assert not env.action_mask("red_2")[RED_W]  # cerrar el cerco está prohibido
    env.step(stay(env, red_2=RED_W))
    assert (env.pos["red_2"] == (4, 2)).all()
    assert path_exists(env, "blue")


def test_forced_blocker_must_move_after_event():
    env = make(n=2)
    place(env, walls=corridor_walls(), blue_0=(2, 5), blue_1=(7, 6), red_0=(0, 7), red_1=(6, 6))
    give(env, "blue_0", "red")  # el azul lleva la bandera roja en territorio rojo
    # un aliado azul aparece en el único hueco (2,3): tapa el camino del portador
    env.pos["blue_1"] = np.array([2, 3])
    env.path = {tm: None for tm in TEAMS}
    env._refresh_paths()
    assert "blue_1" in env.forced
    m = env.action_mask("blue_1")
    assert not m[STAY] and not m[STRIP] and not m[PASS] and m[1:5].any()
    env.step(stay(env))  # aunque pida quedarse, se mueve a una celda válida
    assert tuple(env.pos["blue_1"]) != (2, 3)
    for _ in range(20):  # sigue obligado hasta salir del camino tapado
        if not env.forced:
            break
        env.step(stay(env))
    assert path_exists(env, "blue") and not env.forced


@pytest.mark.parametrize("n", TEAM_SIZES)
def test_path_invariant_fuzz(n):
    """En partidas aleatorias, cada camino está libre o tiene un bloqueador obligado."""
    env = CTFParallelEnv(**M1, n_per_team=n)
    for seed in range(100):
        rng = np.random.default_rng(seed)
        _, infos = env.reset(seed=seed)
        while env.agents:
            acts = {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in env.agents}
            before = {a: tuple(p) for a, p in env.pos.items()}
            shareable = {tuple(p) for p in [*env.base.values(), *env.flag.values()] if env._shareable(p)}
            _, rewards, _, _, infos = env.step(acts)
            if env.agents:
                assert_paths_open_or_being_cleared(env, seed)
            after = [tuple(p) for p in env.pos.values()]
            for a, p in env.pos.items():
                q = tuple(p)
                # Un agente puede ocupar una celda que otro desocupó antes en el mismo paso.
                if q != before[a] and q not in shareable:
                    assert after.count(q) == 1, (seed, env.t, a, q)
                assert not env.walls[q], (seed, env.t, a, q)
                assert rewards[a] == rewards[f"{env.team(a)}_0"]
            assert rewards["blue_0"] == -rewards["red_0"]
    print(f"{n}v{n}: 100 partidas Random vs Random")


# ---------- mapas ----------
def test_maps_connected_symmetric_and_protected():
    rng = np.random.default_rng(1)
    size = 10
    bases = [np.array([5, 0]), np.array([5, 9])]
    prot = protected_cells(size, bases)
    n_walled = 0
    for _ in range(200):
        w = generate_map(size, rng, 3, 3, bases)
        n_walled += w.any()
        assert connected(w)
        assert (w == w[:, ::-1]).all()  # espejo horizontal
        assert not any(w[p] for p in prot)
    assert n_walled > 150  # casi siempre se genera un mapa con obstáculos


def test_bfs_distance_respects_walls():
    d = bfs_dist(corridor_walls(), (7, 2))
    assert d[7, 4] == 2 * 5 + 2  # debe subir hasta el hueco de la fila 2 y bajar


# ---------- recompensa ----------
@pytest.mark.parametrize("n", TEAM_SIZES)
def test_zero_sum_and_marker_cancels_at_end(n):
    for seed in range(5):
        env = CTFParallelEnv(**M1, n_per_team=n, shaping_scale=0.5)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        total = 0.0
        while env.agents:
            _, r, _, _, info = env.step({a: int(rng.integers(7)) for a in env.agents})
            assert abs(r["blue_0"] + r["red_0"]) < 1e-9
            total += r["blue_0"]
        expected = {"blue": 1.0, "red": -1.0, None: 0.0}[info["blue_0"]["winner"]]
        assert abs(total - expected) < 1e-9, (seed, total)


@pytest.mark.parametrize("n", TEAM_SIZES)
@pytest.mark.parametrize("ending", ("victory", "draw", "timeout"))
def test_episode_endings(n, ending):
    env = make(n=n, size=M1["size"], max_steps=1)
    row, red_col = env.base["red"]
    place(env, blue_0=(row, 1), red_0=(row, red_col - 1))
    if ending != "timeout":
        give(env, "blue_0", "red")
    if ending == "draw":
        give(env, "red_0", "blue")
    acts = stay(env, blue_0=STAY if ending == "timeout" else W, red_0=W if ending == "draw" else STAY)
    _, rewards, term, trunc, infos = env.step(acts)
    assert not env.agents
    for a in env.possible_agents:
        assert term[a] == (ending != "timeout")
        assert trunc[a] == (ending == "timeout")
        assert infos[a]["winner"] == ("blue" if ending == "victory" else None)
        expected = env.r_win if env.team(a) == "blue" else -env.r_win
        assert rewards[a] == (expected if ending == "victory" else 0.0)
    assert env.marker() == 0.0


def test_marker_moves_with_flags():
    env = make(shaping_scale=1.0)
    place(env, walls=np.zeros((8, 8), bool), blue_0=(4, 3), red_0=(0, 7))
    give(env, "blue_0", "red")
    env._M = env._marker()
    _, r, *_ = env.step(stay(env, blue_0=W))  # la bandera roja se acerca a la base azul
    assert r["blue_0"] > 0


# ---------- vista egocéntrica ----------
@pytest.mark.parametrize("n", TEAM_SIZES)
@pytest.mark.parametrize("size", BOARD_SIZES)
def test_red_view_mirrors_blue_view(n, size):
    env = make(n=n, size=size)
    place(env, **{f"{team}_{i}": (i + 1, 1 if team == "blue" else size - 2)
                  for team in TEAMS for i in range(n)})
    for i in range(n):
        blue, red = f"blue_{i}", f"red_{i}"
        np.testing.assert_array_equal(env._obs(blue), env._obs(red))
        np.testing.assert_array_equal(env.action_mask(blue), env.action_mask(red))
    assert np.allclose(env.state("blue"), env.state("red"))


def test_red_actions_are_mirrored():
    env = make()
    place(env, walls=np.zeros((8, 8), bool), blue_0=(0, 0), red_0=(5, 5))
    env.step(stay(env, red_0=E))  # "este" del rojo = oeste del mundo
    assert (env.pos["red_0"] == (5, 4)).all()
