"""Pruebas cortas sin entrenamiento ni dependencia de los runs locales."""
import csv
import json
import sys
from pathlib import Path

import pytest
import torch

from ctf.env import CTFParallelEnv, TEAMS
from ctf.mappo.networks import Actor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate  # noqa: E402
import export_actors  # noqa: E402
from _load import make_policy  # noqa: E402


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate"])
    torch.set_num_threads(1)
    for alg in ("propio", "rllib"):
        run = f"{alg}_2v2_s0"
        folder = tmp_path / run
        (folder / "ckpt").mkdir(parents=True)
        cfg = dict(seed=0, opponent="selfplay", env=dict(size=10, n_per_team=2, view_radius=3))
        (folder / "config.json").write_text(json.dumps(cfg))
        models = {}
        for i, team in enumerate(TEAMS):
            actor = Actor(361, 7)
            with torch.no_grad():
                actor.net[-1].bias[i] = 20
            if alg == "rllib":
                state = {"actor." + k: v for k, v in actor.net.state_dict().items()}
                models[team + "_current"] = {**state, "critic.extra": torch.ones(1)}
            else:
                models["actor_" + team] = actor.state_dict()
        ckpt = folder / "ckpt/epoch_000600.pt"
        torch.save(dict(models=models, steps=1228800, epoch=600), ckpt)
        (folder / "ckpt/latest.pt").symlink_to(ckpt.name)
    return tmp_path


@pytest.mark.parametrize("spec", ["propio_2v2_s0:600", "rllib:rllib_2v2_s0:600"])
def test_export_and_zero_shot(runs, spec, monkeypatch):
    path = runs / "export.pt"
    monkeypatch.setattr(sys, "argv", ["export", spec, str(path), "--runs-root", str(runs)])
    export_actors.main()
    player, _, cfg = make_policy("actors:" + str(path))
    assert set(player.bundle) == {"config", "epoch", "steps", "algorithm", "run", "actors"}
    for actor in player.actors.values():
        assert not actor.training and all(not p.requires_grad for p in actor.parameters())
    before = {t: [p.detach().clone() for p in a.parameters()] for t, a in player.actors.items()}
    for size in [10, 12, 16, 18]:
        env = CTFParallelEnv(**evaluate.env_options((cfg, None), dict(size=size, max_steps=4)))
        obs, _ = env.reset(seed=1)
        masks = {a: torch.ones(7, dtype=torch.bool).numpy() for a in obs}
        acts = player.act(obs, masks=masks)
        assert acts["blue_0"] == 0 and acts["red_0"] == 1
        masks["red_0"][1] = False
        assert player.act(obs, masks=masks)["red_0"] != 1
        random = make_policy("random")[0]
        assert len(list(evaluate.paired_games(env, player, random, 90000000, 1, "test"))) == 2
        env.close()
    for team, actor in player.actors.items():
        assert all(torch.equal(x, y) for x, y in zip(before[team], actor.parameters(), strict=True))


@pytest.mark.parametrize("key,value", [("n_per_team", 3), ("view_radius", 4)])
def test_incompatible_env(key, value):
    base = {"env": {"n_per_team": 2, "view_radius": 3}}
    with pytest.raises(ValueError, match=key):
        evaluate.env_options((None, base), {key: value})


def test_suite_reproducible(runs, monkeypatch):
    monkeypatch.setitem(evaluate.MAPS, "M1", dict(evaluate.MAPS["M1"], max_steps=6))
    def run(output):
        monkeypatch.setattr(sys, "argv", ["evaluate", "--suite", "--teams", "2", "--seeds", "0",
                                         "--runs-root", str(runs), "--episodes", "2", "--stochastic",
                                         "--output", str(output)])
        evaluate.main()
        with output.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row.pop("seconds")
        return rows

    rows = run(runs / "first.csv")
    assert rows == run(runs / "second.csv")
    assert len(rows) == 14
    assert len({r["pair_id"] for r in rows}) == 7
    assert len({(r["scenario_seed"], r["map_hash"], r["spawns"]) for r in rows}) == 1
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair_id"] == b["pair_id"]
        assert (a["side_a"], b["side_a"]) == ("blue", "red")
        assert a["result"] == "draw" and float(a["return_a"]) == float(a["return_b"]) == 0
    jobs = list(evaluate.suite_matches([2], [0, 1, 2], ["M1"]))
    assert len(jobs) == 17
    assert len({(a, b) for _, _, a, b in jobs}) == 17


def test_experimental_blocks_resume_summaries_and_replay(runs, monkeypatch):
    import pandas as pd
    from PIL import Image
    import run_evaluation_experiments as runner
    from _evaluation_files import read_plan, blocks, read_block
    from replay_evaluation import replay

    root = runs / "tiny"
    monkeypatch.setattr(sys, "argv", ["run", "--output", str(root), "--runs-root", str(runs),
                                     "--teams", "2", "--seeds", "0", "--maps", "M1", "M8",
                                     "--episodes", "2", "--workers", "1", "--execute"])
    for name in ("M1", "M8"):
        monkeypatch.setitem(evaluate.MAPS, name, dict(evaluate.MAPS[name], max_steps=5))
    runner.main()
    plan = read_plan(root)
    first, second = list(blocks(root, plan))
    path, name, n = second
    before = read_block(path, plan, name, n)
    assert len(before) == 14
    original = first[0].read_bytes()
    part = path.rename(path.with_suffix(".partial"))
    part.write_bytes(b"".join(part.read_bytes().splitlines(keepends=True)[:6]) + b"incomplete")
    (root / "STOP").touch()
    with pytest.raises(SystemExit) as pause:
        runner.main()
    assert pause.value.code == 75
    (root / "STOP").unlink()
    runner.main()
    assert first[0].read_bytes() == original
    after = read_block(path, plan, name, n)
    for a, b in zip(before, after, strict=True):
        assert all(a[k] == b[k] for k in a if k != "seconds")
    dest = root / "consolidated"
    assert len(pd.read_csv(dest / "evaluation_all.csv")) == 28
    summary = pd.read_csv(dest / "summary_by_seed.csv")
    assert (summary.score == 0.5).all() and (summary.games == 2).all()
    assert len(summary) == 26
    cfg = dict(plan["maps"][name], n_per_team=n, shaping_scale=0.0)
    replay(after[1], cfg, root / "test.gif")
    with Image.open(root / "test.gif") as image:
        assert image.n_frames == 6
    with pytest.raises(ValueError, match="map_hash"):
        replay(dict(after[1], map_hash="incorrecto"), cfg, root / "invalid.gif")
    assert not (root / "invalid.gif").exists()


def test_final_experiment_matrix():
    from _evaluation_files import schedule
    assert len(evaluate.MAPS) == 13
    plan = dict(experiment="test", seeds=[0, 1, 2], seed=51000000,
                episodes={name: 200 if name == "M1" else 100 for name in evaluate.MAPS})
    total = 0
    for name, cfg in evaluate.MAPS.items():
        assert cfg["max_steps"] == (200 if cfg["size"] >= 16 else 150)
        for n in (2, 3, 4):
            total += 2 * len(list(schedule(plan, name, n)))
    assert total == 71400
