"""Almacenamiento de checkpoints y métricas por run.

runs/<run>/
  config.json            hiperparámetros del run
  metrics.csv            una fila por época (epoch, steps, winrate, ...)
  ckpt/epoch_000010.pt   {"epoch","steps","models":{nombre:state_dict},"optim":{...},"meta":{...}}
  ckpt/latest.pt         copia del último
  index.json             lista de checkpoints (para elegir instancias/oponentes del pool)
"""
from __future__ import annotations

import csv
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@contextmanager
def _atomic_path(path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _write_json(path, data):
    with _atomic_path(path) as temp:
        temp.write_text(json.dumps(data, indent=2, default=str))


class RunStore:
    def __init__(self, run_name, root="runs"):
        self.dir = Path(root) / run_name
        self.ckpt_dir = self.dir / "ckpt"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.metrics_path = self.dir / "metrics.csv"
        self.config_path = self.dir / "config.json"

    def save_config(self, cfg: dict):
        _write_json(self.config_path, cfg)

    def save_metadata(self, metadata):
        _write_json(self.dir / "metadata.json", metadata)

    def message(self, message):
        print(message, flush=True)
        with (self.dir / "train.log").open("a") as log:
            print(message, file=log)

    def _fields(self, row):
        """Columnas fijadas por la primera fila (las claves nuevas se ignoran)."""
        if self.metrics_path.exists() and self.metrics_path.stat().st_size > 0:
            with open(self.metrics_path, newline="") as f:
                return next(csv.reader(f))
        return list(row)

    def log(self, **row):
        fields = self._fields(row)
        new = not self.metrics_path.exists() or self.metrics_path.stat().st_size == 0
        with open(self.metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def save(self, epoch, steps, models: dict, optim: dict | None = None, meta: dict | None = None,
             state: dict | None = None):
        """models/optim: {nombre: objeto con state_dict()}. Devuelve la ruta."""
        blob = {"epoch": epoch, "steps": steps, "meta": meta or {},
                "models": {k: m.state_dict() for k, m in models.items()},
                "optim": {k: o.state_dict() for k, o in (optim or {}).items()}}
        if state is not None:
            blob["state"] = state
        path = self.ckpt_dir / f"epoch_{epoch:06d}.pt"
        with _atomic_path(path) as temp:
            torch.save(blob, temp)
        self._publish_latest(path)
        self._commit_index(blob)
        return path

    def _publish_latest(self, path):
        with _atomic_path(self.ckpt_dir / "latest.pt") as temp:
            shutil.copyfile(path, temp)

    def _commit_index(self, blob):
        epoch = blob["epoch"]
        idx = [entry for entry in self.list() if entry["epoch"] < epoch]
        idx.append({"epoch": epoch, "steps": blob["steps"], "path": f"epoch_{epoch:06d}.pt",
                    "meta": blob["meta"]})
        _write_json(self.index_path, idx)

    def reconcile(self, blob, which="latest", fields=()):
        """Descarta filas posteriores al checkpoint y amplía encabezados antiguos."""
        if which != "latest":
            self._publish_latest(self.ckpt_dir / f"epoch_{int(which):06d}.pt")
        self._commit_index(blob)
        if not self.metrics_path.exists():
            return
        with self.metrics_path.open(newline="") as file:
            reader = csv.DictReader(file)
            columns = list(dict.fromkeys([*(reader.fieldnames or ()), *fields]))
            rows = {}
            for row in reader:
                epoch = row.get("epoch") or ""
                if epoch.isdecimal() and int(epoch) <= blob["epoch"] and None not in row and None not in row.values():
                    rows[int(epoch)] = row
        if columns:
            with _atomic_path(self.metrics_path) as temp, temp.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows[epoch] for epoch in sorted(rows))

    def list(self):
        return json.loads(self.index_path.read_text()) if self.index_path.exists() else []

    def load(self, which="latest", map_location="cpu"):
        """which: 'latest' o número de época."""
        name = "latest.pt" if which == "latest" else f"epoch_{int(which):06d}.pt"
        return torch.load(self.ckpt_dir / name, map_location=map_location, weights_only=True)

    def restore(self, models: dict, optim: dict | None = None, which="latest"):
        blob = self.load(which)
        self.restore_models(blob, models, optim)
        return blob["epoch"], blob["steps"]

    @staticmethod
    def restore_models(blob, models, optim):
        for k, m in models.items():
            m.load_state_dict(blob["models"][k])
        for k, o in (optim or {}).items():
            o.load_state_dict(blob["optim"][k])
