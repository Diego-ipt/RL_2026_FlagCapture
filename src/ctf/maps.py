"""Mapas abiertos, manuales y procedurales con cajas y murallas.

Garantías (validadas, si no se reintenta):
- todas las celdas libres forman una sola componente conexa (siempre hay camino
  entre cualquier par de celdas libres, en particular bandera -> base);
- las bases y sus 4 vecinos están libres;
- las columnas de spawn (0 y size-1) están libres.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ctf.paths import connected


def protected_cells(size, bases):
    cells = set()
    for b in bases:
        r, c = int(b[0]), int(b[1])
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)):
            if 0 <= r + dr < size and 0 <= c + dc < size:
                cells.add((r + dr, c + dc))
    for r in range(size):
        cells.add((r, 0))
        cells.add((r, size - 1))
    return cells


def _shapes(rng, n_boxes, n_walls):
    """Obstáculos como listas de offsets (fila, col)."""
    out = []
    for _ in range(n_boxes):
        k = int(rng.integers(1, 3))  # caja 1x1 o 2x2
        out.append([(i, j) for i in range(k) for j in range(k)])
    for _ in range(n_walls):
        L = int(rng.integers(2, 5))  # muralla de largo 2-4
        out.append([(i, 0) for i in range(L)] if rng.random() < 0.5 else [(0, j) for j in range(L)])
    return out


def _manual(data, size, protected):
    if isinstance(data, str):
        rows = [line.strip() for line in data.strip().splitlines()]
        if any(set(line) - set(".#01") for line in rows):
            raise ValueError("El mapa ASCII solo admite . # 0 1")
        data = [[ch in "#1" for ch in line] for line in rows]
    walls = np.asarray(data)
    if walls.shape != (size, size) or not np.isin(walls, [0, 1]).all():
        raise ValueError(f"Se requiere una matriz binaria de {size}×{size}")
    walls = walls.astype(bool)
    if any(walls[cell] for cell in protected):
        raise ValueError("El mapa ocupa una base, vecino protegido o spawn")
    if not connected(walls):
        raise ValueError("El mapa manual no es conexo")
    return walls


def _place(walls, rng, protected, symmetric, boxes, barriers, target):
    """Sin objetivo de densidad, mantener el orden de sorteos del generador original."""
    size = len(walls)
    half = size // 2
    for side in range(1 if symmetric else 2):
        shapes = _shapes(rng, boxes, barriers)
        if target is not None:
            rng.shuffle(shapes)
            limit = target if symmetric or side else (target + 1) // 2
            if walls.sum() >= limit:
                continue
        for shape in shapes:
            r0 = int(rng.integers(0, size))
            c0 = int(rng.integers(1, max(2, half)))
            for dr, dc in shape:
                r, c = r0 + dr, c0 + dc
                if not (0 <= r < size and 1 <= c < half):
                    continue
                mc = size - 1 - c
                if side:
                    c, mc = mc, c
                if (r, c) in protected or (symmetric and (r, mc) in protected):
                    continue
                walls[r, c] = True
                if symmetric:
                    walls[r, mc] = True
                if target is not None and walls.sum() >= limit:
                    break
            if target is not None and walls.sum() >= limit:
                break


def generate_map(size, rng, n_boxes=2, n_walls=2, bases=None, max_tries=50, *,
                 map_type="procedural", symmetry=None, obstacle_density=None,
                 map_file=None, map_data=None, return_info=False):
    """Por defecto devuelve solo paredes. Con return_info devuelve (paredes, metadatos).

    La densidad se mide sobre el área total. Si se especifica, sustituye los
    conteos por un presupuesto de celdas, redondeado a pares en modo simétrico.
    """
    if bases is None:
        bases = [(size // 2, 0), (size // 2, size - 1)]
    protected = protected_cells(size, bases)
    if symmetry not in (None, True, False, "symmetric", "asymmetric"):
        raise ValueError("symmetry debe indicar simetría o asimetría")
    symmetric = symmetry in (None, True, "symmetric")
    if map_type not in ("procedural", "open", "manual"):
        raise ValueError("map_type debe ser procedural, open o manual")
    if obstacle_density is not None and not 0 <= obstacle_density < 1:
        raise ValueError("obstacle_density fuera del intervalo [0, 1)")
    if map_type != "manual" and (map_data is not None or map_file is not None):
        raise ValueError("map_data y map_file requieren map_type='manual'")

    def result(walls, attempts):
        if not return_info:
            return walls
        return walls, dict(map_type=map_type, symmetry=bool(np.array_equal(walls, walls[:, ::-1])),
                           obstacle_density=float(walls.mean()), map_attempts=attempts,
                           map_fallback=False)

    if map_type == "manual":
        if (map_file is None) == (map_data is None) or obstacle_density is not None:
            raise ValueError("Indica únicamente map_data o map_file para el mapa manual")
        if map_file is not None:
            map_data = Path(map_file).read_text(encoding="utf-8")
        walls = _manual(map_data, size, protected)
        if symmetry is not None and np.array_equal(walls, walls[:, ::-1]) != symmetric:
            raise ValueError("La simetría del mapa manual no coincide con la solicitada")
        return result(walls, 0)

    walls = np.zeros((size, size), bool)
    if map_type == "open":
        if obstacle_density:
            raise ValueError("Un mapa abierto requiere densidad cero")
        return result(walls, 0)
    if n_boxes < 0 or n_walls < 0:
        raise ValueError("Los conteos de obstáculos deben ser no negativos")
    target = None
    if obstacle_density is not None:
        unit = 2 if symmetric else 1
        target = unit * round(obstacle_density * size**2 / unit)
        if obstacle_density and (not target or target > size**2 - len(protected)):
            raise ValueError("Densidad incompatible con el tamaño y las zonas protegidas")
        # Preparar suficientes figuras para compensar solapes y recortes.
        n_boxes = n_walls = target
    if not n_boxes and not n_walls:
        return result(walls, 0)
    for attempt in range(1, max_tries + 1):
        walls.fill(False)
        _place(walls, rng, protected, symmetric, n_boxes, n_walls, target)
        if target is not None and walls.sum() != target:
            continue
        if not symmetric and np.array_equal(walls, walls[:, ::-1]):
            continue
        if walls.any() and connected(walls):
            return result(walls, attempt)
    raise ValueError(f"No se obtuvo un mapa conexo con obstáculos en {max_tries} intentos")
