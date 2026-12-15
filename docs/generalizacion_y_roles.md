# Experimento: generalización a otros mapas y análisis de roles

## Resumen

- **Pregunta 1: ¿qué pasa si cambia el mapa?** Los modelos 2v2 entrenados en 10×10 se probaron, sin reentrenar, en 6 mapas que nunca vieron.
  - **Generalizan, pero rinden peor en mapas más grandes o con más obstáculos.**
  - Contra Random no pierden en ningún mapa.
  - Contra el bot heurístico pasan de ganar el 55% al 31%.
- **Pregunta 2: ¿aparecen roles (atacante / defensor)?**
  - **No.** En MAPPO, los dos agentes de cada equipo hacen lo mismo: atacan, defienden y anotan por igual.
  - El bot heurístico sí muestra roles claros y sirve como control de que la medición funciona.

## Qué se hizo

| Archivo | Qué hace |
|---|---|
| `scripts/generalize.py` | Evalúa modelos en varios mapas contra Random y el heurístico. Guarda tabla y gráfico en `runs/generalize/` |
| `scripts/roles.py` | Mide por agente: tiempo en su mitad, recogidas, quitas y anotaciones. Dibuja mapas de calor de posiciones en `runs/roles/` |
| `scripts/_match.py` | Funciones compartidas para jugar partidas y cambiar el mapa |
| `src/ctf/maps.py`, `src/ctf/env.py` | Mapas asimétricos con `symmetry=False` (implementación del entorno, rama de Antonia) |
| `tests/test_maps_asym.py` | Verifica que los mapas asimétricos siempre tengan camino y no tapen las bases |

Los modelos evaluados son los 3 de la configuración corregida (`sp2_fix_s0/s1/s2`, ver `docs/experimento_semillas.md`). Se jugaron 100 partidas por mapa y rival, la mitad con cada color, en modo greedy.

## 1. Generalización a otros mapas

![Victorias por mapa](img/generalizacion.png)

Victorias de MAPPO (promedio ± desviación estándar de 3 semillas):

| Mapa | vs Random | Empates vs Random | vs Heurístico |
|---|---|---|---|
| 8×8 | 96% ± 3 | 4% | 63% ± 6 |
| **10×10 (entrenamiento)** | **93% ± 3** | **7%** | **55% ± 8** |
| 10×10 + obstáculos | 68% ± 4 | 32% | 45% ± 2 |
| 10×10 asimétrico | 70% ± 4 | 30% | 38% ± 5 |
| 14×14 | 78% ± 6 | 22% | 38% ± 4 |
| 14×14 asimétrico | 87% ± 7 | 13% | 43% ± 12 |
| 18×18 | 69% ± 11 | 31% | 31% ± 4 |

Los mapas asimétricos de esta tabla se generaron con la primera versión del generador (obstáculos sin reflejar). En el código final se usa la implementación de `maps.py` con `symmetry=False`, así que los números pueden variar un poco si se repite.

En los mapas grandes, `max_steps` se escala con el tamaño (15 pasos por celda de lado) y los obstáculos con el área. En los mapas asimétricos, cada mapa se juega dos veces, una con cada color.

**Conclusiones:**
1. **El modelo sí generaliza.** No pierde nunca contra Random, y en un mapa más chico (8×8) rinde incluso mejor que en el de entrenamiento.
2. **Al crecer el mapa o los obstáculos, suben los empates.** Contra Random las derrotas siguen en 0%: lo que pasa es que no alcanza a encontrar el camino a tiempo. La duración media de las partidas pasa de 36 pasos (10×10) a 126 (18×18).
3. **Contra el heurístico, la ventaja se pierde en mapas grandes.** El heurístico ve el mapa completo y calcula el camino más corto (BFS). MAPPO solo ve una ventana de 7×7 alrededor de cada agente, y esa diferencia pesa más cuanto más grande es el mapa.
4. **Los mapas asimétricos cuestan parecido a agregar obstáculos.** El 14×14 asimétrico salió mejor que el simétrico, pero con mucha variación entre semillas, así que la diferencia no es concluyente.

## 2. Roles

Se jugaron 200 partidas en el mapa de entrenamiento (10×10). En los mapas de calor, la base propia de cada equipo siempre está a la izquierda (el rojo se refleja).

**MAPPO (`sp2_fix_s0`, azul vs rojo):**

![Roles MAPPO](img/roles_mappo.png)

**Bot heurístico (control con roles fijos):**

![Roles heurístico](img/roles_heuristico.png)

| | % tiempo en mitad propia | Recoge bandera | Quita | Anota |
|---|---|---|---|---|
| MAPPO agente 0 | 51–57% | 116–138 | 36–47 | 47–50 |
| MAPPO agente 1 | 58–59% | 123–126 | 29–44 | 33–49 |
| Heurístico atacante (ID 0) | 38–51% | 95–99 | 1 | 36–51 |
| Heurístico defensor (ID 1) | **97%** | **0** | 9–24 | **0** |

Los rangos van del equipo azul al rojo.

**Conclusiones:**
1. **La medición funciona.** En el heurístico se ve claramente al defensor: pasa el 97% del tiempo en su mitad y nunca recoge la bandera.
2. **MAPPO no desarrolló roles en 2v2.** Los dos agentes tienen números parecidos y mapas de calor similares. Son **generalistas**: cada uno ataca o defiende según dónde esté.
3. El ID one-hot permitía que surgieran roles, pero en 2v2, en un mapa de 10×10, no fue necesario. Con más agentes por equipo (3v3, 4v4) podría aparecer especialización.

## Cómo reproducir

```bash
python scripts/generalize.py --runs sp2_fix_s0 sp2_fix_s1 sp2_fix_s2 --episodes 100
python scripts/roles.py --run sp2_fix_s0
python scripts/roles.py --run heuristic --b heuristic
```
