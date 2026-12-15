# RL_2026_FlagCapture

Capture the Flag multiagente en grilla 2D (PettingZoo Parallel API) para entrenar equipos con aprendizaje por refuerzo (MAPPO).

## Reglas del juego

- Dos equipos (azul a la izquierda, rojo a la derecha), cada uno con base y bandera.
- **Mapa:** cajas y murallas simétricas (espejo), nuevo en cada ronda. Siempre conexo y con las bases despejadas.
- **Ocupación:** nadie entra a una celda ocupada por otro agente, salvo las bases y las celdas con una bandera en el suelo.
- **Camino garantizado:** para cada equipo siempre existe un camino de movimientos válidos desde la bandera rival hasta su base.
  - El camino se guarda en caché. Solo se recalcula con BFS cuando un agente lo pisa: el movimiento es válido si queda otro camino, y si no se rechaza.
  - No se puede tapar un pasillo único ni rodear una base.
  - Si tras un evento de bandera no hay camino, quien lo tapa queda obligado a moverse. Elige a dónde, pero solo entre movimientos válidos.
- **Acciones:** 0 quieto, 1–4 mover (N/S/E/O), 5 **quitar**, 6 **pasar**.
- **Recoger:** pisar la bandera rival (en su base o en el suelo) la recoge, en cualquier momento.
- **Anotar:** llevar la bandera rival a tu base gana la ronda. No hace falta que tu bandera esté en casa. **Anotar se resuelve antes que quitar.**
- **Quitar:** solo a un portador rival adyacente que esté **en tu mitad**. La bandera cae al suelo y el portador no puede recoger durante 2 pasos.
- **Bandera en el suelo:** si la toca un agente de su equipo, vuelve a su base (niega el avance). Si la toca un rival, la recoge. Si la tocan ambos a la vez, vuelve.
- **Pasar:** el portador entrega la bandera a un aliado adyacente.
- La ronda termina al anotar o al cumplirse `max_steps`.
- Cada paso se resuelve en este orden: mover → anotar → quitar → pasar → contactos con banderas.
- **Máscara de acciones:** `infos[a]["action_mask"]` marca qué acciones son válidas.

## Recompensa

El equipo azul recibe en cada paso:

```
S_e(s) = w_def·(1 − d(bandera_e, base_e)/D) + w_atk·(1 − d(bandera_rival, base_e)/D)
M(s)   = β·(S_azul(s) − S_rojo(s))         marcador de posición de banderas
M(s_final) = 0                              al terminar la ronda el marcador no cuenta

r_azul(t) = M(s_{t+1}) − M(s_t) + R_term    R_term = +r_win si anota azul, −r_win si anota rojo
r_rojo(t) = −r_azul(t)                      suma cero exacta
```

- d es la distancia de camino real (BFS respetando paredes), normalizada por la máxima del mapa.
- El marcador sube cuando tu bandera está cerca de tu base y cuando la bandera enemiga se acerca a tu base. Se paga solo su **cambio**, no se acumula por paso.
- Como el marcador vuelve a 0 al final, el retorno de una ronda es exactamente **±r_win o 0**. Retener la bandera no da puntos.
- **β pierde importancia con el entrenamiento:** `β = beta0·(1 − epoch/anneal_epochs)` hasta 0. Opción: `decay: episode` lo baja dentro de cada ronda.

## Agente (MAPPO, CTDE)

- **Actor** compartido por todo el equipo (parameter sharing), MLP 128-128.
  - Entrada, observación local:
    - ventana (2r+1)² con 7 canales: paredes, aliados, rivales, bandera propia, bandera rival, aliado portador y rival portador;
    - ID one-hot del agente (permite roles distintos);
    - si porta, tiempo, posición propia, cooldown y si está obligado a moverse;
    - estado (base/llevada/suelo) y posición de ambas banderas.
  - Salida: 7 acciones; las inválidas se enmascaran (logit −∞).
- **Crítico centralizado:** recibe el estado global (`env.state()`) + el ID del agente y estima V. Solo se usa durante el entrenamiento.
- **Entrenamiento:**
  - GAE (λ=0.95);
  - PPO con clip 0.2 y value clipping;
  - normalización de valores y entropía 0.01;
  - checkpoints y métricas por época en `runs/<run>/`.
- **Vista egocéntrica:** el rojo ve el mapa espejado (su base a la izquierda) y sus acciones E/O se intercambian, así que ambas redes reciben el mismo formato de observación.
- **Dos MAPPO distintos** (`opponent: selfplay`): el azul y el rojo tienen cada uno su actor, crítico y optimizador; no comparten pesos.
  - En cada partida juegan los dos aprendices actuales y ambos aprenden.
  - Con prob. 0.3, uno de ellos enfrenta en cambio a una versión pasada del otro equipo, elegida por PFSP (más probable cuanto peor le va contra ella).

## Estructura

- `src/ctf/env.py`: entorno `CTFParallelEnv`.
- `src/ctf/maps.py`, `src/ctf/paths.py`: generador de mapas y BFS.
- `src/ctf/checkpoint.py`: `RunStore` (checkpoints, `metrics.csv`, `index.json`).
- `src/ctf/mappo/`: actor, crítico, buffer/GAE, políticas rivales y trainer.
- `configs/`: configuraciones de entrenamiento.
- `scripts/`: `train.py`, `evaluate.py`, `watch.py` (GIF o ventana, con HUD del marcador), `marker_trace.py`, `plot.py`.
- `tests/`: tests con pytest (API, reglas, suma cero, trainer).

## Uso

```
docker compose build
docker compose run --rm ctf pytest -q tests
docker compose run --rm ctf python scripts/train.py --config configs/mappo_v2_rules.yaml
docker compose run --rm ctf python scripts/train.py --run-name v2_2v2 --set env.n_per_team=2 env.size=10
docker compose run --rm ctf python scripts/train.py --config configs/selfplay_2v2_walls.yaml
docker compose run --rm ctf python scripts/evaluate.py --a sp2_2v2_walls --b sp2_2v2_walls:300   # A vs B ('random', RUN o RUN:EPOCH)
docker compose run --rm ctf python scripts/marker_trace.py --blue sp2_2v2_walls --red sp2_2v2_walls:300
docker compose run --rm ctf python scripts/watch.py --blue sp2_2v2_walls --red sp2_2v2_walls --stochastic --out runs/viz/sp2.gif
docker compose run --rm ctf python scripts/plot.py --runs sp2_2v2_walls --keys win_blue win_red draw_rate strips_blue strips_red
```

Para ver una ventana en vivo, corre `scripts/watch.py --human` fuera de Docker (requiere `pygame-ce`, `gymnasium`, `pettingzoo`, `numpy`, `torch` y `PYTHONPATH=src`).

## Experimentos del MAPPO propio en Ubuntu

Desde la raíz del repositorio, prepara un entorno con Python 3.12 y el paquete `python3.12-venv` de Ubuntu. Las versiones siguientes son las usadas en la validación.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.14.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy==2.4.6' 'gymnasium==1.2.2' 'pettingzoo==1.27.0' 'PyYAML==6.0.3' 'pytest==9.1.1'
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/ -q
```

La [matriz de experimentos](configs/propio_experiments.yaml) aplica overrides a la [configuración corregida](configs/selfplay_2v2_walls_fix.yaml). Cada combinación de equipo (2v2, 3v3 y 4v4) y semilla (0, 1 y 2) usa un tablero simétrico procedural de 10×10 que se regenera por episodio, radio 3 y máximo de 150 pasos. Cada color aprende en self-play. La liga incluye Random y snapshots cada 10 iteraciones, con selección uniforme. El shaping parte de `beta0=0.5` y llega a cero en la iteración 500 con el presupuesto de referencia.

```bash
# Benchmark corto, 10 iteraciones por tamaño con semilla 42 y resultados separados.
python scripts/run_experiments.py benchmark

# Mostrar los nueve comandos de referencia sin entrenar.
python scripts/run_experiments.py train --dry-run

# Ejecutar las seis réplicas prioritarias una vez decidido el presupuesto común.
python scripts/run_experiments.py train --teams 2 3 --budget 600 --execute

# Reanudar hasta el mismo objetivo, saltar los completos e iniciar los pendientes.
python scripts/run_experiments.py train --teams 2 3 --budget 600 --execute --resume

# Ejecutar 4v4 por separado, con el presupuesto común.
python scripts/run_experiments.py train --teams 4 --budget 600 --execute
```

El lanzador usa un hilo de CPU por defecto y ejecuta un run a la vez. Acepta `--seeds 0 1 2`, `--results-root`, `--threads` y `--time-limit-minutes` para dejar de iniciar runs al cumplir el tiempo indicado. Los presets definitivos son 600/500, 400/333 y 300/250 iteraciones de presupuesto/annealing. Fija el presupuesto antes de iniciar un run y conserva el mismo comando al reanudar. En el CLI de bajo nivel, `--iterations` añade iteraciones y `--target-iterations` fija el total.

Cada run guarda `config.json`, `metadata.json`, `train.log`, `metrics.csv`, `index.json` y `ckpt/` en `runs/<run>/`. Los benchmarks van a `runs/benchmarks/<run>/`. Los checkpoints se publican cada 25 iteraciones y al final. Reanudar conserva actores, críticos, optimizadores, ValueNorm, liga, RNG y contadores, y reinicia los episodios que estaban en curso. Por eso la trayectoria tras la pausa puede diferir de una corrida continua. Las filas de CSV posteriores al checkpoint se vuelven a generar. Si la interrupción ocurre antes del primer checkpoint, usa un nombre o una ruta nueva para repetir desde cero y conservar los artefactos del intento anterior.

## Apéndice: decisiones de diseño

Decisiones tomadas durante el desarrollo, con su motivo. Las marcadas **(equipo)** fueron definidas por los autores del proyecto; las marcadas **(técnica)** se tomaron al implementar para que esas reglas funcionaran.

### Reglas del juego

| Decisión                                                                                                                                                                                            | Motivo                                                                                                                                                                                                     |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **(equipo)** Se puede recoger la bandera rival en cualquier momento: en su base o en el suelo.                                                                                                 | Juego más dinámico que el CTF clásico de "solo en la base".                                                                                                                                             |
| **(equipo)** Acción **quitar**: la bandera del portador cae al suelo.                                                                                                                   | Permite defender sin eliminar agentes.                                                                                                                                                                     |
| **(equipo)** Bandera en el suelo: si la toca su equipo vuelve a su base; si la toca el rival, la recoge.                                                                                       | Recuperar la bandera niega el avance del rival.                                                                                                                                                            |
| **(equipo)** Acción **pasar** la bandera a un aliado adyacente.                                                                                                                         | Permite cooperación ofensiva.                                                                                                                                                                             |
| **(equipo)** Para anotar no hace falta tener la bandera propia en casa.                                                                                                                        | Evita bloqueos mutuos en que ningún equipo puede anotar.                                                                                                                                                  |
| **(equipo)** **Anotar se resuelve antes que quitar.**                                                                                                                                    | En el primer self-play, un defensor acampaba sobre la base y quitaba la bandera justo cuando el portador llegaba. El 70–95% de las partidas entre versiones entrenadas terminaba en empate (punto silla). |
| **(equipo)** **Quitar solo en tu propia mitad** (CTF clásico).                                                                                                                          | Al cruzar a su mitad, el portador queda a salvo. La defensa ocurre en territorio propio.                                                                                                                   |
| **(equipo)** **Siempre existe un camino de movimientos válidos desde la bandera rival hasta la base de cada equipo.** Nadie puede pararse justo en la base ni rodearla para bloquearla. | Elimina el bloqueo físico de la base.                                                                                                                                                                     |
| **(equipo)** El camino se guarda en caché y **solo se recalcula si un agente lo pisa**: el movimiento vale si existe otro camino, y si no se rechaza.                                   | Un BFS en cada paso escala mal con mapas grandes o difíciles.                                                                                                                                             |
| **(equipo)** Si tras un evento de bandera no hay camino, el agente que lo tapa **debe moverse sí o sí**, pero elige a dónde, siempre que sea un movimiento válido.                   | Mantener la garantía sin quitarle la decisión al agente. Se implementó con máscara de acciones.                                                                                                        |
| **(equipo)** Las **bases se comparten** (varios agentes pueden estar en ellas).                                                                                                          | Si no, quien entra a robar en la base rival taparía el final del camino del rival.                                                                                                                        |
| **(técnica)** Las celdas con una bandera en el suelo también se comparten.                                                                                                                   | Si no, al portador que pierde la bandera la tiene debajo y el dueño nunca podría pisarla para devolverla.                                                                                                |
| **(técnica)** El portador al que le quitan la bandera no puede recogerla durante 2 pasos (cooldown).                                                                                          | Si no, la recogería de nuevo en el mismo paso y quitar no tendría efecto.                                                                                                                                |
| **(equipo)** Mapa con **bloqueos**: cajas y murallas.                                                                                                                                    | Juego más táctico.                                                                                                                                                                                       |
| **(técnica)** Mapas simétricos en espejo, conexos y con las bases despejadas; uno nuevo en cada ronda.                                                                                       | Ningún equipo tiene ventaja de mapa, siempre hay camino entre cualquier par de celdas libres, y las políticas generalizan en vez de memorizar un mapa.                                                   |

### Recompensa

| Decisión                                                                                                                                                     | Motivo                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **(equipo)** Hay un puntaje según qué tan cerca está **tu bandera de tu base** y qué tan cerca está **la bandera enemiga de tu base**. | Da una señal densa ligada al objetivo del juego.                                                                                                                                             |
| **(equipo)** **Suma cero:** lo que suma un equipo se le resta al otro.                                                                            | Juego competitivo puro; evita la colusión entre equipos.                                                                                                                                     |
| **(equipo)** El puntaje de posición es un **marcador** que se mantiene según dónde estén las banderas, **no se acumula por paso**.      | Retener la bandera no debe dar puntos (evita el "flag camping"). Por eso se paga solo el cambio del marcador.                                                                                 |
| **(equipo)** **Al terminar la ronda el marcador no cuenta:** solo cuenta la victoria.                                                             | El retorno de una ronda es exactamente ±r_win o 0. Es la forma de reward shaping basada en potenciales (Ng et al., 1999), que no cambia la política óptima.                                |
| **(equipo)** El marcador **pierde importancia con el tiempo**.                                                                                    | Al inicio guía la exploración y al final el agente optimiza solo la victoria. β baja a 0 a lo largo del entrenamiento (`anneal_epochs`); opcionalmente puede bajar dentro de cada ronda. |
| **(equipo)** **Sin incentivos de rol individuales** (por ejemplo, "premiar al defensor por quedarse en base").                                    | Son heurísticas que invalidan cualquier afirmación sobre comportamiento emergente. Los roles deben surgir del ID one-hot + el crítico centralizado + el self-play.                         |
| **(técnica)** La distancia del marcador es la de camino real (BFS con paredes), no Manhattan.                                                          | Con murallas, la distancia Manhattan engaña sobre qué tan cerca está algo.                                                                                                                 |
| **(técnica)** El límite de tiempo se trata como final real de la ronda (sin bootstrap del valor).                                                     | La ronda realmente termina, vale 0, y el tiempo restante va en la observación.                                                                                                               |

### Agentes y entrenamiento

| Decisión                                                                                                              | Motivo                                                                                                          |
| ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| **(equipo)** MAPPO implementado desde cero, con CTDE: actor con observación local y crítico con estado global. | Base del proyecto. MAPPO es estable en espacios discretos (Yu et al., 2022).                                    |
| **(equipo)** **Dos MAPPO distintos**, uno para el azul y otro para el rojo, sin compartir red.             | Evaluar dos aprendices independientes que compiten.                                                             |
| **(técnica)** Dentro de cada equipo, actor compartido + ID one-hot por agente.                                  | Más datos por actualización, y el ID permite que surjan roles distintos.                                      |
| **(técnica)** Vista egocéntrica: el rojo ve el mapa espejado.                                                  | Ambos aprendices enfrentan exactamente el mismo problema. Se verificó con 18,000 estados espejados idénticos. |
| **(técnica)** Liga por equipo con PFSP: con prob. 0.3 un aprendiz enfrenta una versión pasada del rival.       | Evita el olvido de estrategias y los ciclos del self-play puro.                                                 |
| **(técnica)** Máscara de acciones (logits −∞ para las inválidas).                                           | Aplica la regla de "moverse sí o sí" sin quitar la decisión a la red, y evita desperdiciar acciones.         |
| **(equipo)** Todo corre en Docker; los pesos se guardan por época en `runs/<run>/` para comparar instancias.  | Reproducibilidad, y poder ver cómo escala el entrenamiento entre épocas.                                      |


### Bot heurístico

Política basada en **reglas fijas, sin aprendizaje**. A diferencia de MAPPO, tiene acceso al **estado completo del entorno**, por lo que constituye un rival exigente.

**Roles** (fijos según el ID):
- Agente 0: atacante.
- Agente 1: defensor.
- En 1v1, el único agente ataca.

**Reglas** (en cada paso, cada agente aplica la primera que se cumpla):
1. Si lleva la bandera rival, vuelve a su base.
2. Si un portador rival está adyacente en su mitad del mapa, le quita la bandera.
3. Si un rival lleva su bandera, el compañero más cercano lo persigue.
4. Si su bandera quedó en el suelo, el compañero más cercano la devuelve.
5. Si no:
   - el atacante va por la bandera rival;
   - el defensor persigue a los rivales que entran a su mitad o espera frente a su base.

**Movimiento:** los desplazamientos siguen el camino más corto calculado con BFS, evitando paredes y agentes. Con probabilidad `0.05` ejecuta una acción válida al azar para evitar bloqueos.

**Implementación:** `src/ctf/mappo/heuristic.py` · uso: `python scripts/evaluate.py --a <run> --b heuristic`

## Evaluación experimental y GIFs

Desde la raíz en Linux, con tmux y la `.venv` del proyecto (incluye pandas y Pillow). La cola usa dos procesos CPU, un hilo por proceso, y los 18 checkpoints finales numerados del bloque 600 en `runs/`. No entrena. Antes de empezar, mantener el equipo despierto.

```bash
bash scripts/evaluation_queue.sh plan     # comprobar checkpoints y presupuesto sin jugar
bash scripts/evaluation_queue.sh start    # iniciar en tmux, sesión ctf-evaluation
bash scripts/evaluation_queue.sh status
bash scripts/evaluation_queue.sh logs     # Ctrl+C sale del seguimiento
bash scripts/evaluation_queue.sh stop     # solicitar pausa
bash scripts/evaluation_queue.sh resume   # tras la pausa o al resolver un error
```

El directorio `runs/evaluation_final/` está excluido de Git. El manifiesto `experiment_config.json` fija las semillas, mapas, horizontes y hashes de modelos, configuraciones y código del juego. La cola rechaza cambios incompatibles al reanudar. En caso de error, consultar `queue.log` y esperar a que la sesión esté inactiva antes de reanudar. Se conserva cada pareja completa del archivo `.partial`, se descarta una pareja incompleta y se verifican los CSV terminados. Una pausa durante la consolidación deja que esta termine.

La matriz cubre 2v2, 3v3 y 4v4 en los 13 escenarios de [evaluation_maps.yaml](configs/evaluation_maps.yaml). Se usan los siete tipos de cruce, semillas de entrenamiento 0, 1, 2 emparejadas entre algoritmos y una sola serie para cada cruce entre bots. Por combinación de mapa y tamaño de equipo hay 17 cruces. Cada uno usa 100 parejas de colores en M1 y 50 en los otros escenarios, desde la semilla de mapa 51.000.000. Son **71.400 partidas** en 39 CSV.

El horizonte es de 150 pasos en 10×10 y 12×12 y de 200 en 16×16 y 18×18. El tiempo normalizado forma parte de la observación del actor. Comparar entre horizontes mezcla el efecto de tamaño y tiempo disponible. Para aislar el tamaño se puede ejecutar posteriormente el control opcional de 150 pasos en los mapas grandes, en otro directorio, y compararlo con las filas de 150 pasos de la matriz principal.

```bash
.venv/bin/python scripts/run_evaluation_experiments.py --maps M5 M6 M8 M9 open16 open18 --uniform-horizon --output runs/evaluation_control_150 --execute
```

### Resultados

- `2v2/M1.csv` y equivalentes contienen cada partida desde la perspectiva de A. La clave de partida es `pair_id` junto a `side_a`. La columna `actions` guarda el prefijo a y un dígito por agente y paso, en orden de `possible_agents`.
- `consolidated/evaluation_all.csv` reúne los 39 bloques tras validar parejas, semillas, roles, mapas, resultados y presupuesto. Cada partida aparece una vez.
- `consolidated/summary_by_seed.csv` contiene una fila por mapa, tamaño de equipo, algoritmo, rival y réplica. Se muestran las dos perspectivas salvo en Random contra Random. Para un bot que enfrenta a MAPPO, la réplica identifica la semilla del rival entrenado. Los cruces de bots usan `bots`. Los contadores de movimientos y BFS son del entorno completo.
- `summary_by_map.csv` y `summary_by_color.csv` en la misma carpeta promedian las réplicas y muestran desviación muestral del score y la tasa de victorias cuando hay varias réplicas. `summary_by_team.csv` pondera los mapas por igual dentro de cada horizonte y réplica. El score vale 1 por victoria, 0,5 por empate y 0 por derrota.
- `gifs/gif_index.csv` enlaza cada GIF con la fila original y el criterio de selección. Se seleccionan tres partidas de propio contra RLlib por bloque, priorizando una por resultado con duración central y completando los huecos con ejemplos de pases, quites o congestión. M1 añade una por cada cruce con bots y equipo. Son 135 GIFs ilustrativos. La reproducción verifica las acciones, paredes, spawns, duración, ganador y eventos antes de publicar cada GIF.

La cola consolida y genera la galería automáticamente. Para repetir operaciones por separado con la cola inactiva o reproducir la partida número 42 del CSV consolidado (se cuenta desde 1, sin la cabecera):

```bash
.venv/bin/python scripts/summarize_evaluation.py
.venv/bin/python scripts/replay_evaluation.py --gallery
.venv/bin/python scripts/replay_evaluation.py --row 42 --fps 8
```

## Gráficos de evaluación y entrenamiento

Desde la raíz, con pandas y Matplotlib instalados en la `.venv`, se pueden regenerar las figuras sin ejecutar partidas ni cargar modelos.

```bash
.venv/bin/python scripts/plot_evaluation.py
```

El [script](scripts/plot_evaluation.py) lee los cuatro `summary_by_*.csv` de `runs/evaluation_final/consolidated/` y contrasta los recuentos con `evaluation_all.csv` si existe. Guarda los PNG individuales y las tablas de eventos y coste en `runs/evaluation_final/figuras_M1/`. Si faltan las métricas de entrenamiento, omite las dos figuras y la tabla de coste que dependen de ellas. Usa `--evaluation-only` para trabajar exclusivamente con la evaluación.

```bash
# Cambiar el mapa de referencia y exportar imágenes de alta resolución
.venv/bin/python scripts/plot_evaluation.py --reference M8 --dpi 300

# Generar figuras a partir de copias de los CSV en otro directorio
.venv/bin/python scripts/plot_evaluation.py --evaluation-only --input datos/consolidated --out figuras
```

La referencia determina las vistas detalladas, incluida la matriz y el desglose por color. Los mapas de calor comparan todos los escenarios disponibles. La puntuación equivale a victorias más medio empate como fracción del total. La variabilidad corresponde a la desviación estándar muestral entre semillas de entrenamiento. Las tasas de eventos por 100 pasos se calculan por réplica antes de promediar. Para comparar tamaños, tener presente que los escenarios de 16×16 y 18×18 admiten 200 pasos y los demás 150.

Las curvas de entrenamiento ponderan por partidas terminadas en una ventana móvil de 15 bloques por semilla, ajustable con `--smooth`. Muestran el rendimiento interno de la liga. Las comparaciones con rivales fijos proceden de la evaluación de los checkpoints finales. Para dibujar métricas concretas de runs individuales se conserva `scripts/plot.py`.
