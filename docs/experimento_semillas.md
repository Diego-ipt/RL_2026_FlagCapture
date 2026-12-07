# Experimento: estabilidad del self-play con 3 semillas

## Resumen

- **Qué se probó:** se entrenó el self-play 2v2 (10×10, con cajas y murallas) con 3 semillas para ver si los resultados se repiten.
- **Qué pasó:** con la configuración original, **en 2 de 3 semillas uno de los equipos nunca aprendió a anotar**.
- **Qué se cambió:** dos parámetros. El rival de la liga pasó a elegirse al azar y el marcador de posición se mantiene más tiempo.
- **Resultado:** con esos cambios, **las 3 semillas aprendieron con ambos colores**. MAPPO le gana un 90,5% a Random y un 54% al bot heurístico.

## 1. Configuración

- **Base:** `configs/selfplay_2v2_walls.yaml` (600 épocas, 16 entornos, 128 pasos por época).
- **Semillas:** 0, 1 y 2.
- **Evaluación:** `scripts/evaluate.py` con 200 partidas por enfrentamiento, la mitad con cada color, en modo greedy.
- **Rivales:** Random y el bot heurístico (`src/ctf/mappo/heuristic.py`).

## 2. Problema detectado (configuración original)

![Curvas de entrenamiento, configuración original](img/semillas_original.png)

| Semilla | Azul vs Random | Rojo vs Random | Diagnóstico |
|---|---|---|---|
| s0 | 95% | **0%** | El rojo nunca aprendió a anotar |
| s1 | **0%** | 72% | El azul nunca aprendió; el rojo deja de anotar al final |
| s2 | 89% | 92% | Correcto: ambos aprenden y terminan ~50/50 |

Las curvas muestran dos fallas:

1. **Un equipo se queda atrás desde el inicio y nunca se recupera** (s0 y s1). En s0, el azul gana ~95% de las partidas durante todo el entrenamiento y el rojo se queda en 0. En s1 pasa lo mismo, con los colores al revés. Como el color que falla cambia según la semilla, no es una ventaja del mapa.
2. **Un equipo pierde lo aprendido cuando se apaga el marcador** (s1). Desde ~0,55M pasos, el rojo deja de anotar. Los empates suben a ~95% y las partidas llegan al límite de 150 pasos. Eso coincide con el momento en que β (el peso del marcador de posición) se acerca a 0, en la época 350, ~0,72M pasos.

**Causa probable:**
- La liga usaba PFSP con `pfsp_power=2`, que elige con más probabilidad a los rivales contra los que el aprendiz pierde. Si un equipo no sabe anotar, pierde contra todos y solo enfrenta rivales fuertes, sin ninguno del que pueda aprender.
- Cuando el marcador se apaga, ese equipo ya no recibe ninguna señal: nunca gana, así que la recompensa siempre es 0 o −1.

## 3. Corrección

Se cambiaron dos parámetros (`configs/selfplay_2v2_walls_fix.yaml`):

| Parámetro | Antes | Después | Efecto |
|---|---|---|---|
| `pfsp_power` | 2.0 | **0.0** | El rival de la liga se elige de forma uniforme, incluidos Random y las versiones antiguas y débiles, que siempre están en la liga |
| `anneal_epochs` | 350 | **500** | El marcador de posición dura más antes de llegar a 0 |

## 4. Resultados con la corrección

![Curvas de entrenamiento, original vs corregido](img/semillas_fix.png)

En las semillas corregidas, ambos colores terminan cerca de 50/50. Los empates se mantienen en ~5% y las partidas duran ~35 pasos.

| Semilla | vs Random | Azul / Rojo vs Random | vs Heurístico (V / E / D) |
|---|---|---|---|
| fix_s0 | 92,5% | 94% / 91% | 56,5% / 5,5% / 38,0% |
| fix_s1 | 90,0% | 90% / 90% | 48,0% / 4,0% / 48,0% |
| fix_s2 | 89,0% | 85% / 93% | 58,0% / 2,5% / 39,5% |

V = victorias, E = empates, D = derrotas.

**Comparación (promedio ± desviación estándar de las 3 semillas):**

| Métrica | Original | Corregida |
|---|---|---|
| Victorias vs Random | 58,0% ± 28,7 | **90,5% ± 1,8** |
| Victorias vs Heurístico | 28,3% ± 25,2 | **54,2% ± 5,4** |
| Derrotas vs Heurístico | 51,7% ± 14,8 | **41,8% ± 5,4** |
| Empates vs Heurístico | 20,0% ± 25,6 | **4,0% ± 1,5** |
| Semillas donde un color tiene 0% vs Random | 2 de 3 | **0 de 3** |

## 5. Conclusiones

1. **El self-play original era inestable.** El resultado dependía de la semilla, y en 2 de 3 uno de los equipos no aprendía. Con una sola semilla no se habría detectado.
2. **La corrección lo estabiliza.** El rendimiento es alto y parejo en las 3 semillas: la desviación contra Random baja de 28,7 a 1,8 puntos. Además, no empeora la semilla que ya funcionaba (s2: 90,5% → 89%).
3. **MAPPO supera al bot heurístico**, aunque el bot ve el mapa completo y MAPPO solo una ventana local: 54% de victorias contra 42% de derrotas.

**Limitación:** se cambiaron dos parámetros a la vez, así que no se sabe cuál de los dos es responsable de la mejora. Para separarlo, habría que entrenar con un solo cambio a la vez.

## 6. Cómo reproducir

```bash
# Original
python scripts/train.py --config configs/selfplay_2v2_walls.yaml --run-name sp2_s0 --set seed=0
# Corregida
python scripts/train.py --config configs/selfplay_2v2_walls_fix.yaml --run-name sp2_fix_s0 --set seed=0
# Evaluación
python scripts/evaluate.py --a sp2_fix_s0 --b random
python scripts/evaluate.py --a sp2_fix_s0 --b heuristic
# Curvas
python scripts/plot.py --runs sp2_s0 sp2_s1 sp2_fix_s0 sp2_fix_s1 --keys win_blue win_red draw_rate ep_len
```

Repetir con las semillas 1 y 2 (`seed=1`, `seed=2`). Los modelos entrenados no están en el repo, porque `runs/` está en `.gitignore`; están en el Drive del grupo.
