#!/usr/bin/env bash
# Cola de evaluación y galería, independiente de las colas de entrenamiento.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
session=ctf-evaluation
root=runs/evaluation_final
python="$PWD/.venv/bin/python"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
active() { tmux has-session -t "=$session" 2>/dev/null; }
stage() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee "$root/status"; }
finish() {
    local rc=$?
    if (( rc == 75 )); then
        stage "PAUSA. Usa bash scripts/evaluation_queue.sh resume"
    elif (( rc != 0 )); then
        stage "ERROR en $phase (código $rc). Revisa $root/queue.log"
    else
        stage "FINALIZADA. CSV en $root/consolidated y GIFs en $root/gifs"
    fi
}
case "${1:-status}" in
    plan) "$python" scripts/run_evaluation_experiments.py ;;
    start|resume)
        command -v tmux >/dev/null
        [[ -x $python ]] || { echo "Falta la .venv del proyecto"; exit 1; }
        if active; then echo "La cola ya está activa"; exit 1; fi
        mkdir -p "$root"
        if [[ -f $root/STOP ]]; then mv "$root/STOP" "$root/last_stop"; fi
        tmux new-session -d -s "$session" -c "$PWD" bash scripts/evaluation_queue.sh _run
        echo "Sesión $session creada. Registro en $root/queue.log"
        ;;
    status)
        if active; then echo "tmux activo"; else echo "tmux inactivo"; fi
        if [[ -f $root/status ]]; then cat "$root/status"; fi
        if [[ -f $root/STOP ]]; then echo "Pausa solicitada"; fi
        if [[ -d $root ]]; then
            printf 'Bloques completos de 39: '
            find "$root" -mindepth 2 -maxdepth 2 -type f -path "*/[234]v[234]/*.csv" | wc -l
        fi
        if [[ -f $root/queue.log ]]; then tail -n 4 "$root/queue.log"; fi
        ;;
    logs) exec tail -n 24 -F "$root/queue.log" ;;
    stop)
        if active; then touch "$root/STOP"; echo "Pausa solicitada al terminar la pareja o GIF actual."
        else echo "La cola ya está detenida."; fi
        ;;
    _run)
        exec 9>"$root/queue.lock"
        flock -n 9 || exit 1
        exec >>"$root/queue.log" 2>&1
        phase=dependencias
        trap finish EXIT
        "$python" -c 'import pandas, PIL.Image, torch'
        phase=evaluación
        stage "EVALUACIÓN. Dos procesos en CPU y consolidación automática"
        nice -n 8 "$python" scripts/run_evaluation_experiments.py --workers 2 --execute
        if [[ -e $root/STOP ]]; then exit 75; fi
        phase=galería
        stage "GALERÍA. Reproducción y verificación"
        nice -n 8 "$python" scripts/replay_evaluation.py --gallery
        ;;
    *) echo "Uso: bash scripts/evaluation_queue.sh {plan|start|status|logs|stop|resume}" >&2; exit 2 ;;
esac
