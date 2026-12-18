#!/bin/bash
#SBATCH --job-name=brain
#SBATCH --partition=GPU_nvrtx6000pro
#SBATCH --nodelist=gpu5
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.out

# Submit from inside the BRaIn folder:   sbatch run_pipeline.sh
# Safe to resubmit: finished stages are skipped, and stage b resumes
# from its last saved bug.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"          # the BRaIn folder you ran sbatch from

# gpu5 has Blackwell GPUs (sm_120), which need a newer PyTorch/vLLM than the
# original venv has, so it uses its own environment. Every other node uses venv/.
case "$(hostname -s)" in
    gpu5) source "$HOME/venv_gpu5/bin/activate" ;;
    *)    source venv/bin/activate ;;
esac
echo "Using Python env: $VIRTUAL_ENV"
export PYTHONUNBUFFERED=1       # print progress to the log right away
export HF_HUB_OFFLINE=1         # use only models already on disk; never contact
export TRANSFORMERS_OFFLINE=1   # Hugging Face during the (energy-measured) run

STATE_DIR="Output/.pipeline_state"
mkdir -p "$STATE_DIR"

ES_HOME="$HOME/elasticsearch-8.8.2"
ES_PID_FILE="$HOME/es.pid"
ES_URL="http://gpu5:9200"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

# Start Elasticsearch (if not running) and check the indexes exist.
# Only called before stages that use it (a and c). Stops when the job ends.
ensure_elasticsearch () {
    if ! curl -s "$ES_URL" >/dev/null; then
        echo ">>> Starting Elasticsearch"
        "$ES_HOME/bin/elasticsearch" -d -p "$ES_PID_FILE"
        trap 'echo ">>> Stopping Elasticsearch"; kill "$(cat "$ES_PID_FILE")" 2>/dev/null || true' EXIT
        for i in $(seq 1 60); do                  # wait up to 5 minutes
            curl -s "$ES_URL" >/dev/null && break
            sleep 5
        done
        curl -s "$ES_URL" >/dev/null || { echo "Elasticsearch did not start; see ~/es_logs/"; exit 1; }
    fi
    # Right after startup the indexes are still loading from disk (status red,
    # no doc count). Wait until they're usable before checking them.
    echo ">>> Waiting for indexes to load"
    curl -s "$ES_URL/_cluster/health?wait_for_status=yellow&timeout=300s&pretty" | grep -E '"status"|timed_out' || true
    curl -s "$ES_URL/_cat/indices?v"
    # Stages a and c only SEARCH these indexes; they don't build them.
    for idx in defects4j defects4j_reretrieval; do
        count=$(curl -s "$ES_URL/$idx/_count" | python -c 'import sys,json; print(json.load(sys.stdin).get("count",0))' 2>/dev/null || echo 0)
        if [[ "$count" -eq 0 ]]; then
            echo "ERROR: index '$idx' is missing or empty. Restore or build it first."
            exit 1
        fi
        echo ">>> Index $idx has $count documents"
    done
}

run_stage () {
    local name="$1" script="$2" needs_es="${3:-no}"
    if [[ -f "$STATE_DIR/$name.done" ]]; then
        echo ">>> Skipping $name (already finished)"
        return
    fi
    [[ "$needs_es" == "es" ]] && ensure_elasticsearch
    echo ">>> Starting $name at $(date)"
    srun python "$script"
    touch "$STATE_DIR/$name.done"
    echo ">>> Finished $name at $(date)"
}

#run_stage a src/BRaIn/a_Cache_initial_search_files.py es
run_stage b src/BRaIn/b_Generate_Feedback.py
#run_stage c src/BRaIn/c_PRF_Scoring_cache.py es
#run_stage d src/BRaIn/d_Ranked_Performance.py

echo "All stages done at $(date)"
