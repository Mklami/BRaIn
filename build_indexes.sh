#!/bin/bash
#SBATCH --job-name=brain-index
#SBATCH --partition=GPU_nvrtx4090
#SBATCH --nodelist=gpu4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.out

# Rebuilds the two Elasticsearch indexes the pipeline searches:
#   defects4j              (stage a and c)  from ~/defects4j/checkouts
#   defects4j_reretrieval  (stage c)        from the defects4j index
# Submit from inside the BRaIn folder:   sbatch build_indexes.sh
# Safe to resubmit: finished work is kept, nothing is deleted except a
# half-built defects4j_reretrieval index, which is rebuilt from scratch.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONUNBUFFERED=1
export PYTHONPATH=src
export PATH="$HOME/defects4j/framework/bin:$PATH"   # for bugs with no existing checkout

ES_HOME="$HOME/elasticsearch-8.8.2"
ES_PID_FILE="$HOME/es.pid"
ES_URL="http://gpu4:9200"
STATE_DIR="Output/.index_state"
mkdir -p "$STATE_DIR"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

# --- Start Elasticsearch ---
if ! curl -s "$ES_URL" >/dev/null; then
    echo ">>> Starting Elasticsearch"
    "$ES_HOME/bin/elasticsearch" -d -p "$ES_PID_FILE"
    trap 'echo ">>> Stopping Elasticsearch"; kill "$(cat "$ES_PID_FILE")" 2>/dev/null || true' EXIT
    for i in $(seq 1 60); do
        curl -s "$ES_URL" >/dev/null && break
        sleep 5
    done
    curl -s "$ES_URL" >/dev/null || { echo "Elasticsearch did not start; see ~/es_logs/"; exit 1; }
fi

# --- 1. Create the main index (only if it doesn't exist yet) ---
python -c "
from IR.Indexer.Index_Creator import Index_Creator
Index_Creator().create_index(delete_if_exists=False)
"

# --- 2. Fill it (resumable: skips versions already indexed) ---
echo ">>> Filling defects4j index at $(date)"
srun python src/IR/Indexer/build_defects4j_index.py \
    --checkouts "$HOME/defects4j/checkouts" \
    --workdir "$HOME/d4j_tmp"

# --- 3 + 4. Build the re-retrieval index from it ---
# Reindexer_FULL.py isn't resumable, so if a previous run didn't finish,
# delete the partial index and start this step over.
if [[ -f "$STATE_DIR/reretrieval.done" ]]; then
    echo ">>> Re-retrieval index already built"
else
    echo ">>> Building defects4j_reretrieval index at $(date)"
    python -c "
from IR_Reretrieval.Indexer.Index_Creator import Index_Creator
Index_Creator().create_index(delete_if_exists=True)
"
    srun python src/IR_Reretrieval/ReIndexCreator/Reindexer_FULL.py
    touch "$STATE_DIR/reretrieval.done"
fi

curl -s "$ES_URL/_cat/indices?v"
echo "Done at $(date)"
