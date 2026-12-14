#!/bin/bash
#SBATCH --job-name=brain
#SBATCH --partition=GPU_nvrtx4090
#SBATCH --nodelist=gpu4
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.out

# Submit from inside the BRaIn folder:   sbatch run_pipeline.sh
# Safe to resubmit: finished stages are skipped, and stage b resumes
# from its last saved bug.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"          # the BRaIn folder you ran sbatch from
source venv/bin/activate
export PYTHONUNBUFFERED=1       # print progress to the log right away

STATE_DIR="Output/.pipeline_state"
mkdir -p "$STATE_DIR"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

run_stage () {
    local name="$1" script="$2"
    if [[ -f "$STATE_DIR/$name.done" ]]; then
        echo ">>> Skipping $name (already finished)"
        return
    fi
    echo ">>> Starting $name at $(date)"
    srun python "$script"
    touch "$STATE_DIR/$name.done"
    echo ">>> Finished $name at $(date)"
}

run_stage a src/BRaIn/a_Cache_initial_search_files.py
run_stage b src/BRaIn/b_Generate_Feedback.py
run_stage c src/BRaIn/c_PRF_Scoring_cache.py
run_stage d src/BRaIn/d_Ranked_Performance.py

echo "All stages done at $(date)"
