#!/bin/bash
# A fit longer than the time limit of the queue, as a chain of jobs of this script (doc: fitting_optimisers, "Batch jobs that continue themselves").
#
# Every job submits its successor when it starts, with a dependency that is met only if this job ends abnormally (time
# limit, node failure); a job that finishes normally (the fit is done) leaves a dependency that can never be met, and
# slurm removes the successor. mg_fit continues the fit in its --output_dir automatically; MAX_SEGMENTS ends a chain
# that keeps failing. Usage (all mg_fit options after the script; --output_dir must be the same in every job):
#
#   sbatch examples/slurm/chain_fit.sh <MCPL file> --instrument ... --fit ... --output_dir fits/my_fit
#   MAX_SEGMENTS=8 sbatch examples/slurm/chain_fit.sh ...
#
# Adapt the #SBATCH lines and the environment (conda environment or container) to your cluster.

#SBATCH --job-name=mg_fit_chain
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=mg_fit_chain_%x.log
#SBATCH --open-mode=append

set -euo pipefail
SEGMENT=${SEGMENT:-1}
MAX_SEGMENTS=${MAX_SEGMENTS:-5}
echo "=== $(date -Is) job $SLURM_JOB_ID, segment $SEGMENT of at most $MAX_SEGMENTS"

if [ "$SEGMENT" -lt "$MAX_SEGMENTS" ]; then
  SCRIPT=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=//p' | awk '{print $1}')
  sbatch --dependency=afternotok:"$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
         --export=ALL,SEGMENT=$((SEGMENT + 1)),MAX_SEGMENTS="$MAX_SEGMENTS" "$SCRIPT" "$@"
fi

# one process per core of the node, one BornAgain thread each (the default); on nodes with many cores a few threads
# per process can be faster: add e.g. --bornagain_number_of_threads 2 to the options
python -m mcstas_gisans.fit "$@"
