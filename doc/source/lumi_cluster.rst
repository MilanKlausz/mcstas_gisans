====================================
Working on LUMI (and other clusters)
====================================

The package runs on any Slurm cluster where a container (or a conda environment) with BornAgain can be used. This
page collects what differs from :doc:`dmsc_cluster` on the EuroHPC supercomputer LUMI (CSC, Finland), where the
multi-node scaling of ``mg_fit`` was measured. The general rules (one ``mg_cluster_worker`` per extra node, the
address file on a shared file system, the output of TOF event runs on a shared file system) are the same.

Nodes, partitions and memory
----------------------------
- A LUMI-C node has 128 cores with 2 hardware threads each (``nproc`` = 256 inside a job) and about 224 GB of usable
  memory (``--mem=224G`` for a full node).
- Partitions: ``standard`` (whole nodes, up to 2 days), ``small`` (parts of a node, up to 4 nodes, 3 days) and
  ``debug`` (30 min, up to 4 nodes; for tests only). Check the current limits with ``sinfo`` and the LUMI
  documentation.
- A full-node job: ``--nodes=N --ntasks-per-node=1 --cpus-per-task=128 --mem=224G``. ``srun`` does not inherit
  ``--cpus-per-task`` from ``sbatch``: give it to every job step explicitly.
- The ``/tmp`` of a compute node is in memory and counts against the job's memory: keep large files (e.g. TOF event
  output) on the project's scratch file system.

Containers
----------
- Singularity is available without a module. Bind the full project paths
  (``singularity exec --bind /project/<project>,/scratch/<project> image.sif ...``); binding ``/project`` or
  ``/scratch`` alone does not work. ``--unsquash`` is not needed (unlike the DMSC *quark* nodes).
- Images cannot be built on LUMI (no root): build the image elsewhere and copy it, or wrap a conda environment into an
  image with ``cotainr`` (``module load CrayEnv cotainr``).
- Code and inputs belong on the project file system (``/project/<project>``, small file quota: no conda environments
  with many files), outputs on ``/scratch/<project>``.

Processes, threads and nodes
----------------------------
- ``mg_fit`` on one node: 256 processes with ``--bornagain_number_of_threads 4`` used the node fully; all layouts that
  used the 256 hardware threads were equally fast. One evaluation of the microgel model (D22 high resolution, 82x33
  outgoing directions) took 49 s on one node (about 2.4 times a DMSC *quark* node).
- Several nodes: multi-node TCP between compute nodes works (the coordinator and the ``mg_cluster_worker`` processes
  find each other through the address file). The scaling of a Differential Evolution fit (table in
  :doc:`dmsc_cluster`) says: one evaluation at a time gains little beyond about 16 nodes; with ``--de_parallel``
  (the whole generation at once) 64 nodes still gave 33x. As a rule, use at most about 3-4 nodes per simulated point
  of a generation, and ``--de_parallel`` beyond 16 nodes.
- Starting a job on 64 nodes (loading data, connecting the workers) took about 1-1.5 min.

A multi-node fit
----------------

.. code-block:: bash

   #!/bin/bash
   #SBATCH --account=<project>
   #SBATCH --partition=standard
   #SBATCH --nodes=16
   #SBATCH --ntasks-per-node=1
   #SBATCH --cpus-per-task=128
   #SBATCH --mem=224G
   #SBATCH --time=24:00:00

   PROJECT=/project/<project>; SCRATCH=/scratch/<project>
   IMAGE=$PROJECT/<you>/containers/bornagain_v23.0_scipp_apptainer.sif
   CODE=$PROJECT/<you>/mcstas_gisans/src
   ADDR=$SCRATCH/<you>/cluster/address_${SLURM_JOB_ID}.json
   RUN="singularity exec --bind $PROJECT,$SCRATCH $IMAGE env PYTHONPATH=$CODE"

   # one worker on every node except this one (srun needs --cpus-per-task again)
   srun --relative=1 --nodes=$((SLURM_NNODES-1)) --ntasks=$((SLURM_NNODES-1)) --ntasks-per-node=1 --cpus-per-task=128 \
     $RUN python -m mcstas_gisans.cluster --address_file $ADDR --processes 256 &

   $RUN python -m mcstas_gisans.fit ... --parallel_processes 256 --bornagain_number_of_threads 4 \
     --cluster_nodes $SLURM_NNODES --cluster_address_file $ADDR --de_parallel --output_dir $SCRATCH/<you>/fits/...
   wait

Fits longer than the time limit continue in their ``--output_dir`` (see the fitting guide, "Batch jobs that continue
themselves", and ``examples/slurm/chain_fit.sh``).

McStas
------
There is no McStas module on LUMI. A working route: generate the C code of the instrument where McStas is installed
(``mcrun -c`` leaves ``<instrument>.c``), copy it with its data files and the ``libmcpl`` library and header of that
McStas installation, and compile it on a login node with the Cray compiler wrapper, e.g.
``cc -O2 -std=c99 -DUSE_MPI -o instr.out instr.c -Imcpl/include -Lmcpl/lib -Wl,-rpath,$PWD/mcpl/lib -lmcpl -lm``;
run it with ``srun --ntasks-per-node=128 --cpus-per-task=1``. The per-rank MCPL files are merged at the end as on
other clusters.
