=================================
Running on computing clusters
=================================

``mcstas_gisans`` runs on any Slurm cluster where BornAgain can be used, either in a conda environment or in a
container. This page describes what is common to all clusters first, then the few things that differ on the two
clusters it has been used on: the ESS Data Management and Software Centre (:ref:`DMSC <cluster_dmsc>`) and the EuroHPC
supercomputer :ref:`LUMI <cluster_lumi>`. In all examples, ``/path/to/...`` and ``<project>`` stand for your own
directories and project; adapt the ``#SBATCH`` lines to your cluster and allocation.

.. _cluster_containers:

BornAgain in a container
------------------------

BornAgain can be installed from PyPI, but its Linux wheels need *glibc* 2.31 or newer
(`installation notes <https://bornagainproject.org/21/installation/install/linux/>`__), which older cluster systems do
not have, not even in a conda environment. The solution is a `Singularity <https://docs.sylabs.io/guides/3.3/user-guide/index.html>`__
(`Apptainer <https://apptainer.org/>`__) container with the software environment, in which the ``mcstas_gisans`` code
is run.

Container images
~~~~~~~~~~~~~~~~

The definition files are in the `resources/apptainer <https://github.com/MilanKlausz/mcstas_gisans/tree/master/resources/apptainer>`__
directory of the repository:

- *bornagain_v23.0_scipp_apptainer.def* → **BornAgain 23.0** (the default version, see :doc:`installation_and_usage`)
  with numpy 2.4.3, scipy, matplotlib, h5py, mcpl, scipp 26.8, scippneutron 26.7, pillow and tqdm (all versions pinned)
- *bornagain_v24_scipp_apptainer.def* → **BornAgain 24.1** with the same packages (latest releases at build time; the
  built-in models run with it, with the same results as 23.0 with average materials (the default), see
  :doc:`technical_details`)

An image has to be built only once and can then be used by all jobs. The images contain only the dependencies:
``mcstas_gisans`` itself is **not** installed in them. Instead, the *src* directory of a checkout of the repository is
put on the ``PYTHONPATH`` inside the container, and the scripts are run as Python modules (``python -m mcstas_gisans.run``
instead of ``mg_run``, ``python -m mcstas_gisans.plot`` instead of ``mg_plot``, ``python -m mcstas_gisans.fit`` instead
of ``mg_fit``, ``python -m mcstas_gisans.cluster`` instead of ``mg_cluster_worker``). This way, changes of the code take
effect without rebuilding the container, and different versions (branches) of the code can be used with the same image.

Building an image
~~~~~~~~~~~~~~~~~

The content of *bornagain_v23.0_scipp_apptainer.def* (without its comments) is:

.. code-block:: dockerfile

   Bootstrap: docker
   From: python:3.11

   %post
       pip install --no-cache-dir --root-user-action=ignore \
           bornagain==23.0 numpy==2.4.3 scipy==1.17.1 matplotlib==3.10.8 h5py==3.16.0 \
           mcpl==2.2.8 pillow==12.1.1 tqdm==4.67.3 \
           scipp==26.8.0 scippneutron==26.7.0 scippnexus==26.1.1 plopp==26.9.0

   %test
       MPLCONFIGDIR=/tmp python -c "import bornagain, numpy, scipy, matplotlib, h5py, mcpl, tqdm, PIL, scipp, scippneutron, scippnexus; print('BornAgain', bornagain.version_str, 'numpy', numpy.__version__, 'scipp', scipp.__version__, 'scippneutron', scippneutron.__version__)"

**With root permissions** (on one's own Linux system):

.. code-block:: bash

   sudo singularity build bornagain_v23.0_scipp_apptainer.sif bornagain_v23.0_scipp_apptainer.def

and the *.sif* file is copied to the cluster. Build it for *x86_64* (building on Apple silicon causes problems). This
requires `installing singularity <https://docs.sylabs.io/guides/3.3/user-guide/quick_start.html#quick-installation-steps>`__
(or Apptainer) locally.

**Without root permissions**, ``singularity build x.sif x.def`` does not work. Depending on the cluster, the image can
be built with the *build_image_sandbox.sh* script of the same directory (see :ref:`DMSC <cluster_dmsc>`), or a conda
environment can be wrapped into an image with ``cotainr`` (see :ref:`LUMI <cluster_lumi>`).

Running in a container
~~~~~~~~~~~~~~~~~~~~~~

By default only *$HOME* and */tmp* are visible inside the container, so the directories of the data and of the
``mcstas_gisans`` code have to be bound with `\--bind <https://docs.sylabs.io/guides/3.3/user-guide/bind_paths_and_mounts.html#user-defined-bind-paths>`__:

.. code-block:: bash

   singularity exec \
     --bind /path/to/mcstas_gisans/src \
     --bind /path/to/mcstas_dir \
     /path/to/bornagain_v23.0_scipp_apptainer.sif \
     env PYTHONPATH=/path/to/mcstas_gisans/src \
     python -m mcstas_gisans.run /path/to/mcstas_dir/test_events.mcpl.gz

Running McStas on a cluster
---------------------------

McStas jobs are run with MPI: compile the instrument with the ``--mpi`` flag, then run the compiled *.out* file with
``mpirun`` (or ``srun``) in a batch job. The examples use the D22 (ILL) model of the repository
(``resources/mcstas_models/ILL_D22.instr``) with the settings of the measurement of silica nanoparticles in the
mcstas_gisans paper (:doc:`cite`; the measured data and the McStas output of the paper are in ``data/paper``, see
``examples/paper/README.md``). Compilation (where McStas is installed):

.. code-block:: bash

   mcrun -c --mpi=4 ILL_D22.instr -n1e6 -dtest

There is no need to actually run this simulation: it can be stopped (*Ctrl + C*) as soon as the input parameters of the
instrument are prompted. A batch file (e.g. *mpirun.batch*, submitted with ``sbatch mpirun.batch``):

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=d22_mcstas
   #SBATCH --output=slurmOutput/d22_1e9.slurm.out
   #SBATCH --error=slurmOutput/d22_1e9.slurm.err
   #SBATCH --partition=<partition>
   #SBATCH --nodes=1
   #SBATCH --time=02:00:00
   #SBATCH --exclusive

   # load McStas and MPI here if the cluster provides them as modules (see the notes of the cluster below)

   mpirun ILL_D22.out -d d22_1e9 lambda=6.0 D22_collimation=17.6 -n1e9

(``-d`` names the output directory, ``-n`` the number of simulated source neutrons; ``lambda`` [Å] and
``D22_collimation`` [m] are parameters of this instrument model. These are the settings of the McStas simulation of the
paper.) It is a good habit to keep the commands used in the batch file (commented out) for later resubmission.

Notes:

- Do not use dots in the names of the output folders of MPI runs, as it causes problems when merging the MCPL files.
- If the merging / compression of the MCPL files fails, there might be several *.mcpl* files in the run folder. It is
  safer to repeat the simulation.
- Merging and compressing the MCPL files can take longer than the simulation itself, and more nodes do not help with
  it (while they stay allocated). Use one node for such simulations.

Simulations, fits and plots in batch jobs
-----------------------------------------

The submission script runs the package in the container (or the conda environment):

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=bornagain
   #SBATCH --output=slurmOutput/bornagain.out
   #SBATCH --error=slurmOutput/bornagain.err
   #SBATCH --partition=<partition>
   #SBATCH --nodes=1
   #SBATCH --ntasks-per-node=1
   #SBATCH --exclusive

   IMAGE="/path/to/bornagain_v23.0_scipp_apptainer.sif"
   REPO="/path/to/mcstas_gisans"                     # checkout of the repository
   CODE="${REPO}/src"
   OUTPUT_BASE="/path/to/bornagain_output"
   # McStas output of the paper, included in the repository (or the output directory
   # of the McStas job above, with its own intensity factor)
   MCPL_FILE_PATH="${REPO}/data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz"
   INTENSITY_FACTOR=0.2107                           # from the direct beam measurement 073162.nxs
   OUTPUT_FILE_PATH="${OUTPUT_BASE}/d22_silica_100nm_air_alpha0p24"

   singularity exec --bind $REPO --bind $OUTPUT_BASE \
     $IMAGE env PYTHONPATH=$CODE python -m mcstas_gisans.run \
     $MCPL_FILE_PATH --instrument d22 --wavelength_selected 6.0 \
     --intensity_factor $INTENSITY_FACTOR \
     --model silica_100nm_air \
     --sample_arguments "radius=51;interferenceRange=5;latticeParameter=114" \
     --sample_size_y 0.06 --sample_size_x 0.08 --allow_sample_miss \
     --alpha 0.24 --sample_orientation 2 \
     --instrument_detector_centre_offset 0.290838 -0.016061 \
     --specular specular_simulation --sampling standard \
     --parallel_processes 112 --bornagain_number_of_threads 4 \
     --savename $OUTPUT_FILE_PATH

This is the simulation of ``examples/paper/run_d22_sim.sh`` (see ``examples/paper/README.md`` for the intensity factor
and the detector offset), with the ``standard`` sampling preset. Fits (``python -m mcstas_gisans.fit ...``) and plots
(``python -m mcstas_gisans.plot ...``) are submitted the same way, e.g. the comparison with the measurement of the
paper (3 hours, ``--experiment_time 10800``):

.. code-block:: bash

   singularity exec --bind $REPO --bind $OUTPUT_BASE \
     $IMAGE env PYTHONPATH=$CODE python -m mcstas_gisans.plot \
     --filename "${OUTPUT_FILE_PATH}.h5" --label "D22 simulation" \
     --nxs "${REPO}/data/paper/d22_measurement/073174.nxs" --nxs_label "D22 measurement" \
     --experiment_time 10800 --background 1.6 --intensity_min 1 --overlay \
     --z_plot_range -0.1 0.3 --y_plot_range -0.3 0.3 --q_min 0.072 --q_max 0.102 \
     --plot_differences 1 --savename "${OUTPUT_FILE_PATH}_vs_measurement" --png

``mg_plot`` takes the instrument configuration (sample orientation, detector offset, incident angle) from the ``.h5``
file and uses it for the measured data as well.

Processes and threads
~~~~~~~~~~~~~~~~~~~~~

``--parallel_processes`` splits the MCPL particles between processes, and ``--bornagain_number_of_threads`` sets the
threads of BornAgain in each of them (default: 1 per process). On nodes with many cores, a few threads per process (2-4)
let the idle cores help the processes that finish last: in fits, 112 processes with 2 or 4 threads each on a node with
112 hardware threads were as fast as the best other settings, or faster (up to about 20 % with a small detector region),
and 256 processes with 4 threads used a 256-thread node fully. Never let BornAgain start its own default number of
threads in every process (as many as the node has): that overloads the node.

Using several nodes for one simulation or fit
---------------------------------------------

``mg_run`` and ``mg_fit`` can process the neutrons of every simulation on several nodes of one job
(``--cluster_nodes``). The process started by the batch script coordinates and runs ``--parallel_processes`` processes
itself; on every other node, ``mg_cluster_worker`` (``python -m mcstas_gisans.cluster``) runs a pool of processes and
connects to it over the network. The neutrons of a simulation are split into chunks (``--chunks_per_process``
per process of all nodes, default 4), which the processes of all nodes pull as they become free (on a single node
the processes take the chunks the same way). Every neutron gets its random numbers from its global index, so the result
is the same as on one node with the same ``--seed``: the same loss, the same fit, and an unfinished fit can be continued
with another number of nodes. If a worker node fails, its chunks are processed by the other nodes. Workers with a
different version of the code are refused.

- The coordinator writes its address and a random key to ``--cluster_address_file`` (a file on a shared file system,
  readable only by you), where the workers find it; it removes the file at the end.
- For a time-of-flight instrument, ``mg_run`` writes the detected events of all nodes into a directory next to the
  output file (``--savename``), which must therefore be on a shared file system too (it is removed at the end).
- The workers stop when the coordinator ends.

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=fit4nodes
   #SBATCH --partition=<partition>
   #SBATCH --nodes=4
   #SBATCH --ntasks-per-node=1
   #SBATCH --time=24:00:00
   #SBATCH --exclusive

   IMAGE="/path/to/bornagain_v23.0_scipp_apptainer.sif"
   CODE="/path/to/mcstas_gisans/src"
   DATA="/path/to/data"
   ADDR="$HOME/.mcstas_gisans_cluster/address_${SLURM_JOB_ID}.json"   # any directory on a shared file system
   RUN="singularity exec --bind $CODE --bind $DATA $IMAGE env PYTHONPATH=$CODE"
   P=112                                                             # processes per node (hardware threads of a node)

   # one worker on every node except this one
   srun --relative=1 --nodes=$((SLURM_NNODES-1)) --ntasks=$((SLURM_NNODES-1)) --ntasks-per-node=1 \
     $RUN python -m mcstas_gisans.cluster --address_file $ADDR --processes $P &

   $RUN python -m mcstas_gisans.fit ... --parallel_processes $P --bornagain_number_of_threads 4 \
     --cluster_nodes $SLURM_NNODES --cluster_address_file $ADDR
   wait

How far it scales
~~~~~~~~~~~~~~~~~

With Differential Evolution, ``mg_fit --de_parallel`` simulates all members of a generation together (one pool of
chunks for the whole generation), so that the nodes do not wait at the end of every evaluation. Measured on LUMI
(6-parameter microgel fit, 18 members, 82x33 directions, the same first generation in both modes):

=====  ==============  ===================
nodes  default DE      ``--de_parallel``
=====  ==============  ===================
1      1108 s          1094 s
4      352 s (3.1x)    329 s (3.4x)
16     145 s (7.6x)    95 s (11.7x)
32     170 s (6.5x)    53 s (20.8x)
64     162 s (6.8x)    33 s (33.4x)
=====  ==============  ===================

One evaluation at a time stops gaining beyond about 16 nodes (there are not enough neutrons per evaluation to keep
more processes busy, and every evaluation waits for its slowest chunk); a whole generation still scales on 64 nodes
(52 % efficiency). As a rule, use at most about 3-4 nodes per simulated point of a generation, and ``--de_parallel``
beyond 16 nodes. On DMSC *quark* nodes (one evaluation of the same model, 110.9 s on one node): 2 nodes 1.4-1.5x,
4 nodes 3.4x, 8 nodes 6.5x faster (4 chunks per process, the default; 2 chunks per process: 6.0x, 8: no further gain).
Starting a job on many nodes (loading the data, connecting the workers) took about 1-1.5 min on 64 nodes, which
matters only for short jobs.

``--de_parallel`` updates the population once per generation (scipy's "deferred" updating) instead of after every
member, so its trial points, and the fit, differ from a fit without it; the losses of the same points are identical.

Fits longer than the time limit
-------------------------------

Fits continue in their ``--output_dir`` automatically (see :doc:`fitting_guide`, section 5.3 "Batch jobs that continue themselves").
``examples/slurm/chain_fit.sh`` is a batch script that submits its own successor, so that a fit runs as a chain of jobs
until it is done.

.. _cluster_dmsc:

Notes for the ESS DMSC cluster
------------------------------

- **McStas** is installed as a module. On *quark* nodes (after *ssh quarkcompile*):
  ``module load mcstas/3.4 gcc/10.2.0 openmpi/4.0_gcc1020`` (``module avail mcstas`` lists the versions). Load it in the
  McStas batch file too. Compile on the *compile* node for jobs on the *short* or *newlong* partitions, and on
  *quarkcompile* for the *quark* partition.
- **Partitions** (``sinfo``): *short* 4 hours, *newlong* 7 days, *quark* 1 day. Cores per node: *newlong* 28, *quark* 56
  (112 hardware threads).
- **Containers**: the login nodes have an old singularity without ``--fakeroot``; build images without root with
  *build_image_sandbox.sh*:

  .. code-block:: bash

     resources/apptainer/build_image_sandbox.sh \
       resources/apptainer/bornagain_v23.0_scipp_apptainer.def /path/to/bornagain_v23.0_scipp_apptainer.sif

  The script pulls the base image of the definition file (*python:3.11*) by its *linux/amd64* digest into a writable
  sandbox directory (the old singularity version cannot read the multi-architecture index of the image), runs the
  ``%post`` section of the definition file in it, writes the installed package versions to a *_pip_freeze.txt* file
  next to the image, runs the ``%test`` section, and finally converts the sandbox into the *.sif* image. Only the
  ``%post`` and ``%test`` sections of the definition file are used.
- Add ``--unsquash`` to ``singularity exec`` on the *quark* nodes, where mounting the image with FUSE (*squashfuse*)
  fails; the image is then extracted into a temporary sandbox directory instead.
- Bind the group data directories (e.g. *groupdata*) explicitly: they are not visible in the container by default.

.. _cluster_lumi:

Notes for LUMI
--------------

- **Nodes**: a LUMI-C node has 128 cores with 2 hardware threads each (``nproc`` = 256 inside a job) and about 224 GB
  of usable memory (``--mem=224G`` for a full node). Partitions: ``standard`` (whole nodes), ``small`` (parts of a node,
  a few nodes) and ``debug`` (short tests); check the current limits with ``sinfo`` and the LUMI documentation. Give
  the account with ``#SBATCH --account=<project>``.
- **Full-node jobs**: ``--nodes=N --ntasks-per-node=1 --cpus-per-task=128 --mem=224G``. With the Slurm version of LUMI,
  ``srun`` does not inherit ``--cpus-per-task`` from ``sbatch``: give it to every job step (also to the ``srun`` of the
  workers in the multi-node script above), and use ``--processes 256`` / ``--parallel_processes 256`` with
  ``--bornagain_number_of_threads 4``.
- **Memory**: the ``/tmp`` of a compute node is in memory and counts against the job's memory; keep large files (e.g.
  TOF event output) on the scratch file system.
- **Storage**: code and inputs on the project file system (``/project/<project>``, which has a small quota on the
  number of files: no conda environments with many files there), outputs on ``/scratch/<project>``.
- **Containers**: singularity is available without a module, and ``--unsquash`` is not needed. Bind the full project
  paths (``--bind /project/<project>,/scratch/<project>``); binding ``/project`` or ``/scratch`` alone does not work.
  Images cannot be built on LUMI with the definition files (no root): build the image elsewhere and copy it, or wrap a
  conda environment into an image with ``cotainr`` (``module load CrayEnv cotainr``).
- **McStas** is not installed. A working route: generate the C code of the instrument where McStas is installed
  (``mcrun -c`` leaves ``<instrument>.c``), copy it with its data files and the ``libmcpl`` library and header of that
  McStas installation, and compile it on a login node with the Cray compiler wrapper, e.g.
  ``cc -O2 -std=c99 -DUSE_MPI -o instr.out instr.c -Imcpl/include -Lmcpl/lib -Wl,-rpath,$PWD/mcpl/lib -lmcpl -lm``;
  run it with ``srun --ntasks-per-node=128 --cpus-per-task=1``. The per-rank MCPL files are merged at the end as on
  other clusters.
- **Speed**: one evaluation of the microgel model (D22 high resolution, 82x33 outgoing directions) took 49 s on one
  node, about 2.4 times faster than on a DMSC *quark* node; multi-node TCP between compute nodes works.
