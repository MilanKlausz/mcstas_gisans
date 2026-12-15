.. _fit-optimisers:

====================================
Fitting: optimisers and continuation
====================================

Part of the :doc:`fitting_guide`.

Each ``--fit`` gives a parameter name followed by the initial value
(``--fit radius 51``), the bounds (``--fit radius 40 60``, starting from the
midpoint) or both (``--fit radius 51 40 60``). The initial value must be within
the bounds.

Optimizer (``--optimizer``):

- ``nelder-mead`` (default): local, derivative-free simplex search. Good for a
  few parameters and a reasonable starting point.
- ``powell``: local, searches along one direction at a time; can be more robust
  when parameters are weakly coupled.
- ``differential-evolution``: global search within the bounds (all parameters
  need bounds). It needs many evaluations: every generation is ``--popsize``
  × (number of parameters) simulations.

Nelder-Mead and Powell work in scaled parameters (each parameter divided by its
bound range, or by its initial value if unbounded), so parameters of very
different magnitude are handled alike. They stop when the parameters change by
less than ``--xatol`` (relative to the scale, default 1%) and the loss by less than
``--fatol`` (absolute, default 0.05), or after ``--max_evals`` evaluations
(default 10, respected by all optimizers). Differential Evolution has no
parameter criterion: it stops when the spread (standard deviation) of the losses
of its population is below ``--fatol``, or when ``--max_evals`` is used up, so
``--xatol`` has no effect there. ``--fit_integer name`` keeps a parameter
integer (e.g. a number of layers).

.. _fit-polish:

Global search, then local refinement (``--polish``)
---------------------------------------------------

For a fit whose loss may have several minima, the recommended procedure is a
global search followed by a local refinement of its best point:

1. ``--optimizer differential-evolution`` with bounds wide enough to contain
   the optimum. Differential Evolution finds the right minimum, but it stops
   when the losses of its population agree within ``--fatol``. Its best point
   can then still be a few standard errors from the bottom of that minimum,
   especially in narrow valleys of correlated parameters: one standard error
   corresponds to a change of the total deviance by 1, i.e. of the loss (per
   pixel) by 1/(number of pixels), far below a useful ``--fatol``.
2. ``--polish nelder-mead`` (or ``powell``) refines the best point of the
   Differential Evolution in the same fit, with the integer parameters fixed at
   their values there. It stops when the parameters change by less than
   ``--polish_xatol`` (relative to the bound ranges, default 0.002) and the loss
   by less than ``--polish_fatol`` (default 0.002), or after
   ``--polish_max_evals`` evaluations (default 100). Its evaluations have
   ``polish`` in the ``phase`` column of ``fit_summary.csv``.
3. The uncertainties of the fitted parameters follow from the curvature of the
   loss at the refined minimum. That point should not lie at a bound: a result
   at a bound is not a minimum; widen the bound and continue.

The local optimisers are derivative-free, because the loss comes from a Monte
Carlo simulation: with a fixed ``--seed`` it is a smooth function of the
parameters on the scale of physical parameter changes, but not on the scale of
the tiny steps of finite-difference gradients (scipy's own polish of a
Differential Evolution uses L-BFGS-B with such gradients and is therefore
switched off). A polish costs some tens of evaluations, typically 15–30% of the
Differential Evolution.

.. _fit-continue:

Continuing a fit, or starting it again (``--overwrite``)
--------------------------------------------------------

An ``--output_dir`` holds one fit. Besides ``fit_summary.csv``, ``mg_fit``
writes ``fit_state.json`` (the settings, the status and one entry per run of the
fit) and ``fit_evaluations.jsonl`` (every evaluation in the order made), after
every evaluation. When ``mg_fit`` starts, it looks at ``--output_dir`` and
prints what it found and decided:

- **no fit there**: a new fit starts;
- **an unfinished fit with the same settings** (stopped by a job time limit,
  ``scancel``, a node failure or an error): it is **continued** automatically.
  The optimiser is started again exactly as before; the evaluations it requests
  in the same order with the same parameters are answered from
  ``fit_evaluations.jsonl`` instead of being simulated, and then the fit goes on
  with new evaluations. The scipy optimisers are deterministic for given losses
  (Differential Evolution with its seeded generator), so the result is the same
  as that of an uninterrupted fit. The simulation itself need not be
  deterministic for this: the stored losses are used. At most the evaluation
  that was running when the fit stopped is lost;
- **a finished fit**, **an unfinished fit with other settings**, or a
  ``fit_summary.csv`` without ``fit_state.json`` (an older ``mg_fit``): ``mg_fit``
  stops with a message listing the reason (and the differing settings), and
  nothing is changed.

Between the runs of one fit, only the budgets (``--max_evals``,
``--polish_max_evals``; a larger budget lets a fit that ran out of evaluations
go on), the parallel options and the plot options may change. File options
(``--nxs``, the MCPL file, ``--model``) are compared by file name, so a fit can
be continued on another machine. The settings are the command line options and
the resolved instrument parameters (so a fit stops if a default of the instrument
geometry changed in the code). Without ``--seed``, the seed of the fit is
used. If the optimiser nevertheless requests another point than the stored one
(e.g. after an update of scipy), ``mg_fit`` prints a warning, discards the
remaining stored evaluations and goes on with simulations from that point.

``--overwrite`` starts the fit from scratch: the three files are removed (the
comparison plots are overwritten as they are made). ``--de_continue`` starts a
new Differential Evolution fit, in another ``--output_dir``, from the population
of an existing fit (e.g. one of an older ``mg_fit``, whose evaluations are
replayed with the update rules of scipy).

.. _fit-batch-continue:

Batch jobs that continue themselves
-----------------------------------

Because a fit continues automatically in its ``--output_dir``, a fit longer than
the time limit of a batch queue runs as a chain of jobs of one script. Each job
submits its successor when it starts, with a dependency that is met only if the
job ends abnormally (time limit, node failure); if the job finishes normally,
the dependency can never be met and slurm removes the successor. A cap on the
number of jobs ends the chain if the fit keeps failing. In a slurm script:

.. code-block:: bash

   #SBATCH --time=24:00:00
   #SBATCH --open-mode=append        # the log of every job of the chain in one file
   SEGMENT=${SEGMENT:-1}; MAX_SEGMENTS=${MAX_SEGMENTS:-5}
   if [ "$SEGMENT" -lt "$MAX_SEGMENTS" ]; then
     SCRIPT=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=//p')
     sbatch --dependency=afternotok:$SLURM_JOB_ID --kill-on-invalid-dep=yes \
            --export=ALL,SEGMENT=$((SEGMENT + 1)) "$SCRIPT"
   fi
   python -m mcstas_gisans.fit ... --output_dir <the same directory in every job>

A complete script is ``examples/slurm/chain_fit.sh`` (``sbatch examples/slurm/chain_fit.sh <MCPL file> <mg_fit
options> --output_dir <dir>``). slurm sends ``SIGTERM`` at the time limit; ``mg_fit`` then records the status
``interrupted`` in ``fit_state.json`` and exits. The successor uses the script
file as it is when the successor is submitted (at the start of the job).

Joint fits of two measurements (``--nxs2``) with shared (``--fit_common``) and
separate (``--fit``/``--fit2``) parameters are described in :doc:`main_workflow`.
