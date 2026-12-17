"""
Utility module for detecting hardware and system resources.
"""

import os
import sys
import subprocess
import multiprocessing

def _macos_performance_cores():
    """Physical performance cores on macOS (hw.perflevel0.physicalcpu: Apple silicon has performance and efficiency
    cores, and long parallel runs on the efficiency cores slow every process down); all physical cores where the
    machine has one kind only (hw.physicalcpu, e.g. Intel Macs)."""
    for key in ('hw.perflevel0.physicalcpu', 'hw.physicalcpu'):
        try:
            return int(subprocess.check_output(['sysctl', '-n', key], stderr=subprocess.DEVNULL).strip())
        except Exception:
            continue
    raise RuntimeError("sysctl gave no core count")


def get_available_cores():
    """
    Intelligently determines the number of available physical cores,
    respecting SLURM allocations and ignoring hyperthreads when possible.
    On macOS only the performance cores are counted (review E-01).
    """
    # 1. Check SLURM allocation first
    if "SLURM_CPUS_PER_TASK" in os.environ:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    
    # 2. Check cgroups/OS affinity (returns logical cores allowed for this process)
    allowed_logical_cores = None
    if hasattr(os, 'sched_getaffinity'):
        allowed_logical_cores = len(os.sched_getaffinity(0))

    # 3. Try to determine physical cores
    physical_cores = None
    try:
        if sys.platform == 'darwin':
            physical_cores = _macos_performance_cores()
        elif sys.platform == 'linux':
            core_info = set()
            with open('/proc/cpuinfo', 'r') as f:
                phys_id = None
                for line in f:
                    if line.startswith('physical id'):
                        phys_id = line.split(':')[1].strip()
                    elif line.startswith('core id'):
                        core_id = line.split(':')[1].strip()
                        if phys_id is not None:
                            core_info.add((phys_id, core_id))
            if core_info:
                physical_cores = len(core_info)
    except Exception:
        pass

    # Reconcile affinity and physical cores
    if physical_cores is not None:
        total_logical = multiprocessing.cpu_count()
        if allowed_logical_cores is not None and allowed_logical_cores < total_logical:
            # We are restricted by cgroups. If the system has SMT (logical > physical), assume affinity is also logical.
            if total_logical > physical_cores:
                return max(1, allowed_logical_cores // 2)
            return allowed_logical_cores
        return physical_cores
    
    # Fallback if detection fails
    if allowed_logical_cores:
        return max(1, allowed_logical_cores // 2) # Assume hyperthreading is active on HPC
    return max(1, multiprocessing.cpu_count() // 2)


def default_process_count():
    """The default number of parallel processes (--parallel_processes, mg_cluster_worker --processes): one less than
    get_available_cores(), leaving one core to the main process."""
    return max(1, get_available_cores() - 1)


def pool_context():
    """The multiprocessing context of every process pool: 'forkserver' where the default is 'fork' (Linux before
    Python 3.14), the default elsewhere ('spawn' on macOS, 'forkserver' on Linux from Python 3.14). A forked pool
    process inherits every open socket of its parent: a cluster worker's pool kept the connection to the coordinator
    open after the worker had died (the coordinator then waited for it forever), and the coordinator's own pool kept
    the connections to the workers open."""
    if multiprocessing.get_context().get_start_method() == 'fork' and 'forkserver' in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context('forkserver')
    return multiprocessing.get_context()
