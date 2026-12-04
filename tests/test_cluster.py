"""
Processing on several nodes (cluster.py, --cluster_nodes): a coordinator and real mg_cluster_worker processes on
this machine, connected over TCP (localhost). The results must equal the single-process run with the same seed
(every neutron is seeded by its global index), also when a worker fails during the run.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from test_run import COMMON_ARGV, _prepare_run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def localhost(monkeypatch):
    monkeypatch.setenv('MCSTAS_GISANS_CLUSTER_HOST', '127.0.0.1')


def _start_worker(address_file, processes, code=None):
    """mg_cluster_worker as a subprocess; code: Python run before the worker (e.g. a patch)."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''),
               TMPDIR=os.path.dirname(os.path.abspath(address_file)))  # the worker's node-local files in the test's folder
                                                                       # (a killed worker cannot remove them itself)
    prelude = ((code or '') + "\nfrom mcstas_gisans.cluster import run_worker\n"
               "from mcstas_gisans.logs import setup_logging\nsetup_logging()\n")  # as mg_cluster_worker does
    script = prelude + f"run_worker({address_file!r}, {processes}, 60)\n"
    return subprocess.Popen([sys.executable, '-c', script], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)


def _finish(worker, timeout=60):
    """The worker's output and exit code; its process group (incl. orphaned pool processes) is killed afterwards."""
    import signal
    try:
        worker.wait(timeout=timeout)
    finally:
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    out = worker.stdout.read() if worker.stdout else ''
    return out, worker.returncode


def _particles_and_params(n=301):
    particles, params = _prepare_run(COMMON_ARGV + ["-i", "d22", "--wavelength_selected", "6.0"])
    return particles[:n], params


def test_two_nodes_reproduce_the_single_process_run(tmp_path, localhost):
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    particles, params = _particles_and_params()
    sequential = process_particles(particles, params)
    address = str(tmp_path / 'address.json')
    worker = _start_worker(address, 2)
    try:
        coordinator = cluster.start_coordinator(2, address, local_processes=2, timeout=60)
        assert len(coordinator.nodes) == 2 and coordinator.total_processes == 4
        distributed = process_particles_parallelly(particles, params, process_number=2)
        assert all(n.done > 0 for n in coordinator.nodes), "both nodes must have processed chunks"
        # a second simulation with the same connection
        again = process_particles_parallelly(particles, params, process_number=2)
    finally:
        cluster.stop_coordinator()
        out, code = _finish(worker)
    assert sequential['pixelHist'].sum() > 0
    for result in (distributed, again):
        np.testing.assert_allclose(result['pixelHist'], sequential['pixelHist'], rtol=1e-12, atol=0)
        np.testing.assert_allclose(result['pixelHistWeightsSquared'], sequential['pixelHistWeightsSquared'], rtol=1e-12, atol=0)
        assert result['directions'] == sequential['directions']
    assert code == 0, out
    assert not os.path.exists(address), "the address file (with the key) is removed at the end"


def test_two_nodes_reproduce_a_batch_of_parameter_sets(tmp_path, localhost):
    """process_batch_parallelly on two nodes (mg_fit --de_parallel): every parameter set gets its single-process result."""
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_batch_parallelly, process_particles
    particles, params = _particles_and_params()
    _, params_b = _prepare_run([a.replace("radius=51", "radius=40") for a in COMMON_ARGV] + ["-i", "d22", "--wavelength_selected", "6.0"])
    address = str(tmp_path / 'address.json')
    worker = _start_worker(address, 2)
    try:
        coordinator = cluster.start_coordinator(2, address, local_processes=2, timeout=60)
        batch = process_batch_parallelly(particles, [params, params_b], process_number=2)
        assert all(n.done > 0 for n in coordinator.nodes), "both nodes must have processed chunks"
    finally:
        cluster.stop_coordinator()
        out, code = _finish(worker)
    for result, p in zip(batch, [params, params_b]):
        sequential = process_particles(particles, p)
        np.testing.assert_allclose(result['pixelHist'], sequential['pixelHist'], rtol=1e-12, atol=0)
        np.testing.assert_allclose(result['pixelHistWeightsSquared'], sequential['pixelHistWeightsSquared'], rtol=1e-12, atol=0)
    assert not np.allclose(batch[0]['pixelHist'], batch[1]['pixelHist'])
    assert code == 0, out


def test_a_failing_worker_node_is_replaced_by_the_others(tmp_path, localhost):
    """The worker process dies (os._exit) at its third chunk: its unfinished chunks are processed by the coordinator."""
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    particles, params = _particles_and_params()
    sequential = process_particles(particles, params)
    address = str(tmp_path / 'address.json')
    patch = ("import os, mcstas_gisans.cluster as c\n"
             "_orig = c.ProcessPoolExecutor.submit\n"
             "_n = [0]\n"
             "def submit(self, fn, *a, **k):\n"
             "    _n[0] += 1\n"
             "    if _n[0] == 3:\n"
             "        os._exit(3)\n"
             "    return _orig(self, fn, *a, **k)\n"
             "c.ProcessPoolExecutor.submit = submit\n")
    worker = _start_worker(address, 2, patch)
    try:
        cluster.start_coordinator(2, address, local_processes=2, timeout=60)
        distributed = process_particles_parallelly(particles, params, process_number=2)
    finally:
        cluster.stop_coordinator()
        _finish(worker)
    np.testing.assert_allclose(distributed['pixelHist'], sequential['pixelHist'], rtol=1e-12, atol=0)


def test_a_chunk_error_on_a_worker_is_raised(tmp_path, localhost):
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_particles_parallelly
    particles, params = _particles_and_params(60)
    address = str(tmp_path / 'address.json')
    patch = ("import multiprocessing; multiprocessing.set_start_method('fork', force=True)\n"  # the patch reaches the pool
             "import mcstas_gisans.run as r\n"
             "def process_particles(*a, **k):\n"
             "    raise ValueError('broken chunk')\n"
             "r.process_particles = process_particles\n")
    worker = _start_worker(address, 1, patch)
    try:
        cluster.start_coordinator(2, address, local_processes=0, timeout=60)  # all chunks on the worker
        with pytest.raises(RuntimeError, match='broken chunk'):
            process_particles_parallelly(particles, params, process_number=1)
    finally:
        cluster.stop_coordinator()
        _finish(worker)


def test_a_worker_waits_for_a_new_coordinator_when_the_address_file_is_stale(tmp_path, localhost):
    """An address file left by an earlier (killed) run names a closed port and another key: the worker must keep
    waiting until this run's coordinator writes its address, not stop with ConnectionRefusedError (review E-02)."""
    import json
    import socket
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    with socket.socket() as s:  # a port that nobody listens on
        s.bind(('127.0.0.1', 0))
        closed_port = s.getsockname()[1]
    address = str(tmp_path / 'address.json')
    with open(address, 'w') as f:
        json.dump({'host': '127.0.0.1', 'port': closed_port, 'authkey': '00' * 32, 'pid': 1, 'created': 0}, f)
    particles, params = _particles_and_params(60)
    worker = _start_worker(address, 1)
    try:
        time.sleep(3)  # the worker has found the stale file and is retrying
        assert worker.poll() is None, "the worker must not stop on a stale address file"
        cluster.start_coordinator(2, address, local_processes=1, timeout=60)
        distributed = process_particles_parallelly(particles, params, process_number=1)
    finally:
        cluster.stop_coordinator()
        out, code = _finish(worker)
    np.testing.assert_allclose(distributed['pixelHist'], process_particles(particles, params)['pixelHist'], rtol=1e-12, atol=0)
    assert code == 0, out
    assert "not reachable" in out


def test_a_worker_gives_up_after_its_wait_timeout_on_a_stale_address_file(tmp_path):
    import json
    import socket
    from mcstas_gisans.cluster import run_worker
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        closed_port = s.getsockname()[1]
    address = str(tmp_path / 'address.json')
    with open(address, 'w') as f:
        json.dump({'host': '127.0.0.1', 'port': closed_port, 'authkey': '00' * 32}, f)
    t0 = time.time()
    with pytest.raises(RuntimeError, match='no reachable coordinator'):
        run_worker(address, 1, wait_timeout=2)
    assert time.time() - t0 < 30


def test_tof_histograms_on_two_nodes_reproduce_the_single_process_run(tmp_path, localhost):
    """TOF histogram mode (mg_fit --wavelength_slice: params['tof_bin_edges']) through two nodes equals one process; the
    sparse network packing of the (pixel, TOF bin) histograms is used on the way (review cross-check of E-03/E-08)."""
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    particles, params = _particles_and_params()
    params['instrument'].is_tof_instrument = True             # the d22 test setup treated as a TOF instrument
    params['tof_bin_edges'] = np.linspace(0.0, 0.2, 41)       # 40 bins over 0-200 ms: every hit lands in a bin
    sequential = process_particles(particles, params)
    assert sequential['tofHist'] is not None and sequential['tofHist'].sum() > 0
    assert np.count_nonzero(sequential['tofHist']) < sequential['tofHist'].size // 3, "the sparse packing must be used"
    address = str(tmp_path / 'address.json')
    worker = _start_worker(address, 2)
    try:
        coordinator = cluster.start_coordinator(2, address, local_processes=2, timeout=60)
        distributed = process_particles_parallelly(particles, params, process_number=2)
        assert all(n.done > 0 for n in coordinator.nodes), "both nodes must have processed chunks"
    finally:
        cluster.stop_coordinator()
        out, code = _finish(worker)
    np.testing.assert_allclose(distributed['tofHist'], sequential['tofHist'], rtol=1e-12, atol=0)
    np.testing.assert_allclose(distributed['tofHistWeightsSquared'], sequential['tofHistWeightsSquared'], rtol=1e-12, atol=0)
    assert distributed['temp_h5_paths'] == []
    assert code == 0, out


@pytest.mark.parametrize("array", [
    np.zeros((40, 50)),                                              # all zero: sparse, nothing stored
    np.where(np.arange(4000).reshape(80, 50) % 7 == 0, 1.5, 0.0),    # 1/7 non-zero: sparse
    np.arange(1.0, 4001.0).reshape(80, 50),                          # dense: sent as it is
    np.arange(12.0).reshape(3, 4),                                   # small: sent as it is
    np.where(np.arange(3000) % 5 == 0, 2.5, 0.0).astype(np.float32),  # float32 keeps its dtype
    np.arange(5000, dtype=np.int64),                                 # integers: sent as they are
])
def test_network_packing_round_trip_is_exact(array):
    """cluster._pack/_unpack (results sent from the worker nodes): exact for every array kind, nested in dicts, and the
    sparse form is used only for float arrays with few non-zero values (review E-08)."""
    from mcstas_gisans.cluster import _pack, _unpack
    value = {'hist': array, 'nested': {'same': array}, 'count': 3, 'none': None}
    packed = _pack(value)
    sparse = array.dtype.kind == 'f' and array.size >= 1024 and np.count_nonzero(array) < array.size // 3
    assert isinstance(packed['hist'], tuple) == sparse
    unpacked = _unpack(packed)
    for got in (unpacked['hist'], unpacked['nested']['same']):
        assert got.dtype == array.dtype and got.shape == array.shape
        np.testing.assert_array_equal(got, array)
    assert unpacked['count'] == 3 and unpacked['none'] is None


def test_missing_workers_time_out(tmp_path, localhost):
    from mcstas_gisans import cluster
    t0 = time.time()
    with pytest.raises(RuntimeError, match='0 of 1 worker'):
        cluster.start_coordinator(2, str(tmp_path / 'address.json'), local_processes=1, timeout=2)
    assert time.time() - t0 < 30
    cluster.stop_coordinator()


def test_cluster_options():
    from mcstas_gisans.run_cli import create_argparser, parse_args
    parser = create_argparser()
    argv = sys.argv
    try:
        sys.argv = ["run", "x.mcpl", "-i", "d22", "--wavelength_selected", "6", "--cluster_nodes", "3",
                    "--cluster_address_file", "/tmp/a.json"]
        args = parse_args(parser)
        assert args.cluster_nodes == 3 and args.cluster_address_file == "/tmp/a.json"
        sys.argv = ["run", "x.mcpl", "-i", "d22", "--wavelength_selected", "6", "--cluster_nodes", "2", "--no_parallel"]
        with pytest.raises(SystemExit):
            parse_args(parser)
    finally:
        sys.argv = argv


def _events_of(result):
    import h5py
    columns = {k: [] for k in ('detector_id', 'tof', 'weight')}
    paths = result['temp_h5_paths'] if 'temp_h5_paths' in result else [result['temp_h5_path']]  # simulation or chunk result
    for path in paths:
        with h5py.File(path, 'r') as f:
            if 'detector_id' in f:
                for k in columns:
                    columns[k].append(f[k][()])
    events = np.stack([np.concatenate(columns[k]) for k in columns], axis=1)
    return events[np.lexsort(events.T[::-1])]


def test_tof_events_on_two_nodes_reproduce_the_single_process_run(tmp_path, localhost):
    """TOF event output (mg_run of a TOF instrument) on several nodes (review C-02/E-05b): every process writes its
    event chunks into the event directory of the run (next to the output, on the shared filesystem), and the events
    equal those of one process."""
    from mcstas_gisans import cluster
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    particles, params = _particles_and_params()
    params['instrument'].is_tof_instrument = True             # the d22 test setup treated as a TOF instrument
    params['event_dir'] = str(tmp_path / 'single')
    os.makedirs(params['event_dir'])
    sequential = _events_of(process_particles(particles, params))
    assert len(sequential) > 0
    params['event_dir'] = str(tmp_path / 'events')
    os.makedirs(params['event_dir'])
    address = str(tmp_path / 'address.json')
    worker = _start_worker(address, 2)
    try:
        coordinator = cluster.start_coordinator(2, address, local_processes=2, timeout=60)
        result = process_particles_parallelly(particles, params, process_number=2)
        assert all(n.done > 0 for n in coordinator.nodes), "both nodes must have processed chunks"
    finally:
        cluster.stop_coordinator()
        out, code = _finish(worker)
    assert all(os.path.dirname(p) == params['event_dir'] for p in result['temp_h5_paths'])
    np.testing.assert_array_equal(_events_of(result), sequential)
    assert code == 0, out


def test_tof_event_output_is_allowed_on_several_nodes(capsys):
    """Since C-02 the parser accepts TOF event output with --cluster_nodes (it was refused before, review E-05a)."""
    from mcstas_gisans.run_cli import create_argparser, parse_args
    tof = ["x.mcpl", "-i", "csns_vsans", "--no_mcpl_filtering", "--no_t0_correction"]
    argv = sys.argv
    try:
        sys.argv = ["run"] + tof + ["--cluster_nodes", "2"]
        assert parse_args(create_argparser()).cluster_nodes == 2
    finally:
        sys.argv = argv


def test_a_missing_event_directory_is_reported():
    """A node that does not see the event directory (output not on a shared filesystem) stops with a clear error."""
    from mcstas_gisans.run import process_particles
    particles, params = _particles_and_params(5)
    params['instrument'].is_tof_instrument = True
    params['event_dir'] = '/nonexistent/event_dir'
    with pytest.raises(FileNotFoundError, match='shared by all nodes'):
        process_particles(particles, params)


def test_cluster_options_do_not_change_the_fit_settings():
    from mcstas_gisans.fit_restart import NON_RESULT_OPTIONS
    assert {'cluster_nodes', 'cluster_address_file', 'cluster_timeout'} <= NON_RESULT_OPTIONS


def test_chunk_progress_prints_every_tenth_only_for_long_simulations(capsys):
    """cluster.ChunkProgress (review E-07): the parent reports the chunks at every 10 %, but only after min_seconds."""
    from mcstas_gisans.cluster import ChunkProgress
    now = [0.0]
    progress = ChunkProgress(40, min_seconds=10.0)
    progress._time = lambda: now[0]
    progress.t0 = 0.0
    for k in range(40):
        now[0] = 1.0 * (k + 1)  # 1 s per chunk: the first steps (4 s, 8 s) are below min_seconds
        progress.chunk_done()
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split()[2] for line in lines] == [f"{n}/40" for n in (12, 16, 20, 24, 28, 32, 36, 40)]
    assert lines[-1].startswith("Chunks done: 40/40 (100%), elapsed 40 s, ETA 0 s")
    quick = ChunkProgress(5)
    for _ in range(5):
        quick.chunk_done()
    assert capsys.readouterr().out == ""


def test_only_a_single_process_run_prints_the_particle_counter(capfd):
    """The particle counter of process_particles is printed by a single-process run, not by the parallel workers."""
    from mcstas_gisans.run import process_particles_parallelly, simulate_in_this_process
    particles, params = _particles_and_params(401)
    simulate_in_this_process(particles, params)
    assert "       200/401" in capfd.readouterr().out
    process_particles_parallelly(particles, params, process_number=3)
    import re
    assert not re.search(r"^ +\d+/\d+$", capfd.readouterr().out, re.M), "parallel workers must not print particle counters"


def test_a_worker_runs_only_the_task_function():
    """Review E-09: a worker refuses any function but the chunk task, whatever name arrives over the network."""
    from mcstas_gisans.cluster import _resolve, TASK_FUNCTIONS
    from mcstas_gisans.run import _process_member_chunk
    from mcstas_gisans.cluster import _function_name
    assert _function_name(_process_member_chunk) in TASK_FUNCTIONS
    assert _resolve(_function_name(_process_member_chunk)) is _process_member_chunk
    for name in ('mcstas_gisans.input_output:load_scipp_file', 'os:system', 'mcstas_gisans.run:main'):
        with pytest.raises(ValueError, match='refusing'):
            _resolve(name)


def test_a_worker_with_another_code_version_is_refused(tmp_path, localhost):
    """Review E-09: the coordinator refuses a worker node whose code version differs (results could differ)."""
    from mcstas_gisans import cluster
    address = str(tmp_path / 'address.json')
    worker = _start_worker(address, 1, code="import mcstas_gisans.cluster as c; c._CODE_VERSION = 'another version'")
    try:
        with pytest.raises(RuntimeError, match='another code version'):
            cluster.start_coordinator(2, address, local_processes=1, timeout=60)
    finally:
        cluster.stop_coordinator()
        _finish(worker)
