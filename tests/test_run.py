"""
Tests for the run script
"""
import numpy as np
import pytest
import subprocess
import sys
import os
import tempfile
import h5py

def test_run_help():
    """
    Call the run script 
    """
    result = subprocess.run([sys.executable, "-m", "mcstas_gisans.run", "-h"], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.startswith("usage:"), "Unexpected beginning of help text for run"

@pytest.fixture
def temp_savename():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield os.path.join(tmpdir, "test_out")

@pytest.mark.parametrize("run_args", [
    ["--no_parallel"],
    ["--use_polarization", "--no_parallel"],
])
def test_run_simulations(temp_savename, run_args):
    """
    Test running simulation with and without polarization
    """
    argv = [
        sys.executable, "-m", "mcstas_gisans.run",
        "tests/data/d22_1e8/test_events.mcpl.gz",
        "-i", "d22",
        "--wavelength_selected", "6.0",
        "--outgoing_directions", "10",  # small grid: this test is about the output, not the sampling
        "--savename", temp_savename
    ] + run_args
    
    result = subprocess.run(argv, capture_output=True, text=True)
    assert result.returncode == 0, f"Run failed with stderr: {result.stderr}"
    
    h5_path = temp_savename + ".h5"
    assert os.path.exists(h5_path), f"Output file {h5_path} not created"
    
    import scipp as sc
    dataset = sc.io.hdf5.load_hdf5(h5_path)
    
    # Assert main blocks exist
    assert "data" in dataset, "Core DataArray is missing"
    assert "instrument" in dataset, "Instrument metadata block is missing"
    assert "sample" in dataset, "Sample metadata block is missing"
    assert "provenance" in dataset, "Provenance metadata block is missing"
    assert "mcpl" in dataset, "MCPL metadata block is missing (MCPL input was used)"

    # Assert specific fields inside the blocks
    assert "name" in dataset["instrument"]
    assert "detector_centre_offset_x" in dataset["instrument"]
    
    assert "script_content" in dataset["sample"]
    assert "arguments_json" in dataset["sample"]
    
    assert "cli_command" in dataset["provenance"]
    assert "mcstas_gisans_version" in dataset["provenance"]
    
    assert "nparticles" in dataset["mcpl"]

@pytest.mark.parametrize("overrides, expected", [
    (
        ["--analyzer_direction", "0.0", "1.0", "0.0", "--analyzer_efficiency", "0.95", "--analyzer_transmission", "0.4"],
        {"analyzer_direction": [0.0, 1.0, 0.0], "analyzer_efficiency": 0.95, "analyzer_transmission": 0.4}
    ),
    (
        ["--analyzer_direction", "1.0", "0.0", "0.0"],
        {"analyzer_direction": [1.0, 0.0, 0.0], "analyzer_efficiency": 1.0, "analyzer_transmission": 0.5}
    ),
])
def test_analyzer_arguments_parsing(monkeypatch, overrides, expected):
    """
    Verify that custom analyzer arguments are parsed and packaged correctly.
    """
    from mcstas_gisans.run_cli import create_argparser, parse_args
    from mcstas_gisans.parameters import pack_parameters

    parser = create_argparser()
    argv = [
        "tests/data/d22_1e8/test_events.mcpl.gz",
        "-i", "d22",
        "--wavelength_selected", "6.0",
        "--use_polarization",
        "--outgoing_directions", "20",  # explicit grid: pack_parameters is called without particles
    ] + overrides
    
    monkeypatch.setattr("sys.argv", ["run"] + argv)
    args = parse_args(parser)
    params = pack_parameters(args, "neutron")
    
    assert params["analyzer_direction"] == expected["analyzer_direction"]
    assert params["analyzer_efficiency"] == expected["analyzer_efficiency"]
    assert params["analyzer_transmission"] == expected["analyzer_transmission"]

@pytest.mark.parametrize("bad_args", [
    ["--analyzer_transmission", "0.6"], # Invalid transmission (> 0.5)
    ["--analyzer_efficiency", "1.1"], # Invalid efficiency (> 1.0)
    ["--analyzer_direction", "2.0", "0.0", "0.0"], # Invalid Bloch vector length (> 1.0)
    ["--analyzer_direction", "0.0", "0.0"], # Invalid direction vector dimensions
])
def test_analyzer_input_validation(monkeypatch, bad_args):
    """
    Verify that parser.error is raised on invalid analyzer parameters
    """
    from mcstas_gisans.run_cli import create_argparser, parse_args

    parser = create_argparser()
    argv = ["dummy.mcpl", "-i", "d22", "--wavelength_selected", "6.0"] + bad_args
    monkeypatch.setattr("sys.argv", ["run"] + argv)
    
    with pytest.raises(SystemExit):
        parse_args(parser)

def _prepare_run(argv):
    from mcstas_gisans.run_cli import create_argparser, parse_args
    from mcstas_gisans.parameters import pack_parameters
    from mcstas_gisans.input_output import get_particles
    from mcstas_gisans.preconditioning import precondition
    from mcstas_gisans.tof_filtering import get_tof_filtering_limits

    parser = create_argparser()
    prev_argv = sys.argv
    sys.argv = ["run"] + argv
    try:
        args = parse_args(parser)
    finally:
        sys.argv = prev_argv
    tof_limits = get_tof_filtering_limits(args)
    particles, particle_type, _ = get_particles(
        args.filename, args.intensity_factor, tof_limits, args.input_weight_limit, use_polarization=args.use_polarization
    )
    particles = precondition(particles, args)
    return particles, pack_parameters(args, particle_type)


COMMON_ARGV = [
    "tests/data/d22_1e8/test_events.mcpl.gz",
    "--model", "silica_100nm_air",
    "--sample_arguments", "radius=51;interferenceRange=5;latticeParameter=114",
    "--sample_size_y", "0.10", "--sample_size_x", "0.10",
    "--alpha", "0.24", "--outgoing_directions", "8",
    "--allow_sample_miss", "--use_avg_materials",
    "--savename", "unused", "--seed", "12345",
]


@pytest.mark.parametrize("process_number", [3, 7])
def test_parallel_run_is_identical_to_sequential_with_same_seed(process_number):
    """
    With a fixed --seed every particle gets the same random numbers (grid jitter, detector
    smearing) regardless of the chunking, so a parallel run must reproduce the sequential
    run exactly -- a dropped, duplicated or mis-merged chunk cannot hide behind noise.
    The particle count is deliberately not divisible by the process number.
    """
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    particles, params = _prepare_run(COMMON_ARGV + ["-i", "d22", "--wavelength_selected", "6.0"])
    particles = particles[:301]
    sequential = process_particles(particles, params)
    parallel = process_particles_parallelly(particles, params, process_number=process_number)
    assert sequential['pixelHist'].sum() > 0
    np.testing.assert_allclose(parallel['pixelHist'], sequential['pixelHist'], rtol=1e-12, atol=0)
    np.testing.assert_allclose(parallel['pixelHistWeightsSquared'], sequential['pixelHistWeightsSquared'], rtol=1e-12, atol=0)


@pytest.mark.parametrize("process_number,chunks_per_process", [(1, 4), (3, 1), (5, 4)])
def test_batch_of_parameter_sets_is_identical_to_separate_runs(process_number, chunks_per_process):
    """process_batch_parallelly (mg_fit --de_parallel): several parameter sets in one pool of chunks give, for each
    set, exactly its separate sequential result (no chunk lost, duplicated or given the parameters of another set)."""
    from mcstas_gisans.run import process_batch_parallelly, process_particles
    particles, params = _prepare_run(COMMON_ARGV + ["-i", "d22", "--wavelength_selected", "6.0"])
    _, params_b = _prepare_run([a.replace("radius=51", "radius=40") for a in COMMON_ARGV] + ["-i", "d22", "--wavelength_selected", "6.0"])
    particles = particles[:301]
    batch = process_batch_parallelly(particles, [params, params_b, params], process_number, chunks_per_process)
    for result, p in zip(batch, [params, params_b, params]):
        sequential = process_particles(particles, p)
        np.testing.assert_allclose(result['pixelHist'], sequential['pixelHist'], rtol=1e-12, atol=0)
        np.testing.assert_allclose(result['pixelHistWeightsSquared'], sequential['pixelHistWeightsSquared'], rtol=1e-12, atol=0)
    assert not np.allclose(batch[0]['pixelHist'], batch[1]['pixelHist'])     # the two parameter sets differ


def _read_events(paths):
    import h5py
    cols = {c: [] for c in ('detector_id', 'tof', 'weight')}
    for path in paths:
        with h5py.File(path, 'r') as f:
            for c in cols:
                cols[c].append(f[c][:])
        os.remove(path)
    events = np.rec.fromarrays([np.concatenate(cols[c]) for c in cols], names=list(cols))
    return np.sort(events, order=['detector_id', 'tof', 'weight'])


def test_parallel_tof_events_are_identical_to_sequential_with_same_seed():
    """
    TOF: every worker batch must write its own temporary event file (a pool worker may run
    several batches); the merged event list must equal the sequential one exactly. More
    processes than particles exercises empty batches and worker reuse.
    """
    from mcstas_gisans.run import process_particles, process_particles_parallelly
    particles, params = _prepare_run(COMMON_ARGV + ["-i", "skadi", "--no_mcpl_filtering", "--no_t0_correction"])
    particles = particles[:40]
    sequential = process_particles(particles, params)
    parallel = process_particles_parallelly(particles, params, process_number=8)
    paths = parallel['temp_h5_paths']
    assert len(paths) == len(set(paths)), "temporary event files must be unique per batch"
    seq_events = _read_events([sequential['temp_h5_path']])
    par_events = _read_events(paths)
    assert len(seq_events) > 0
    assert len(par_events) == len(seq_events)
    np.testing.assert_array_equal(par_events['detector_id'], seq_events['detector_id'])
    np.testing.assert_array_equal(par_events['tof'], seq_events['tof'])
    np.testing.assert_array_equal(par_events['weight'], seq_events['weight'])


@pytest.mark.parametrize("instrument_argv", [["-i", "d22", "--wavelength_selected", "6.0"],
                                             ["-i", "skadi", "--no_mcpl_filtering", "--no_t0_correction"]])
def test_every_simulation_path_returns_the_same_result_form(instrument_argv):
    """--no_parallel / one process (simulate_in_this_process) and several processes return the same simulation result
    (run._merge_results): the same keys, 'temp_h5_paths' as a list for TOF instruments (review finding E-04)."""
    from mcstas_gisans.run import process_particles_parallelly, simulate_in_this_process
    particles, params = _prepare_run(COMMON_ARGV + instrument_argv)
    particles = particles[:40]
    results = [simulate_in_this_process(particles, params),
               process_particles_parallelly(particles, params, process_number=1),
               process_particles_parallelly(particles, params, process_number=3)]
    keys = set(results[0])
    assert 'temp_h5_path' not in keys
    for result in results:
        assert set(result) == keys
        np.testing.assert_allclose(result['pixelHist'], results[0]['pixelHist'], rtol=1e-12, atol=0)
    if params['instrument'].is_tof_instrument:
        events = [_read_events(result['temp_h5_paths']) for result in results]  # also removes the files
        assert len(events[0]) > 0
        for e in events[1:]:
            np.testing.assert_array_equal(e, events[0])
    else:
        assert 'temp_h5_paths' not in keys


def _run_with_a_failing_worker(tmpdir, failure):
    """mg_run with 3 processes, the worker of the second batch failing ('raise' or 'kill'); the
    patched process_particles reaches the workers through fork. Returns the CompletedProcess."""
    args = ["tests/data/d22_1e8/test_events.mcpl.gz", "-i", "d22", "--wavelength_selected", "6.0",
            "--outgoing_directions", "5", "--savename", os.path.join(tmpdir, "fail"),
            "--parallel_processes", "3", "--seed", "1"]
    code = ("import os, signal, sys, multiprocessing\n"
            "import mcstas_gisans.run as run\n"
            "run.pool_context = lambda: multiprocessing.get_context('fork')  # instead of pool_context()\n"
            "original = run.process_particles\n"
            "def process_particles(particles, params, start_index=0):\n"
            "    if start_index > 0 and start_index < 2 * len(particles):\n"
            "        if %r == 'raise':\n"
            "            raise ValueError('failing worker')\n"
            "        os.kill(os.getpid(), signal.SIGKILL)\n"
            "    return original(particles, params, start_index)\n"
            "run.process_particles = process_particles\n"
            "sys.argv = ['mg_run'] + %r\n"
            "run.main()\n") % (failure, args)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


def test_a_parallel_process_that_raises_stops_the_run():
    """The worker's exception reaches the main process, which stops."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = _run_with_a_failing_worker(tmpdir, 'raise')
    assert result.returncode != 0
    assert "failing worker" in result.stderr


def test_a_killed_parallel_process_stops_the_run():
    """A worker killed e.g. by the OOM killer sends no result: the run must stop instead of waiting
    for it forever (multiprocessing.Pool would wait; the timeout of the subprocess fails the test)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = _run_with_a_failing_worker(tmpdir, 'kill')
    assert result.returncode != 0
    assert "the run is stopped" in result.stderr


def _seeded_pixel_image(tmp_path, name, seed):
    """A small mg_run simulation (paper MCPL file, 5x5 outgoing directions); returns its pixel image."""
    import scipp as sc
    savename = str(tmp_path / name)
    argv = [sys.executable, "-m", "mcstas_gisans.run", "tests/data/d22_1e8/test_events.mcpl.gz", "-i", "d22",
            "--wavelength_selected", "6.0", "--outgoing_directions", "5", "--no_parallel", "--seed", str(seed),
            "--savename", savename]
    result = subprocess.run(argv, capture_output=True, text=True)
    assert result.returncode == 0, f"mg_run failed:\n{result.stderr}"
    return sc.io.hdf5.load_hdf5(savename + ".h5")["data"].values


def test_different_seeds_give_different_monte_carlo_samples(tmp_path):
    """The Monte Carlo sampling (outgoing-direction jitter, resolution smearing) follows --seed."""
    a = _seeded_pixel_image(tmp_path, "a", 1)
    b = _seeded_pixel_image(tmp_path, "b", 2)
    assert a.sum() > 0 and not np.allclose(a, b)
    # (the difference comes from the seed: the same seed again gives the same sample)
    np.testing.assert_array_equal(_seeded_pixel_image(tmp_path, "a_again", 1), a)


if __name__ == "__main__":
    pytest.main([__file__])

def _threads_in_child(params):
    from mcstas_gisans.run import bornagain_threads
    return bornagain_threads(params)


def test_bornagain_threads_default_is_one_in_parallel_processes_only():
    """Review E-01: without --bornagain_number_of_threads, the processes of a parallel run use 1 BornAgain thread,
    the main process (--no_parallel, a single process) BornAgain's default; an explicit value is always used."""
    import multiprocessing
    from mcstas_gisans.run import bornagain_threads, describe_bornagain_threads
    assert bornagain_threads({'bornagain_number_of_threads': None}) is None
    assert bornagain_threads({'bornagain_number_of_threads': 4}) == 4
    with multiprocessing.get_context('spawn').Pool(1) as pool:
        assert pool.apply(_threads_in_child, ({'bornagain_number_of_threads': None},)) == 1
        assert pool.apply(_threads_in_child, ({'bornagain_number_of_threads': 3},)) == 3
    assert "1 (default with parallel processes" in describe_bornagain_threads({'bornagain_number_of_threads': None}, 8)
    assert "BornAgain's default" in describe_bornagain_threads({'bornagain_number_of_threads': None}, 1)
    assert "4 (--bornagain_number_of_threads)" in describe_bornagain_threads({'bornagain_number_of_threads': 4}, 8)


def test_default_process_count_leaves_one_core(monkeypatch):
    from mcstas_gisans import hardware
    monkeypatch.setattr(hardware, 'get_available_cores', lambda: 10)
    assert hardware.default_process_count() == 9
    monkeypatch.setattr(hardware, 'get_available_cores', lambda: 1)
    assert hardware.default_process_count() == 1


def test_slurm_cpus_per_task_sets_the_core_count(monkeypatch):
    from mcstas_gisans import hardware
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '112')
    assert hardware.get_available_cores() == 112


def test_macos_counts_performance_cores(monkeypatch):
    import subprocess
    import sys
    from mcstas_gisans import hardware
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    monkeypatch.setattr(sys, 'platform', 'darwin')
    values = {'hw.perflevel0.physicalcpu': b'10\n', 'hw.physicalcpu': b'14\n'}
    monkeypatch.setattr(subprocess, 'check_output', lambda cmd, **kw: values[cmd[-1]])
    assert hardware.get_available_cores() == 10
    del values['hw.perflevel0.physicalcpu']  # e.g. an Intel Mac: KeyError like a failing sysctl
    assert hardware.get_available_cores() == 14


def test_event_directory_is_removed_with_its_chunk_files(tmp_path):
    """mg_run removes the event directory of a TOF run (review C-02), also after a failure; only chunk files."""
    from mcstas_gisans.run import _remove_event_dir
    event_dir = tmp_path / '.out_events_x'
    event_dir.mkdir()
    for i in range(3):
        (event_dir / f'chunk_{i}.h5').write_bytes(b'x')
    _remove_event_dir(str(event_dir))
    assert not event_dir.exists()
    # a foreign file is not deleted (the directory then stays, with a warning)
    event_dir.mkdir()
    (event_dir / 'chunk_1.h5').write_bytes(b'x')
    (event_dir / 'other.txt').write_text('keep')
    _remove_event_dir(str(event_dir))
    assert (event_dir / 'other.txt').exists() and not (event_dir / 'chunk_1.h5').exists()


def test_ordered_merge_gives_the_same_sums_in_any_arrival_order():
    """Review E-03: chunk results are summed as they arrive, but always in chunk order, so the floating-point result
    does not depend on which chunk finishes first."""
    from types import SimpleNamespace
    from mcstas_gisans.run import OrderedMerge
    rng = np.random.default_rng(4)
    detector = SimpleNamespace(pixels_x_nexus=7, pixels_y_nexus=5, histogram_shape=(7, 5))
    params = {'instrument': SimpleNamespace(detector=detector, is_tof_instrument=True)}
    n_members, n_chunks = 2, 6
    chunks = [{'pixelHist': rng.random((7, 5)) * 10.0 ** rng.integers(-8, 8), 'pixelHistWeightsSquared': rng.random((7, 5)),
               'tofHist': rng.random((35, 4)) * 10.0 ** rng.integers(-8, 8), 'tofHistWeightsSquared': rng.random((35, 4)),
               'directions': 3, 'directions_skipped': 1, 'temp_h5_path': None} for _ in range(n_members * n_chunks)]

    def merged(order):
        merge = OrderedMerge([params, params], n_chunks)
        for i in order:
            merge.add(i, chunks[i])
        return merge.results()

    reference = merged(range(len(chunks)))
    for order in (list(reversed(range(len(chunks)))), list(rng.permutation(len(chunks)))):
        for got, want in zip(merged(order), reference):
            for key in ('pixelHist', 'pixelHistWeightsSquared', 'tofHist', 'tofHistWeightsSquared'):
                np.testing.assert_array_equal(got[key], want[key])
            assert got['directions'] == want['directions'] == 3 * n_chunks
    # sequential sums in chunk order
    np.testing.assert_array_equal(reference[1]['pixelHist'],
                                  sum((c['pixelHist'] for c in chunks[n_chunks:]), np.zeros((7, 5))))
    incomplete = OrderedMerge([params], 3)
    incomplete.add(0, chunks[0])
    incomplete.add(2, chunks[2])
    with pytest.raises(RuntimeError, match='not all chunks'):
        incomplete.results()


def test_no_global_numpy_random_state_in_the_package():
    """Review E-06: the random numbers of a particle come from its own generator (run.seed_particle_rng), passed down
    explicitly; numpy's global random functions are not used anywhere in the package (any other user of the global
    state would change the results of a seed without notice)."""
    import re
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'mcstas_gisans')
    allowed = {'RandomState', 'SeedSequence', 'default_rng', 'Generator'}
    offenders = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.endswith('.py'):
                path = os.path.join(dirpath, name)
                for number, line in enumerate(open(path), 1):
                    code = line.split('#')[0]
                    for match in re.finditer(r'np\.random\.(\w+)', code):
                        if match.group(1) not in allowed:
                            offenders.append(f"{path}:{number}: {line.strip()}")
    assert offenders == []


def test_particle_generator_gives_the_numbers_of_the_former_global_seeding():
    """seed_particle_rng returns a generator with exactly the numbers that numpy's global generator gave after the
    former np.random.seed(...) of the particle: the results for a seed are unchanged by E-06."""
    from mcstas_gisans.run import seed_particle_rng
    rng = seed_particle_rng(12345, 678)
    state = np.random.get_state()
    try:
        np.random.seed(np.random.SeedSequence([12345, 678]).generate_state(4))
        expected = [np.random.random(), np.random.random(), np.random.normal(0.0, 0.007, 5)]
    finally:
        np.random.set_state(state)
    assert rng.random_sample() == expected[0] and rng.random_sample() == expected[1]
    np.testing.assert_array_equal(rng.normal(0.0, 0.007, 5), expected[2])


def test_parallel_efficiency_is_reported_for_long_simulations(capsys):
    """Review H-04: busy time of the chunks / (wall time x processes), printed for simulations of 10 s or more."""
    from mcstas_gisans.run import report_parallel_efficiency
    report_parallel_efficiency(75.0, 25.0, 4, 16)
    assert "Parallel efficiency: 75% (busy time of the 16 chunks 75 s / (25 s wall x 4 processes))" in capsys.readouterr().out
    report_parallel_efficiency(5.0, 2.0, 4, 16)
    assert capsys.readouterr().out == ''
