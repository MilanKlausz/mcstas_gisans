"""mg_plot --compare_fits (fit_compare, review H-05): argument checks and the messages for unusable directories (the
figure itself is tested end to end in test_fit_end_to_end.py, marked slow)."""
import json
import sys

import pytest

from mcstas_gisans.fit_compare import load_fit


def test_compare_fits_excludes_other_inputs(monkeypatch, capsys):
    from mcstas_gisans.plot_cli import create_argparser, parse_args
    monkeypatch.setattr(sys, 'argv', ['mg_plot', '--compare_fits', 'a', 'b', '-f', 'x.h5'])
    with pytest.raises(SystemExit):
        parse_args(create_argparser())
    assert 'takes its data from the fit directories' in capsys.readouterr().err
    monkeypatch.setattr(sys, 'argv', ['mg_plot', '--compare_fits', 'a', 'b'])
    assert parse_args(create_argparser()).compare_fits == ['a', 'b']


def test_unusable_directories_are_explained(tmp_path):
    with pytest.raises(ValueError, match='no fit_state.json'):
        load_fit(str(tmp_path))
    (tmp_path / 'fit_state.json').write_text(json.dumps({'status': 'running', 'result': None}))
    with pytest.raises(ValueError, match='no finished result'):
        load_fit(str(tmp_path))
    (tmp_path / 'fit_state.json').write_text(json.dumps({'status': 'finished', 'result': {'best_eval_index': 3}}))
    with pytest.raises(ValueError, match='no best_fit.h5'):
        load_fit(str(tmp_path))
    (tmp_path / 'best_fit.npz').write_bytes(b'')
    with pytest.raises(ValueError, match='TOF fit'):
        load_fit(str(tmp_path))
