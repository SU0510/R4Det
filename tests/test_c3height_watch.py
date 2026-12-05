"""Tests for the C3 overnight watcher's status/budget readout.

The watcher must (a) survive a val segment in the log tail, (b) evaluate the
prereg budget gate on the right numbers, and (c) stay deduplicated so a 10-minute
cron does not grow the ledger.  No verdicts are computed here on purpose -- the
C3 endpoint needs the ep12-16 / ep12-18 dual caliber.
"""
import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / 'me_rssm/sanity/c3height_watch.py'


@pytest.fixture()
def watch():
    spec = importlib.util.spec_from_file_location('c3height_watch', MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_line(epoch, step, total=1902, loss=1.70, grad=9.0, time_=1.02,
               memory=10064):
    return (f'2026-10-26 13:00:00,000 - mmdet - INFO - Epoch [{epoch}]'
            f'[{step}/{total}]\tlr: 3.75e-05, eta: 3:56:00, time: {time_}, '
            f'memory: {memory}, loss_bbox3d: 0.20, loss_iou: 0.024, '
            f'loss: {loss}, grad_norm: {grad}')


def val_line(epoch, step, total=170):
    return (f'2026-10-26 13:00:00,000 - mmdet - INFO - Epoch(val) [{epoch}]'
            f'[{step}/{total}]\tbbox_mAP: 0.1')


def test_train_stats_ignores_a_val_tail(watch, tmp_path):
    log = tmp_path / 'run.log'
    body = [train_line(3, 100, time_=1.00), train_line(3, 101, time_=1.04)]
    body += [val_line(3, i) for i in range(1, 200)]
    log.write_text('\n'.join(body) + '\n')

    stats = watch.train_stats(str(log))
    assert stats['epoch'] == 3 and stats['step'] == 101
    assert stats['s_per_iter'] == pytest.approx(1.02)
    assert stats['memory'] == 10064


def test_train_stats_none_when_log_missing(watch):
    assert watch.train_stats(None) is None


def test_gates_pass_at_baseline_speed(watch):
    stats = dict(s_per_iter=1.03, memory=10064.0, grad=9.7, loss=1.7)
    text = ' | '.join(watch.gates(stats))
    assert 'PASS' in text and 'BREACH' not in text


def test_gates_flags_speed_overhead(watch):
    stats = dict(s_per_iter=1.40, memory=10064.0, grad=9.7, loss=1.7)
    text = ' | '.join(watch.gates(stats))
    assert 'BREACH' in text and 's/iter' in text


def test_gates_flags_memory_over_budget(watch):
    stats = dict(s_per_iter=1.0, memory=21000.0, grad=9.7, loss=1.7)
    text = ' | '.join(watch.gates(stats))
    assert 'BREACH' in text and 'mem' in text


def test_ledger_dedupes_identical_lines(watch, tmp_path):
    ledger = tmp_path / 'watch.md'
    line = '- 16:00Z | alive | train ep3 iter 100/1902 | val<=ep2> | PASS'
    assert watch.append_ledger(str(ledger), line, key='| alive | val<=ep2>')
    assert not watch.append_ledger(str(ledger), line, key='| alive | val<=ep2>')
    assert ledger.read_text().count(line) == 1


def test_ledger_appends_a_new_val_epoch(watch, tmp_path):
    ledger = tmp_path / 'watch.md'
    first = '- 16:00Z | alive | train ep3 | val<=ep2> | PASS'
    second = '- 16:10Z | alive | train ep4 | val<=ep3> | PASS'
    assert watch.append_ledger(str(ledger), first, key='| alive | val<=ep2>')
    assert watch.append_ledger(str(ledger), second, key='| alive | val<=ep3>')
    text = ledger.read_text()
    assert first in text and second in text


def test_train_stats_tolerates_missing_bbox3d_key(watch, tmp_path):
    """The base C3 config has no class-conditional 3D IoU term; its log lines
    carry loss_iou but no loss_bbox3d, so the readout must not print 'nan'."""
    log = tmp_path / 'run.log'
    line = ('2026-10-26 13:00:00,000 - mmdet - INFO - Epoch [1][50/1902]'
            '\tlr: 1.5e-04, eta: 13:00:00, time: 1.08, memory: 10388, '
            'loss_iou: 0.053, loss: 2.13, grad_norm: 17.7')
    log.write_text(line + '\n')
    stats = watch.train_stats(str(log))
    assert stats['bbox3d'] != stats['bbox3d']      # NaN, key absent
    assert stats['iou'] == pytest.approx(0.053)
