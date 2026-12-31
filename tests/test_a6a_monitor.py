"""Regression tests for the overnight A6a monitor's progress parsing.

The 15:30Z run of the monitor reported `EXITED` while A6a was in the middle of a
val segment: a val segment prints one `Epoch(val) [e][i/n]` line per iteration,
so a blind tail of 200 `Epoch [` lines contained no training line, and the old
code returned None -- which the ledger reads as "process gone".  A false EXITED
before ep24 would settle the run early and freeze the ledger.
"""
import importlib.util
import subprocess as real_subprocess

# Snapshot the real call: monkeypatching the module attribute also shadows
# ``real_subprocess.run``, which otherwise recurses into the fake.
_ORIG_RUN = real_subprocess.run
from pathlib import Path

import pytest

MODULE = (Path(__file__).resolve().parents[1]
          / 'me_rssm/sanity/a6a_clsw_verdict.py')
TAG = 'fgfull_demo_run'


def load_monitor():
    spec = importlib.util.spec_from_file_location('a6a_monitor', MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def monitor():
    return load_monitor()


def train_line(epoch, step, total=1902):
    return (f'2026-10-26 13:00:00,000 - mmdet - INFO - Epoch [{epoch}]'
            f'[{step}/{total}]\tlr: 3.75e-05, eta: 4:00:00, time: 1.0, '
            f'memory: 10000, loss: 1.70, grad_norm: 9.0, loss_bbox3d: 0.20')


def val_line(epoch, step, total=170):
    return (f'2026-10-26 13:00:00,000 - mmdet - INFO - Epoch(val) [{epoch}]'
            f'[{step}/{total}]\tbbox_mAP: 0.1')


def patch_pgrep(monkeypatch, monitor, alive):
    """Route grep to the real grep, pgrep to a canned answer."""
    def fake_run(cmd, *args, **kwargs):
        if cmd[0] == 'pgrep':
            out = f'12345 train_vod_runtime.py --work-dir /x/{TAG}\n' if alive else ''
            return real_subprocess.CompletedProcess(cmd, 0, out, '')
        return _ORIG_RUN(cmd, *args, **kwargs)
    monkeypatch.setattr(monitor.subprocess, 'run', fake_run)


def test_val_tail_does_not_look_like_exit(tmp_path, monitor, monkeypatch):
    log = tmp_path / 'run.log'
    body = [train_line(16, 1900), train_line(17, 5)]
    body += [val_line(17, i) for i in range(1, 171)]  # >200 would also work
    log.write_text('\n'.join(body) + '\n')
    patch_pgrep(monkeypatch, monitor, alive=True)

    progress = monitor.parse_progress(str(log), TAG)
    assert progress['alive'] is True
    assert progress['procs'] == 1
    assert progress['epoch'] == 17
    assert progress['step'] == 5


def test_val_tail_without_train_lines_still_reports_alive(tmp_path, monitor,
                                                         monkeypatch):
    log = tmp_path / 'run.log'
    log.write_text('\n'.join(val_line(17, i) for i in range(1, 400)) + '\n')
    patch_pgrep(monkeypatch, monitor, alive=True)

    progress = monitor.parse_progress(str(log), TAG)
    assert progress['epoch'] is None
    assert progress['alive'] is True
    line = monitor.progress_line(str(log), TAG)
    assert 'val phase' in line and 'alive(1 procs)' in line
    assert 'EXITED' not in line


def test_dead_process_is_reported_as_exited(tmp_path, monitor, monkeypatch):
    log = tmp_path / 'run.log'
    log.write_text('\n'.join(val_line(17, i) for i in range(1, 200)) + '\n')
    patch_pgrep(monkeypatch, monitor, alive=False)

    progress = monitor.parse_progress(str(log), TAG)
    assert progress['alive'] is False
    assert 'EXITED' in monitor.progress_line(str(log), TAG)


def test_own_monitor_process_is_not_counted(tmp_path, monitor, monkeypatch):
    """The monitor's own python process must not pass for the training run."""
    log = tmp_path / 'run.log'
    log.write_text(train_line(17, 5) + '\n')

    def fake_run(cmd, *args, **kwargs):
        if cmd[0] == 'pgrep':
            out = ('111 python me_rssm/sanity/a6a_clsw_verdict.py --run-tag x\n'
                   f'222 train_vod_runtime.py --work-dir /x/{TAG}\n')
            return real_subprocess.CompletedProcess(cmd, 0, out, '')
        return _ORIG_RUN(cmd, *args, **kwargs)
    monkeypatch.setattr(monitor.subprocess, 'run', fake_run)

    progress = monitor.parse_progress(str(log), TAG)
    assert progress['procs'] == 1
    assert progress['alive'] is True


def test_ledger_keeps_recording_after_a_verdict(tmp_path, monitor):
    """A recorded verdict must not freeze later progress lines or FINAL."""
    ledger = tmp_path / 'ledger.md'
    block = tmp_path / 'block.md'
    detail = 'overall delta: ep12-16 -0.43  ep12-18 pending\nverdict basis: x'

    first = monitor.append_ledger(
        str(ledger), '- 15:03Z | alive | train ep16 | val<=ep15> | PENDING',
        'PENDING', detail, str(block), key='val<=ep15>')
    verdict = monitor.append_ledger(
        str(ledger), '- 15:36Z | alive | train ep17 | val<=ep16> | H3',
        'H3', detail, str(block), key='val<=ep16>')
    later = monitor.append_ledger(
        str(ledger), '- 16:10Z | alive | train ep19 | val<=ep18> | H3',
        'H3', detail, str(block), key='val<=ep18>')
    assert first and verdict and later

    text = ledger.read_text()
    assert text.count('裁决: H3') == 1
    assert 'val<=ep18>' in text
    # Same key again is still a duplicate.
    again = monitor.append_ledger(
        str(ledger), '- 16:40Z | alive | train ep20 | val<=ep18> | H3',
        'H3', detail, str(block), key='val<=ep18>')
    assert again is False
    assert ledger.read_text().count('裁决: H3') == 1
