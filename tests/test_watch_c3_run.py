"""Tests for the C3 overnight watchdog's crash-resume path.

The watchdog is what makes "the 24e run is still training in the morning" true,
so its decision points are pinned here: alive -> status only; ep24 -> DONE; dead
mid-run -> resume from the newest checkpoint; too many restarts -> stop and say
so instead of looping.  All cases run against a temp work dir with a fake
launcher and a fake pgrep, so nothing touches the GPUs.
"""
import os
import subprocess
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[1]
          / 'me_rssm/sanity/watch_c3_run.sh')


def run_watch(tmp_path, *, alive, epochs=(), latest=True, launched=True,
              restarts=0):
    wd = tmp_path / 'wd'
    wd.mkdir()
    if launched:
        (wd / 'LAUNCHED').write_text('')
    if latest:
        (wd / 'latest.pth').write_text('fake')
    for ep in epochs:
        (wd / f'epoch_{ep}.pth').write_text('fake')
    if restarts:
        (wd / '.restarts').write_text(str(restarts))

    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    pgrep = bin_dir / 'pgrep'
    if alive:
        # Must look like the training command line: is_alive() greps the output.
        pgrep.write_text(
            '#!/usr/bin/env bash\n'
            'echo "123 python tools/train_vod_runtime.py --config '
            'configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_'
            'bptt0_c3height_20261026.py"\n')
    else:
        pgrep.write_text('#!/usr/bin/env bash\nexit 1\n')
    pgrep.chmod(0o755)
    launcher = tmp_path / 'fake_launcher.sh'
    launcher.write_text('#!/usr/bin/env bash\necho "$@" >> %s\n' % (tmp_path / 'launched.txt'))
    launcher.chmod(0o755)

    env = dict(os.environ)
    env.update(R4DET_C3_WD=str(wd), R4DET_C3_PGREP=str(pgrep),
               R4DET_C3_LAUNCHER=str(launcher), R4DET_C3_RESTART_SLEEP='0')
    proc = subprocess.run(['bash', str(SCRIPT)], env=env,
                          capture_output=True, text=True)
    ledger = wd / 'night_watch_20261026.md'
    return proc, wd, (ledger.read_text() if ledger.exists() else '')


def test_alive_run_gets_a_status_line_not_a_restart(tmp_path):
    proc, wd, ledger = run_watch(tmp_path, alive=True, epochs=(2,))
    assert proc.returncode == 0
    assert not (tmp_path / 'launched.txt').exists()
    assert 'val<=' in ledger


def test_ep24_present_writes_done_and_stops(tmp_path):
    proc, wd, ledger = run_watch(tmp_path, alive=False, epochs=(22, 24))
    assert 'DONE' in ledger
    assert not (tmp_path / 'launched.txt').exists()


def test_dead_run_resumes_from_latest_checkpoint(tmp_path):
    proc, wd, ledger = run_watch(tmp_path, alive=False, epochs=(2, 4))
    assert proc.returncode == 0
    assert 'RESTART #1' in ledger and 'resuming from latest.pth' in ledger
    assert (tmp_path / 'launched.txt').read_text().strip() == '--resume-from ' + str(wd / 'latest.pth')
    assert (wd / '.restarts').read_text().strip() == '1'


def test_never_launched_run_is_left_alone(tmp_path):
    proc, wd, ledger = run_watch(tmp_path, alive=False, launched=False)
    assert not (tmp_path / 'launched.txt').exists()
    assert 'RESTART' not in ledger


def test_restart_loop_is_capped_and_reported(tmp_path):
    proc, wd, ledger = run_watch(tmp_path, alive=False, epochs=(2,), restarts=4)
    assert 'GAVE UP' in ledger
    assert not (tmp_path / 'launched.txt').exists()


def test_no_checkpoint_reports_failure_instead_of_launching(tmp_path):
    proc, wd, ledger = run_watch(tmp_path, alive=False, latest=False)
    assert 'RESTART-FAILED' in ledger
    assert not (tmp_path / 'launched.txt').exists()
