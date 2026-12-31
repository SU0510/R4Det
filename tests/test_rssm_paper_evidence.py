"""Small contracts for the read-only paper evidence audit."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_rssm_paper_evidence import audit_run, logged_diagnostics, paired_summary


def test_seed_interval_uses_three_pairs_not_fifteen_epochs():
    result = paired_summary([1.84994, -0.19694, -2.04234])
    assert result["mean"] == pytest.approx(-0.12978)
    assert result["sample_std"] == pytest.approx(1.947008923657)
    assert result["t95_df2_interval"] == pytest.approx([-4.96641829255, 4.70685829255])
    assert result["positive"] == 1
    assert result["negative"] == 2


@pytest.mark.parametrize("values", [[1, 2], [1, 2, float("nan")], [1, 2, float("inf")]])
def test_invalid_seed_replicates_fail_closed(values):
    with pytest.raises(ValueError, match="three finite"):
        paired_summary(values)


def test_logger_records_are_averaged_per_epoch_before_window(tmp_path):
    path = tmp_path / "train.log.json"
    rows = [dict(mode="train", epoch=e, stat_clamped_ratio=value)
            for e in range(12, 17) for value in ([0.0, 0.0] if e == 12 else [1.0])]
    rows.append(dict(mode="val", epoch=12, stat_clamped_ratio=99))
    path.write_text("\n".join(json.dumps(row) for row in rows))
    result = logged_diagnostics([path])["stat_clamped_ratio"]
    assert result["windows"]["ep12_16"] == pytest.approx(0.8)
    assert result["logged_count"]["12"] == 2
    assert "ep18_24" not in result["windows"]


def test_diagnostic_nan_is_not_silently_dropped(tmp_path):
    path = tmp_path / "train.log.json"
    path.write_text(json.dumps(dict(mode="train", epoch=12, stat_kl_raw_mean=float("nan"))))
    with pytest.raises(ValueError, match="non-finite training"):
        logged_diagnostics([path])


def test_modified_raw_log_is_rejected(tmp_path, monkeypatch):
    from tools import audit_rssm_paper_evidence as module
    path = tmp_path / "train.log.json"
    path.write_text("{}")
    monkeypatch.setattr(module, "load_val_records", lambda _: ({}, (), [path]))
    with pytest.raises(ValueError, match="SHA256 drift"):
        audit_run(dict(work_dir=str(tmp_path), log_sources=[dict(path=str(path), sha256="old")]))
