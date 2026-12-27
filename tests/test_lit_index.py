import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LIT = ROOT / "docs" / "lit"


def load_json(name):
    return json.loads((LIT / name).read_text())


def test_literature_index_schema_and_card_paths():
    payload = load_json("index.json")
    records = payload["records"]
    keys = [record["key"] for record in records]
    assert len(keys) == len(set(keys))
    assert len(records) == 29
    for record in records:
        assert record["evidence_level"] in {"A", "B", "C"}
        assert (LIT / record["card"]).is_file()
        assert record["verification_date"] == "2026-11-26"
        assert record["paper_url"].startswith("https://")
        assert record["year"] >= 2015


def test_csv_and_bibtex_match_json_keys():
    payload = load_json("index.json")
    expected = {record["key"] for record in payload["records"]}
    with (LIT / "index.csv").open(newline="") as handle:
        csv_keys = {row["key"] for row in csv.DictReader(handle)}
    bib = (LIT / "references.bib").read_text()
    bib_keys = set(re.findall(r"@(?:article|inproceedings)\{([^,]+),", bib))
    assert csv_keys == expected
    assert bib_keys == expected


def test_code_index_references_and_commit_shape():
    payload = load_json("code_index.json")
    ids = [entry["id"] for entry in payload["entries"]]
    assert len(ids) == len(set(ids))
    for entry in payload["entries"]:
        if entry["commit"] is not None:
            assert re.fullmatch(r"[0-9a-f]{40}", entry["commit"])
        if entry["reference_path"] is not None:
            assert (ROOT / entry["reference_path"]).is_file()
        if entry["official_repo"] is not None:
            assert entry["official_repo"].startswith("https://github.com/")


def test_required_cards_and_loading_rule_exist():
    required = [
        "11_ranking_ap_quality.md",
        "12_long_tail_3d.md",
        "13_active_sampling.md",
        "14_uncertainty_calibration.md",
        "96_COMPARISON_ranking_longtail.md",
        "97_COMPARISON_uncertainty.md",
        "CODE_INDEX.md",
        "SEARCH_LOG.md",
    ]
    assert all((LIT / name).is_file() for name in required)
    agents = (ROOT / "AGENTS.md").read_text()
    assert agents.count("仅在用户明确要求使用这两个库时读取并加载到上下文") == 1
