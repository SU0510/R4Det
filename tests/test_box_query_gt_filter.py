"""CPU regression coverage for filtered pipeline GT and raw export records."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bq_gt_filter_cli", ROOT / "tools/box_query.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


GT_CASES = [
    pytest.param([-1, 0, -1, 2, 1, -1], id="Other-interleaved"),
    pytest.param([-1, -1], id="pure-Other"),
    pytest.param([], id="empty-raw"),
    pytest.param([0, 2, 1], id="all-valid"),
    pytest.param([-2, -1, 0], id="only-minus-one-is-filtered"),
]


class FakeDataset:
    def __init__(self, frame_labels):
        self.annotations = []
        self.data_infos = []
        self.prepared_indices = []
        for index, labels in enumerate(frame_labels):
            boxes = torch.arange(len(labels) * 7, dtype=torch.float32).reshape(-1, 7) / 8
            boxes[:, 0] += 1000
            self.annotations.append(dict(
                gt_bboxes_3d=SimpleNamespace(tensor=boxes),
                gt_labels_3d=np.asarray(labels, dtype=np.int64),
            ))
            self.data_infos.append(dict(image=dict(image_idx=f"{1234 + index:06d}")))

    def __len__(self):
        return len(self.annotations)

    def get_ann_info(self, index):
        return self.annotations[index]

    def prepare_test_data(self, index):
        self.prepared_indices.append(index)
        ann = self.get_ann_info(index)
        labels = torch.as_tensor(ann["gt_labels_3d"])
        keep = labels != -1
        return dict(
            gt_bboxes_3d=SimpleNamespace(data=SimpleNamespace(
                tensor=ann["gt_bboxes_3d"].tensor[keep].clone())),
            gt_labels_3d=SimpleNamespace(data=labels[keep].clone()),
        )


def make_case(raw_labels):
    dataset = FakeDataset([[], raw_labels, []])
    index = 1
    ann = dataset.get_ann_info(index)
    prepared = dataset.prepare_test_data(index)
    actual = prepared["gt_bboxes_3d"].data.tensor
    labels = prepared["gt_labels_3d"].data
    previous_boxes = torch.full((1, 7), -999.)
    previous_labels = torch.tensor([-99])
    data = dict(
        gt_bboxes_3d=[[SimpleNamespace(tensor=previous_boxes), SimpleNamespace(tensor=actual)]],
        gt_labels_3d=[[previous_labels, labels]],
    )
    pred = dict(
        boxes_3d=SimpleNamespace(tensor=torch.tensor(
            [[21., -3., 1., 2., 4., 1.5, .2], [9., 2., 0., 1., 2., 3., -.1]],
            requires_grad=True)),
        scores_3d=torch.tensor([.85, .35], requires_grad=True),
        labels_3d=torch.tensor([2, 0]),
    )
    tensors = [ann["gt_bboxes_3d"].tensor, actual, labels, previous_boxes,
               previous_labels, pred["boxes_3d"].tensor, pred["scores_3d"], pred["labels_3d"]]
    return SimpleNamespace(
        dataset=dataset, index=index, ann=ann, actual=actual, labels=labels,
        data=data, baseline=[dict(pts_bbox=pred)], pred=pred,
        snapshots=[(tensor, tensor.detach().clone()) for tensor in tensors],
        raw_labels_snapshot=ann["gt_labels_3d"].copy(),
    )


def assert_inputs_unchanged(case):
    for tensor, before in case.snapshots:
        assert torch.equal(tensor, before)
    np.testing.assert_array_equal(case.ann["gt_labels_3d"], case.raw_labels_snapshot)
    assert case.data["gt_bboxes_3d"][0][-1].tensor is case.actual
    assert case.data["gt_labels_3d"][0][-1] is case.labels
    assert case.dataset.get_ann_info(case.index) is case.ann


@pytest.mark.parametrize("raw_labels", GT_CASES)
def test_validate_pipeline_gt_filters_only_other_and_returns_raw_ann(raw_labels):
    case = make_case(raw_labels)
    ann = cli.validate_pipeline_gt(case.dataset, case.index, case.actual, case.labels)
    assert ann is case.ann
    assert ann["gt_bboxes_3d"].tensor.shape == (len(raw_labels), 7)
    np.testing.assert_array_equal(ann["gt_labels_3d"], raw_labels)
    assert_inputs_unchanged(case)


@pytest.mark.parametrize("raw_labels", GT_CASES)
@pytest.mark.parametrize("with_pipeline", [True, False], ids=["validated", "raw-only"])
def test_sample_record_preserves_raw_gt_predictions_and_inputs(raw_labels, with_pipeline):
    case = make_case(raw_labels)
    record = cli.sample_record(
        case.dataset, case.index, case.baseline, data=case.data if with_pipeline else None)
    assert record["index"] == case.index
    assert record["sample_id"] == 1235
    assert torch.equal(record["gt_boxes"], case.ann["gt_bboxes_3d"].tensor)
    assert torch.equal(record["gt_labels"], torch.as_tensor(case.ann["gt_labels_3d"]))
    assert record["gt_boxes"].shape == (len(raw_labels), 7)
    assert record["gt_labels"].tolist() == raw_labels
    for output, source in (("boxes", case.pred["boxes_3d"].tensor),
                           ("scores", case.pred["scores_3d"]),
                           ("labels", case.pred["labels_3d"])):
        assert torch.equal(record[output], source.detach())
        assert record[output].device.type == "cpu"
        assert not record[output].requires_grad
    assert_inputs_unchanged(case)


@pytest.mark.parametrize("entrypoint", ["helper", "sample_record"])
@pytest.mark.parametrize("corruption", [
    "coordinate-offset", "valid-deletion", "reordered-pairs", "reordered-boxes",
    "reordered-labels", "label-change", "unfiltered-Other", "outside-atol",
])
def test_pipeline_gt_rejects_changes_with_sample_context(entrypoint, corruption):
    case = make_case([-1, 0, -1, 2, 1, -1])
    actual, labels = case.actual.clone(), case.labels.clone()
    if corruption == "coordinate-offset":
        # Large coordinates catch accidentally restoring torch.allclose's default rtol.
        actual[0, 0] += .001
    elif corruption == "valid-deletion":
        actual, labels = actual[:-1], labels[:-1]
    elif corruption == "reordered-pairs":
        actual, labels = actual.flip(0), labels.flip(0)
    elif corruption == "reordered-boxes":
        actual = actual.flip(0)
    elif corruption == "reordered-labels":
        labels = labels.flip(0)
    elif corruption == "label-change":
        labels[0] = 3
    elif corruption == "unfiltered-Other":
        actual = case.ann["gt_bboxes_3d"].tensor.clone()
        labels = torch.as_tensor(case.ann["gt_labels_3d"]).clone()
    elif corruption == "outside-atol":
        actual[0, 6] += 3.e-6
    corrupted_boxes, corrupted_labels = actual.clone(), labels.clone()
    with pytest.raises(RuntimeError) as error:
        if entrypoint == "helper":
            cli.validate_pipeline_gt(case.dataset, case.index, actual, labels)
        else:
            data = dict(gt_bboxes_3d=[[SimpleNamespace(tensor=actual)]],
                        gt_labels_3d=[[labels]])
            cli.sample_record(case.dataset, case.index, case.baseline, data=data)
    message = str(error.value)
    assert "pipeline GT does not match deterministic source coordinates" in message
    assert "index=1" in message
    assert "sample_id=001235" in message
    assert torch.equal(actual, corrupted_boxes)
    assert torch.equal(labels, corrupted_labels)
    assert_inputs_unchanged(case)


def test_pipeline_gt_retains_two_micro_absolute_tolerance():
    case = make_case([-1, 0, 2])
    actual = case.actual.clone()
    actual[0, 6] += 1.e-6
    assert not torch.equal(actual, case.actual)
    assert cli.validate_pipeline_gt(case.dataset, case.index, actual, case.labels) is case.ann
    case.data["gt_bboxes_3d"][0][-1] = SimpleNamespace(tensor=actual)
    record = cli.sample_record(case.dataset, case.index, case.baseline, data=case.data)
    assert torch.equal(record["gt_boxes"], case.ann["gt_bboxes_3d"].tensor)
    assert torch.equal(case.actual, case.snapshots[1][1])


@pytest.fixture
def audit_case(tmp_path, monkeypatch):
    datasets = dict(
        train=FakeDataset([[-1, 0, -1, 2], [-1, -1], [], [1, 2]]),
        val=FakeDataset([[0, -1, 1], [], [-1]]),
    )
    requested_splits = []

    def dataset_for(plan, split):
        requested_splits.append(split)
        return datasets[split]

    def forbidden(*args, **kwargs):
        pytest.fail("CPU GT audit must not build a source model or initialize CUDA")

    monkeypatch.setattr(cli, "dataset_for", dataset_for)
    monkeypatch.setattr(cli, "source_model", forbidden)
    monkeypatch.setattr(cli, "gpu_guard", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    # Seeding is unrelated to GT comparison; do not modify process-wide RNG/thread settings.
    monkeypatch.setattr(cli, "seed_all", lambda seed: None)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text('{"seed": 0}')
    args = SimpleNamespace(split="all", plan=plan_path, out=tmp_path / "audit.json")
    assert not torch.cuda.is_initialized()
    return SimpleNamespace(datasets=datasets, requested_splits=requested_splits,
                           args=args, plan=dict(seed=0))


def assert_full_audit(case, report):
    assert case.requested_splits == ["train", "val"]
    assert report["cpu_only"] is True
    assert report["source_model_built"] is False
    assert report["cuda_initialized"] is False
    assert not torch.cuda.is_initialized()
    assert report["plan_sha256"] == cli.protocol.sha256(case.args.plan)
    for split, dataset in case.datasets.items():
        assert dataset.prepared_indices == list(range(len(dataset)))
        assert report["splits"][split]["checked"] == len(dataset)
        assert report["splits"][split]["dataset_count"] == len(dataset)


def test_audit_gt_checks_both_full_splits_without_cuda(audit_case):
    cli.audit_gt(audit_case.args, audit_case.plan)
    report = json.loads(audit_case.args.out.read_text())
    assert_full_audit(audit_case, report)
    assert report["passed"] is True
    assert report["failures"] == []
    for split, ignored, frames in (("train", 4, 2), ("val", 2, 2)):
        assert report["splits"][split]["ignored_non_target_boxes"] == ignored
        assert report["splits"][split]["frames_with_non_target"] == frames


def test_audit_gt_records_failure_raises_and_still_checks_all_frames(audit_case, monkeypatch):
    dataset = audit_case.datasets["train"]
    prepare = dataset.prepare_test_data

    def corrupted_sample(index):
        data = prepare(index)
        if index == 0:
            data["gt_bboxes_3d"].data.tensor[0, 0] += .5
        return data

    monkeypatch.setattr(dataset, "prepare_test_data", corrupted_sample)
    with pytest.raises(RuntimeError, match="full GT pipeline audit failed"):
        cli.audit_gt(audit_case.args, audit_case.plan)
    report = json.loads(audit_case.args.out.read_text())
    assert_full_audit(audit_case, report)
    assert report["passed"] is False
    assert len(report["failures"]) == 1
    failure = report["failures"][0]
    assert failure["split"] == "train"
    assert failure["index"] == 0
    assert "pipeline GT does not match deterministic source coordinates" in failure["error"]
    assert "index=0" in failure["error"]
    assert "sample_id=001234" in failure["error"]
