"""CPU-only checks for the explicitly authorized bs4 continuation."""
import pytest
import torch
from mmcv import Config
from me_rssm.sanity.gpmsf_prepare_bs4_resume import rebase_checkpoint

B0 = "configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_bs4.py"
ARM = "me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0_bs4.py"


def test_shared_recipe_only_fusion_differs():
    a, b = Config.fromfile(ARM), Config.fromfile(B0)
    assert [k for k in a.model if a.model[k] != b.model[k]] == ["RCFusion"]
    assert a.data == b.data
    for c in (a, b):
        assert c.data.samples_per_gpu == 4 and c.model.rssm_bptt_steps == 0
        assert c.optimizer_config == dict(type="OptimizerHook", grad_clip=dict(max_norm=35, norm_type=2))
        assert c.runner.max_epochs == 24 and c.evaluation.interval == 1
        assert c.optimizer.lr == 0.00015 and c.lr_config.get("by_epoch", True)
    assert a.model.RCFusion.active_cells_only
    # Published/previous protocols remain untouched.
    old = Config.fromfile(ARM.replace("_bs4.py", ".py"))
    assert old.data.samples_per_gpu == 2 and old.optimizer_config.cumulative_iters == 2


def checkpoint():
    return dict(meta=dict(epoch=4, iter=7608, config="old"),
                state_dict={"weight": torch.ones(2)},
                optimizer={"state": {0: {"step": torch.tensor(3804), "exp_avg": torch.ones(2)}}})


def test_rebase_preserves_weights_adam_and_epoch():
    old = checkpoint()
    new = rebase_checkpoint(old, 1902, 951, "new")
    assert new["meta"]["epoch"] == 4 and new["meta"]["iter"] == 3804
    assert old["meta"]["iter"] == 7608 and old["meta"]["config"] == "old"
    assert new["state_dict"] is old["state_dict"]
    assert new["optimizer"] is old["optimizer"]
    assert not new["meta"]["protocol_transition"]["paired_bs4_s0_passed"]


@pytest.mark.parametrize("change", [dict(epoch=3), dict(iter=7607)])
def test_refuses_wrong_or_partial_epoch(change):
    old = checkpoint()
    old["meta"].update(change)
    with pytest.raises(ValueError, match="epoch-4"):
        rebase_checkpoint(old, 1902, 951, "new")


def test_refuses_weight_only_restart():
    old = checkpoint()
    del old["optimizer"]
    with pytest.raises(ValueError, match="optimizer"):
        rebase_checkpoint(old, 1902, 951, "new")
