import pytest

from me_rssm.sanity.probe_history_necessity import validate_fusion_arms
from tools.analyze_matched_gru_3seed import paired_delta
from tools.compare_phase1_candidate_mediation import paired_group


def test_probe_accepts_gru_core_arms():
    validate_fusion_arms(
        'TemporalDeformableFusionBaseline',
        ['reference', 'identity', 'current_only', 'shuffle_history',
         'reverse_history'])


def test_probe_rejects_rssm_only_arm_on_gru():
    with pytest.raises(ValueError, match='RSSM-specific arms'):
        validate_fusion_arms(
            'TemporalDeformableFusionBaseline', ['reference', 'prior_only'])


def test_probe_rejects_unknown_fusion():
    with pytest.raises(ValueError, match='history battery supports'):
        validate_fusion_arms('UnknownFusion', ['reference'])


def test_paired_delta_is_treatment_minus_control():
    control = {epoch: {'metric': value} for epoch, value in
               zip(range(12, 17), (1.0, 2.0, 3.0, 4.0, 5.0))}
    treatment = {epoch: {'metric': value} for epoch, value in
                 zip(range(12, 17), (2.0, 3.0, 4.0, 5.0, 6.0))}
    result = paired_delta(control, treatment, 'metric', (12, 16))
    assert result['delta_treatment_minus_control'] == 1.0


def _row(label, range_m, covered_stages):
    return dict(
        label=label,
        range_m=range_m,
        **{stage: dict(geometry_mixed=stage in covered_stages)
           for stage in ('raw', 'pre_nms', 'score_eligible',
                         'after_nms', 'post_nms')},
    )


def test_candidate_mediation_attributes_exclusive_loss_stage():
    rssm = dict(rows={
        ('0', 0): _row(2, 20.0, {'raw', 'pre_nms', 'after_nms', 'post_nms'}),
    })
    gru = dict(rows={
        ('0', 0): _row(2, 20.0, {'raw'}),
    })
    result = paired_group(rssm, gru, 'all')
    assert result['final_disagreement'] == {'rssm_only': 1}
    assert result['exclusive_loss_stage']['gru']['pre_nms'] == 1
    assert result['stages']['post_nms']['rssm_minus_gru_pp'] == pytest.approx(100.0)


def test_candidate_mediation_respects_class_filter():
    rssm = dict(rows={
        ('0', 0): _row(0, 20.0, {'raw'}),
        ('0', 1): _row(2, 20.0, {'raw', 'pre_nms'}),
    })
    gru = dict(rows={
        ('0', 0): _row(0, 20.0, {'raw'}),
        ('0', 1): _row(2, 20.0, {'raw'}),
    })
    result = paired_group(rssm, gru, 'Car')
    assert result['n_gt'] == 1
    assert result['stages']['pre_nms']['rssm_only'] == 1
