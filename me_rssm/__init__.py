"""ME-RSSM: Motion-Evidence RSSM for Camera + 4D Radar BEV perception.

Importing this package registers all new modules with the mmdet3d
registries so they can be selected purely through config files:

    model = dict(
        pts_voxel_encoder  = dict(type='RadarPillarFeatureNetMotion', ...),
        pts_middle_encoder = dict(type='PointPillarsScatterMotion', ...),
        RCFusion           = dict(type='ConcatConvFusionStash', ...),
        temporal_fusion    = dict(type='MotionEvidenceRSSMFusion', ...))

Nothing in the existing mmdet3d tree is modified; the unmodified
``R4Det`` detector consumes these modules through their unchanged
interfaces. See me_rssm/docs/ for the full research documentation.
"""

from .modality_bus import ModalityContext
from .radar_motion_chain import (MOTION_STAT_CHANNELS,
                                 PointPillarsScatterMotion,
                                 RadarPillarFeatureNetMotion)
from .stash_fusion import ConcatConvFusionStash
from .motion_evidence_rssm import MotionEvidenceRSSMFusion
from .mci_rssm import MeasurementConditionedInnovationRSSMFusion
from .drop_pred_rssm import ObsDropPredictiveRSSMFusion
from .missing_obs_rssm import MissingObsPredictiveRSSMFusion
from .prior_readout_rssm import PredictivePriorReadoutRSSMFusion
from .balanced_prior_readout_rssm import (
    KLBalancedPriorReadoutRSSMFusion)
from .balanced_predictive_prior_readout_rssm import (
    BalancedPredictivePriorReadoutRSSMFusion)
from .strict_prior_readout_rssm import StrictPriorReadoutRSSMFusion
from .compact_action_rssm import CompactActionConditionedRSSMFusion
from .posterior_delta_readout_rssm import PosteriorDeltaReadoutRSSMFusion
from .evidence_field_rssm import EvidenceFieldInnovationRSSMFusion
from .ego_warp_rssm import EgoWarpEvidenceFieldRSSMFusion
from .semantic_readout_rssm import SemanticReadoutRSSMFusion
from .validity_gain_rssm import (ValidityGatedDeterministicRSSMFusion,
                                 ValidityGatedRSSMFusion,
                                 build_radar_validity_mask)
from .reliability_fusion_rssm import ReliabilityGatedConcatFusion

__all__ = [
    'ModalityContext',
    'MOTION_STAT_CHANNELS',
    'RadarPillarFeatureNetMotion',
    'PointPillarsScatterMotion',
    'ConcatConvFusionStash',
    'MotionEvidenceRSSMFusion',
    'MeasurementConditionedInnovationRSSMFusion',
    'ObsDropPredictiveRSSMFusion',
    'MissingObsPredictiveRSSMFusion',
    'PredictivePriorReadoutRSSMFusion',
    'KLBalancedPriorReadoutRSSMFusion',
    'BalancedPredictivePriorReadoutRSSMFusion',
    'StrictPriorReadoutRSSMFusion',
    'CompactActionConditionedRSSMFusion',
    'PosteriorDeltaReadoutRSSMFusion',
    'EvidenceFieldInnovationRSSMFusion',
    'EgoWarpEvidenceFieldRSSMFusion',
    'SemanticReadoutRSSMFusion',
    'ValidityGatedRSSMFusion',
    'ValidityGatedDeterministicRSSMFusion',
    'build_radar_validity_mask',
    'ReliabilityGatedConcatFusion',
]
