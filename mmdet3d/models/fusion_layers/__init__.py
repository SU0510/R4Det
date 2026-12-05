from .coord_transform import (apply_3d_transformation, bbox_2d_transform,
                              coord_2d_transform)
from .point_fusion import PointFusion
from .vote_fusion import VoteFusion
from .instance_bev_fusion import InstanceBEVFusion
from .temporal_r4det_fusion import (
    TemporalDeformableFusion,
    TemporalDeformableFusionBaseline,
)
from .rssm_fusion import (
    BEVRSSMTemporalFusion,
    MotionAlignedRSSMFusion,
    DeterministicMotionAlignedLatentFusion,
    FixedNoisePosteriorLatentFusion,
    PosteriorOnlyLearnableStdLatentFusion,
    LowDimFutureConsistentLatentFusion,
    BalancedPredictiveRSSMFusion,
    # BufferedPredictiveRSSMFusion / CanvasDynamicsRSSMFusion were removed
    # with their classes (85cc0ba merge); the stale imports here broke every
    # `import mmdet3d.models`.
)
from .concat_conv_fusion import ConcatConvFusion
from .geometry_multiscale_fusion import GeometryPairedMultiScaleFusion
from .ped_highres_branch import PedHighresBranch
__all__ = [
    'PointFusion', 'VoteFusion', 'apply_3d_transformation',
    'bbox_2d_transform', 'coord_2d_transform','InstanceBEVFusion',
    'TemporalDeformableFusion', 'TemporalDeformableFusionBaseline',
    'BEVRSSMTemporalFusion', 'MotionAlignedRSSMFusion',
    'DeterministicMotionAlignedLatentFusion', 'FixedNoisePosteriorLatentFusion',
    'PosteriorOnlyLearnableStdLatentFusion',
    'LowDimFutureConsistentLatentFusion',
    'BalancedPredictiveRSSMFusion',
    'ConcatConvFusion', 'GeometryPairedMultiScaleFusion', 'PedHighresBranch'
]
