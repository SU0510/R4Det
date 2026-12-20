# Pedestrian-only aligned-IoU quality screen on the frozen N3/BPTT0 producer.
#
# The only behavioral change from the corrected Q-only control
# (TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep24_producer_seed0_4e_20261031.py)
# is the class receiving pre-NMS quality fusion: Car/Truck -> Pedestrian.
# Every model, data, loss, optimizer and schedule setting is inherited.
_base_ = './TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep24_producer_seed0_4e_20261031.py'

model = dict(
    pts_bbox_head=dict(iou_score_classes=[0]),
)
