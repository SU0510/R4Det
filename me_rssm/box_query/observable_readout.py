"""Class-complementary frozen readout. Exploratory, not a new RSSM mechanism.

Car: image geometry with original confidence. Truck: original box with quality
confidence. Other classes and xy/yaw/labels/raw slots stay unchanged. Quality
features use ORIGINAL boxes, never the Car-refined output or ground truth.
"""
import torch
from .reader import refine_result
from .hypothesis import extract_evidence


@torch.no_grad()
def complementary_readout(image_reader,quality_reader,baseline,observation,templates):
    if image_reader.training or quality_reader.training:
        raise ValueError('frozen readout requires eval-mode readers')
    if not image_reader.use_image or image_reader.use_radar:
        raise ValueError('Car reader must be the image-only arm')
    original=baseline['boxes_3d']
    refined,_=refine_result(image_reader,baseline,observation,mode='geometry')
    output=dict(baseline)
    output['boxes_3d']=original.clone()
    car=baseline['labels_3d'].to(original.tensor.device)==2
    output['boxes_3d'].tensor[car]=refined['boxes_3d'].tensor[car]
    output['scores_3d']=baseline['scores_3d'].clone()
    device=observation['bev'].device
    labels=baseline['labels_3d'].to(device)
    select=(labels==2)|(labels==3)
    indices=select.nonzero(as_tuple=False).flatten()
    if len(indices):
        features=extract_evidence(original.tensor.to(device).float()[select],baseline['scores_3d'].to(device).float()[select],labels[select],observation,templates)
        _,quality=quality_reader(features)
        truck=labels[select]==3
        targets=indices[truck].to(output['scores_3d'].device)
        values=(features['scores'][truck]*quality[truck,0].sigmoid()).sqrt()
        output['scores_3d'][targets]=values.to(output['scores_3d'].device)
    return output
