import torch
from torchvision.utils import save_image
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet3d.models.builder import FUSION_LAYERS
import torch.utils.checkpoint as cp
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmdet.core import multi_apply
@FUSION_LAYERS.register_module()
class BackwardProjection(BaseModule):
    def __init__(self,
                bev_h_=100,
                bev_w_=100,
                grid_config=None,
                data_config=None,
                point_cloud_range=None,
                embed_dims=128,
                cross_transformer=None,
                self_transformer=None,
                positional_encoding=None,
                mlp_prior=True,
                with_cp=False,
                freeze_cross=False,
                freeze_self=False,
                gradient_checkpointing=False,
                **kwargs):
        super().__init__()
        
        self.mlp_prior = mlp_prior
        self.with_cp = with_cp
        self.freeze_cross = freeze_cross
        self.freeze_self = freeze_self
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.bev_h = bev_h_
        self.bev_w = bev_w_
        self.real_h = point_cloud_range[3] - point_cloud_range[0]
        self.real_w = point_cloud_range[4] - point_cloud_range[1]
        # assert self.real_h / self.bev_h == grid_config['xbound'][2]
        # assert self.real_w / self.bev_w == grid_config['ybound'][2]
        self.embed_dims = embed_dims
        
        self.data_config = data_config
        self.grid_config = grid_config
        self.point_cloud_range = point_cloud_range
        self.bev_embedding = nn.Embedding(self.bev_h * self.bev_w, self.embed_dims)
        self.positional_encoding = build_positional_encoding(positional_encoding)
        self.cross_transformer = FUSION_LAYERS.build(cross_transformer) if cross_transformer is not None else None
        if self.freeze_cross and self.cross_transformer is not None:
            for param in self.cross_transformer.parameters():
                param.requires_grad = False
        self.self_transformer = FUSION_LAYERS.build(self_transformer) if self_transformer is not None else None
        if self.freeze_self and self.self_transformer is not None:
            for param in self.self_transformer.parameters():
                param.requires_grad = False
        self.grid_length = (self.real_h / self.bev_h, self.real_w / self.bev_w)
        self.bev_coords, self.ref_bev = self.get_voxel_indices()
        if mlp_prior:
            self.mlp_prior = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims//2),
            nn.LayerNorm(self.embed_dims//2),
            nn.LeakyReLU(),
            nn.Linear(self.embed_dims//2, self.embed_dims)
            )
        else:
            self.mlp_prior = None
            self.mask_embed = nn.Embedding(1, self.embed_dims)
    def init_weights(self):
        """Initialize weights of the DeformDETR head."""
        if self.cross_transformer is not None: self.cross_transformer.init_weights()
        if self.self_transformer is not None: self.self_transformer.init_weights()
    
    def get_voxel_indices(self):
        # find specific bev_coords via idx, because we reshape in transformer and hard to find accordingly xy 
        xv, yv = torch.meshgrid(torch.arange(self.bev_h), torch.arange(self.bev_w))
        idx = torch.arange(self.bev_h * self.bev_w)
        bev_coords = torch.cat([xv.reshape(-1, 1), yv.reshape(-1, 1), idx.reshape(-1, 1)], dim=-1)

        ref_bev = torch.cat(
            [(xv.reshape(-1, 1) + 0.5) / self.bev_h, 
             (yv.reshape(-1, 1) + 0.5) / self.bev_w], dim=-1)

        return bev_coords, ref_bev

    def _cross_bev_features(self, *args):
        """Cross-transformer entry with optional activation checkpointing."""
        if self.freeze_cross:
            with torch.no_grad():
                return self.cross_transformer.get_bev_features(*args)
        if ((self.gradient_checkpointing or self.with_cp)
                and self.training and torch.is_grad_enabled()):
            return cp.checkpoint(
                self.cross_transformer.get_bev_features,
                *args, use_reentrant=False)
        return self.cross_transformer.get_bev_features(*args)

    def _diffuse_vox_features(self, imgs, mlvl_feats, bev_queries, bev_h,
                              bev_w, ref_bev, bev_coords, unmasked_idx,
                              cam_params, grid_length, bev_pos, img_metas,
                              prev_bev):
        """Self-transformer entry with optional activation checkpointing."""
        args = (imgs, mlvl_feats, bev_queries, bev_h, bev_w, ref_bev,
                bev_coords, unmasked_idx, cam_params, grid_length, bev_pos,
                img_metas, prev_bev)
        if ((self.gradient_checkpointing or self.with_cp)
                and self.training and torch.is_grad_enabled()):
            return cp.checkpoint(
                self.self_transformer.diffuse_vox_features,
                *args, use_reentrant=False)
        return self.self_transformer.diffuse_vox_features(*args)

    def forward(self, imgs, mlvl_feats, proposal, cam_params, lss_bev=None, img_metas=None, mlvl_dpt_dists=None, backward_bev_mask_logit=None):

        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype, device = mlvl_feats[0].dtype, mlvl_feats[0].device
        
        # depth estimation would bring benefit, here is intialization for queries
        bev_queries = self.bev_embedding.weight.to(dtype)
        bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
        if lss_bev is not None:
            bev_mask_logit_flatten = backward_bev_mask_logit.flatten(2).permute(2, 0, 1)
            lss_bev_flatten = lss_bev.flatten(2).permute(2, 0, 1)
            bev_queries = bev_queries + lss_bev_flatten
            bev_feats_identity = bev_mask_logit_flatten*lss_bev_flatten.clone()

        bev_queries_list = [bev_queries[:,i:i+1,:] for i in range(bs)]
        
        # FRPN force model to focus more on foregroud objects
        if proposal is not None:
            proposal_list = [proposal[i:i+1] for i in range(bs)]
            unmasked_idx_list = [torch.nonzero(p.reshape(-1) > 0).view(-1) for p in proposal_list]
            masked_idx_list = [torch.nonzero(p.reshape(-1) == 0).view(-1) for p in proposal_list]

        # Generate bev postional embeddings for cross and self attention
        bev_pos_cross_attn = self.positional_encoding(torch.zeros((1 , self.bev_h, self.bev_w), device=bev_queries.device).to(dtype)).to(dtype)
        bev_pos_self_attn  = self.positional_encoding(torch.zeros((bs, self.bev_h, self.bev_w), device=bev_queries.device).to(dtype)).to(dtype)
        bev_coords, ref_bev = self.bev_coords.clone(), self.ref_bev.clone()
        seed_feats_list = multi_apply(
            self._cross_bev_features,
            [imgs[i:i+1] for i in range(bs)],
            [[mlvl_feats[0][i:i+1]] for i in range(bs)],
            [[mlvl_dpt_dists[0][i:i+1]] for i in range(bs)],
            bev_queries_list,
            [self.bev_h for _ in range(bs)],
            [self.bev_w for _ in range(bs)],
            [bev_coords for _ in range(bs)],
            [ref_bev for _ in range(bs)],
            unmasked_idx_list,
            cam_params,
            [self.grid_length for _ in range(bs)],
            [bev_pos_cross_attn for _ in range(bs)],
            img_metas)
        seed_feats_list = seed_feats_list[0]

        # Use lss_bev from forward projection with mlp for padding or just mask_embed
        pad_bev_feats_list = []
        for i in range(bs):
            bev_feats_flatten = bev_queries.new_zeros(
                (self.bev_h * self.bev_w, self.embed_dims))
            # bev_feats_flatten = lss_bev_flatten[:,i:i+1,:].reshape(-1, self.embed_dims)
            unmasked_idx = unmasked_idx_list[i]
            masked_idx = masked_idx_list[i]
            if bev_coords.device != bev_feats_flatten.device:
                bev_coords = bev_coords.to(bev_feats_flatten.device)
            seed = seed_feats_list[i].reshape(-1, self.embed_dims)
            bev_feats_flatten = bev_feats_flatten.index_copy(
                0, bev_coords[unmasked_idx, -1], seed)
            if self.mlp_prior is None:
                prior = self.mask_embed.weight.view(
                    1, self.embed_dims).expand(
                        masked_idx.shape[0], self.embed_dims).to(dtype)
            else:
                prior = self.mlp_prior(lss_bev_flatten[masked_idx, i, :])
            if masked_idx.numel() > 0:
                bev_feats_flatten = bev_feats_flatten.index_copy(
                    0, bev_coords[masked_idx, -1], prior)
            pad_bev_feats = bev_feats_flatten.unsqueeze(1).to(dtype) + bev_feats_identity[:, i, :].unsqueeze(1)
            pad_bev_feats_list.append(pad_bev_feats)

        bev_feats_flatten = torch.cat(pad_bev_feats_list, dim=1).contiguous() # [num_queries, bs, dims]

        # combined to do self attention to get bev features
        diffuse_args = (
            imgs, mlvl_feats, bev_feats_flatten, self.bev_h, self.bev_w,
            ref_bev, bev_coords, unmasked_idx, cam_params, self.grid_length,
            bev_pos_self_attn, img_metas, None)
        if self.freeze_self:
            with torch.no_grad():
                final_bev_feats = self._diffuse_vox_features(*diffuse_args)
        else:
            final_bev_feats = self._diffuse_vox_features(*diffuse_args)
        #exit(0)
        return final_bev_feats

