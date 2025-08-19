# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from PETR (https://github.com/megvii-research/PETR)
# Copyright (c) 2022 Megvii Inc. All Rights Reserved.
# ------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Conv2d, Linear
from plugin.track.util.mmcv_util_misc import bias_init_with_prob
from mmcv.cnn.bricks.transformer import build_positional_encoding
# from mmcv.runner import force_fp32
from plugin.track.util.fp16_utils import force_fp32

# from mmdet.models.utils import build_transformer
# from mmdet.models import HEADS


# from mmcv.runner import force_fp32, auto_fp16
from plugin.track.util.fp16_utils import auto_fp16, force_fp32
from mmcv.cnn import Linear, build_activation_layer
from mmcv.cnn.bricks.transformer import build_positional_encoding

# from mmdet.models.utils import build_transformer
# try:
#     # MMDet 2.20+ kept it here:
#     from mmdet.models.utils.transformer import build_transformer as _build_tf
#     def build_transformer(cfg):  # noqa: D401
#         """Build transformer (MMDet 2.x)."""
#         return _build_tf(cfg)
# except Exception:
#     try:
#         # Some 2.x releases exposed it here:
#         from mmdet.models.utils import build_transformer as _build_tf
#         def build_transformer(cfg):
#             return _build_tf(cfg)
#     except Exception:
#         # MMDet 3.x: use the unified MODELS registry
#         try:
#             from mmdet.registry import MODELS as MODELS2D
#         except Exception:
#             # Very defensive fallback (shouldn't be needed in practice)
#             from mmengine.registry import Registry
#             MODELS = Registry('models')

#         def build_transformer(cfg):
#             """Build transformer via MMDet 3.x registry."""
#             return MODELS.build(cfg)

from mmdet3d.registry import MODELS as MODELS3D  
  
def build_transformer(cfg):
    """Build a transformer without clobbering the 3D registry.
    Tries MMDet 2.x helpers first, then falls back to MMDet 3.x registry.
    """
    # --- MMDet 2.x preferred locations ---
    try:
        from mmdet.models.utils.transformer import build_transformer as _build_tf
        return _build_tf(cfg)
    except Exception:
        pass

    try:
        from mmdet.models.utils import build_transformer as _build_tf
        return _build_tf(cfg)
    except Exception:
        pass

    # --- MMDet 3.x: use the 2D MODELS registry explicitly ---
    try:
        from mmdet.registry import MODELS as MODELS2D
        return MODELS2D.build(cfg)
    except Exception as e:
        raise ImportError(
            'Could not locate MMDet build_transformer (2.x) nor mmdet.registry.MODELS (3.x). '
            'Please ensure a compatible MMDet is installed.'
        ) from e

from mmdet.models.dense_heads.anchor_free_head import AnchorFreeHead
# from mmdet.models.utils.transformer import inverse_sigmoid
from plugin.track.util.mmdet_util import inverse_sigmoid
import numpy as np
import math
# from mmdet.models.utils import NormedLinear
from plugin.track.util.mmdet_util import NormedLinear

def pos2posemb3d(pos, num_pos_feats=128, temperature=10000):
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_z = pos[..., 2, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_z = torch.stack((pos_z[..., 0::2].sin(), pos_z[..., 1::2].cos()), dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x, pos_z), dim=-1)
    return posemb

# @HEADS.register_module()
@MODELS3D.register_module(name='PETRAssoTrackingHead')
class PETRAssoTrackingHead(AnchorFreeHead):
    """Implements the DETR transformer head.
    See `paper: End-to-End Object Detection with Transformers
    <https://arxiv.org/pdf/2005.12872>`_ for details.
    Args:
        num_classes (int): Number of categories excluding the background.
        in_channels (int): Number of channels in the input feature map.
        num_query (int): Number of query in Transformer.
        num_reg_fcs (int, optional): Number of fully-connected layers used in
            `FFN`, which is then used for the regression head. Default 2.
        transformer (obj:`mmcv.ConfigDict`|dict): Config for transformer.
            Default: None.
        sync_cls_avg_factor (bool): Whether to sync the avg_factor of
            all ranks. Default to False.
        positional_encoding (obj:`mmcv.ConfigDict`|dict):
            Config for position encoding.
        loss_cls (obj:`mmcv.ConfigDict`|dict): Config of the
            classification loss. Default `CrossEntropyLoss`.
        loss_bbox (obj:`mmcv.ConfigDict`|dict): Config of the
            regression loss. Default `L1Loss`.
        loss_iou (obj:`mmcv.ConfigDict`|dict): Config of the
            regression iou loss. Default `GIoULoss`.
        tran_cfg (obj:`mmcv.ConfigDict`|dict): Training config of
            transformer head.
        test_cfg (obj:`mmcv.ConfigDict`|dict): Testing config of
            transformer head.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """
    _version = 2
    def __init__(self,
                 num_classes,
                 in_channels,
                 loss_cls=dict(type='mmdet.FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=2.0),
                 loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.25),
                 bbox_coder=dict(type='mmdet.DistancePointBBoxCoder'),  # 
                 num_reg_fcs=2,
                 transformer=None,
                 positional_encoding=dict(
                     type='SinePositionalEncoding',
                     num_feats=128,
                     normalize=True),
                 pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                 train_cfg=dict(
                     assigner=dict(
                         type='HungarianAssigner',
                         cls_cost=dict(type='ClassificationCost', weight=1.),
                         reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                         iou_cost=dict(
                             type='IoUCost', iou_mode='giou', weight=2.0))),
                 test_cfg=dict(max_per_img=100),
                 with_position=True,
                 with_multiview=False,
                 depth_step=0.8,
                 depth_num=64,
                 LID=False,
                 depth_start = 1,
                 position_range=[-65, -65, -8.0, 65, 65, 8.0],
                 init_cfg=None,
                 normedlinear=False,
                 **kwargs):
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since it brings inconvenience when the initialization of
        # `AnchorFreeHead` is called.
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 10

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_reg_fcs = num_reg_fcs
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.embed_dims = 256
        self.depth_step = depth_step
        self.depth_num = depth_num
        self.position_dim = 3 * self.depth_num
        self.position_range = position_range
        self.LID = LID
        self.depth_start = depth_start
        self.position_level = 0
        self.with_position = with_position
        self.with_multiview = with_multiview
        assert 'num_feats' in positional_encoding
        num_feats = positional_encoding['num_feats']
        assert num_feats * 2 == self.embed_dims, 'embed_dims should' \
            f' be exactly 2 times of num_feats. Found {self.embed_dims}' \
            f' and {num_feats}.'
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.num_pred = 6
        self.normedlinear = normedlinear
        super(PETRAssoTrackingHead, self).__init__(num_classes, 
                                                   in_channels, 
                                                   loss_cls=loss_cls,
                                                    loss_bbox=loss_bbox,
                                                    bbox_coder=bbox_coder,
                                                    init_cfg = init_cfg)

        # self.loss_cls = build_loss(loss_cls)
        # self.loss_bbox = build_loss(loss_bbox)
        # self.loss_iou = build_loss(loss_iou)

        # if self.loss_cls.use_sigmoid:
        #     self.cls_out_channels = num_classes
        # else:
        #     self.cls_out_channels = num_classes + 1
        # self.activate = build_activation_layer(self.act_cfg)
        # if self.with_multiview or not self.with_position:
        #     self.positional_encoding = build_positional_encoding(
        #         positional_encoding)
        self.positional_encoding = build_positional_encoding(
                positional_encoding)
        self.transformer = build_transformer(transformer)
        # self.code_weights = nn.Parameter(torch.tensor(
        #     self.code_weights, requires_grad=False), requires_grad=False)
        # self.bbox_coder = build_bbox_coder(bbox_coder)
        self.pc_range = pc_range
        self._init_layers()

    def _init_layers(self):
        """Initialize layers of the transformer head."""
        if self.with_position:
            self.input_proj = Conv2d(
                self.in_channels, self.embed_dims, kernel_size=1)
        else:
            self.input_proj = Conv2d(
                self.in_channels, self.embed_dims, kernel_size=1)

        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        if self.normedlinear:
            cls_branch.append(NormedLinear(self.embed_dims, self.cls_out_channels))
        else:
            cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size))
        reg_branch = nn.Sequential(*reg_branch)

        # direction_branch = []
        # for _ in range(self.num_reg_fcs):
        #     direction_branch.append(Linear(self.embed_dims, self.embed_dims))
        #     # reg_branch.append(nn.LayerNorm(self.embed_dims))
        #     direction_branch.append(nn.ReLU())
        # direction_branch.append(Linear(self.embed_dims, self.code_size[1]))
        # direction_branch = nn.Sequential(*direction_branch)

        # # branch for velocity prediction
        # velo_branch = []
        # for _ in range(self.num_reg_fcs):
        #     velo_branch.append(Linear(self.embed_dims, self.embed_dims))
        #     # reg_branch.append(nn.LayerNorm(self.embed_dims))
        #     velo_branch.append(nn.ReLU())
        # velo_branch.append(Linear(self.embed_dims, self.code_size[2]))
        # velo_branch = nn.Sequential(*velo_branch)

        asso_branch = []
        for _ in range(self.num_reg_fcs):
            asso_branch.append(Linear(self.embed_dims, self.embed_dims))
            asso_branch.append(nn.LayerNorm(self.embed_dims))
            asso_branch.append(nn.ReLU(inplace=True))
        asso_branch.append(Linear(self.embed_dims, 1))
        asso_branch = nn.Sequential(*asso_branch)

        self.cls_branches = nn.ModuleList(
            [fc_cls for _ in range(self.num_pred)])
        self.reg_branches = nn.ModuleList(
            [reg_branch for _ in range(self.num_pred)])
        # self.direction_branches = nn.ModuleList(
        #     [direction_branch for _ in range(self.num_pred)])
        # self.velo_branches = nn.ModuleList(
        #     [velo_branch for _ in range(self.num_pred)])
        self.asso_branches = nn.ModuleList(
            [asso_branch for _ in range(self.num_pred)])

        if self.with_multiview:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(self.embed_dims*3//2, self.embed_dims*4, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims*4, self.embed_dims, kernel_size=1, stride=1, padding=0),
            )
        else:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=1, stride=1, padding=0),
            )

        if self.with_position:
            self.position_encoder = nn.Sequential(
                nn.Conv2d(self.position_dim, self.embed_dims*4, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims*4, self.embed_dims, kernel_size=1, stride=1, padding=0),
            )

    def init_weights(self):
        """Initialize weights of the transformer head."""
        # The initialization for transformer is important
        self.transformer.init_weights()
        # nn.init.uniform_(self.reference_points.weight.data, 0, 1)
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)

    def position_embeding(self, img_feats, img_metas, masks=None):
        eps = 1e-5
        B, N, C, H, W = img_feats[self.position_level].shape
        device = img_feats[self.position_level].device
        # Robustly get padded image size
        pad_h, pad_w = H, W
        try:
            meta0 = img_metas[0] if isinstance(img_metas, list) and len(img_metas) > 0 else (
                img_metas if isinstance(img_metas, dict) else None)
            if meta0 is not None:
                pad_shape = meta0.get('pad_shape', None)
                # pad_shape may be [[(H,W,C) x N]] or [(H,W)]
                if isinstance(pad_shape, list) and len(pad_shape) > 0:
                    first = pad_shape[0]
                    if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (list, tuple, torch.Tensor)):
                        hwc = first[0]
                    else:
                        hwc = first
                    # hwc could be [H,W,C] or (H,W)
                    if isinstance(hwc, torch.Tensor):
                        # when given as [H,W,C] as Tensor scalars
                        if hwc.numel() >= 2:
                            pad_h, pad_w = hwc.flatten()[0], hwc.flatten()[1]
                    elif isinstance(hwc, (list, tuple)) and len(hwc) >= 2:
                        pad_h, pad_w = hwc[0], hwc[1]
        except Exception:
            pad_h, pad_w = H, W
        # Ensure scalars are Python numbers
        H_i = int(H) if not isinstance(H, int) else H
        W_i = int(W) if not isinstance(W, int) else W
        try:
            pad_h_i = int(pad_h)
        except Exception:
            pad_h_i = H_i
        try:
            pad_w_i = int(pad_w)
        except Exception:
            pad_w_i = W_i

        coords_h = torch.arange(H_i, device=device, dtype=torch.float32) * float(pad_h_i) / float(H_i)
        coords_w = torch.arange(W_i, device=device, dtype=torch.float32) * float(pad_w_i) / float(W_i)

        if self.LID:
            index  = torch.arange(start=0, end=self.depth_num, step=1, device=device).float()
            index_1 = index + 1
            bin_size = (self.position_range[3] - self.depth_start) / (self.depth_num * (1 + self.depth_num))
            coords_d = self.depth_start + bin_size * index * index_1
        else:
            index  = torch.arange(start=0, end=self.depth_num, step=1, device=device).float()
            bin_size = (self.position_range[3] - self.depth_start) / self.depth_num
            coords_d = self.depth_start + bin_size * index

        D = coords_d.shape[0]
        # Explicit indexing to avoid warnings and ensure W,H,D ordering
        gw, gh, gd = torch.meshgrid(coords_w, coords_h, coords_d, indexing='ij')
        coords = torch.stack([gw, gh, gd]).permute(1, 2, 3, 0) # W, H, D, 3
        coords = torch.cat((coords, torch.ones_like(coords[..., :1])), -1)
        coords[..., :2] = coords[..., :2] * torch.maximum(coords[..., 2:3], torch.ones_like(coords[..., 2:3])*eps)

        # Normalize img_metas to a list of dicts with batch dimension
        if isinstance(img_metas, dict):
            img_metas_iter = [img_metas]
        else:
            img_metas_iter = img_metas

        def _to_tensor_matrix(m):
            if torch.is_tensor(m):
                t = m
            elif isinstance(m, np.ndarray):
                t = torch.from_numpy(m)
            elif isinstance(m, (list, tuple)):
                row_tensors = []
                for row in m:
                    if torch.is_tensor(row):
                        row_t = row
                    elif isinstance(row, np.ndarray):
                        row_t = torch.from_numpy(row)
                    else:
                        row_t = torch.tensor(row, dtype=torch.float32)
                    row_tensors.append(row_t.to(dtype=torch.float32))
                t = torch.stack(row_tensors, dim=0)
            else:
                t = torch.tensor(m, dtype=torch.float32)
            return t.to(device=device, dtype=torch.float32)

        def _normalize_lidar2img_list(l2i_obj, expect_n):
            # Returns list of length expect_n with 4x4 matrices
            # Cases: list of len N, list with single element wrapping N, tensor of shape (N,4,4)
            if torch.is_tensor(l2i_obj):
                t = l2i_obj
                if t.ndim == 3 and t.size(0) == expect_n:
                    return [t[j] for j in range(expect_n)]
                if t.ndim == 2 and t.shape[-2:] == (4, 4):
                    return [t]
                if t.ndim == 3 and t.size(0) == 1 and expect_n > 1:
                    # ambiguous; repeat as fallback
                    return [t[0] for _ in range(expect_n)]
            if isinstance(l2i_obj, (list, tuple)):
                if len(l2i_obj) == expect_n and not isinstance(l2i_obj[0], (list, tuple)):
                    return list(l2i_obj)
                if len(l2i_obj) == 1:
                    inner = l2i_obj[0]
                    if torch.is_tensor(inner) and inner.ndim == 3 and inner.size(0) == expect_n:
                        return [inner[j] for j in range(expect_n)]
                    if isinstance(inner, (list, tuple)) and len(inner) == expect_n:
                        return list(inner)
            # Fallback: wrap as single
            return [l2i_obj]

        img2lidars = []
        for img_meta in img_metas_iter:
            lidar2img_obj = img_meta['lidar2img']
            l2i_list = _normalize_lidar2img_list(lidar2img_obj, N)
            if len(l2i_list) != N:
                # DEBUG: warn once
                if not hasattr(self, '_warned_l2i_len'):
                    print(f'DBG L2I: normalized length {len(l2i_list)} but expected {N}')
                    self._warned_l2i_len = True
            cam_inverses = []
            for i_cam in range(min(len(l2i_list), N)):
                mat_t = _to_tensor_matrix(l2i_list[i_cam])
                cam_inverses.append(torch.inverse(mat_t))
            # If we got fewer than N, repeat last
            while len(cam_inverses) < N:
                cam_inverses.append(cam_inverses[-1])
            img2lidars.append(torch.stack(cam_inverses, dim=0))
        img2lidars = torch.stack(img2lidars, dim=0)  # (B, N, 4, 4)

        coords = coords.view(1, 1, W, H, D, 4, 1).repeat(B, N, 1, 1, 1, 1, 1)
        img2lidars = img2lidars.view(B, N, 1, 1, 1, 4, 4).repeat(1, 1, W, H, D, 1, 1)
        coords3d = torch.matmul(img2lidars, coords).squeeze(-1)[..., :3]
        coords3d[..., 0:1] = (coords3d[..., 0:1] - self.position_range[0]) / (self.position_range[3] - self.position_range[0])
        coords3d[..., 1:2] = (coords3d[..., 1:2] - self.position_range[1]) / (self.position_range[4] - self.position_range[1])
        coords3d[..., 2:3] = (coords3d[..., 2:3] - self.position_range[2]) / (self.position_range[5] - self.position_range[2])

        coords_mask = (coords3d > 1.0) | (coords3d < 0.0) 
        coords_mask = coords_mask.flatten(-2).sum(-1) > (D * 0.5)
        coords_mask = masks | coords_mask.permute(0, 1, 3, 2)
        coords3d = coords3d.permute(0, 1, 4, 5, 3, 2).contiguous().view(B*N, -1, H, W)
        coords3d = inverse_sigmoid(coords3d)
        coords_position_embeding = self.position_encoder(coords3d)
        
        return coords_position_embeding.view(B, N, self.embed_dims, H, W), coords_mask

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """load checkpoints."""
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since `AnchorFreeHead._load_from_state_dict` should not be
        # called here. Invoking the default `Module._load_from_state_dict`
        # is enough.

        # Names of some parameters in has been changed.
        version = local_metadata.get('version', None)
        if (version is None or version < 2) and self.__class__ is PETRAssoTrackingHead:
            convert_dict = {
                '.self_attn.': '.attentions.0.',
                # '.ffn.': '.ffns.0.',
                '.multihead_attn.': '.attentions.1.',
                '.decoder.norm.': '.decoder.post_norm.'
            }
            state_dict_keys = list(state_dict.keys())
            for k in state_dict_keys:
                for ori_key, convert_key in convert_dict.items():
                    if ori_key in k:
                        convert_key = k.replace(ori_key, convert_key)
                        state_dict[convert_key] = state_dict[k]
                        del state_dict[k]

        super(AnchorFreeHead,
              self)._load_from_state_dict(state_dict, prefix, local_metadata,
                                          strict, missing_keys,
                                          unexpected_keys, error_msgs)
    def loss_by_feat(self, *args, **kwargs):
        """Not used by ADA-Track (training handled at tracker/criterion level)."""
        # Return an empty dict to satisfy the interface.
        return {}

    def predict_by_feat(self, *args, **kwargs):
        """Not used by ADA-Track (inference handled by tracker calling head.forward)."""
        # Raise to catch accidental calls via generic MMDet evaluators.
        raise RuntimeError(
            'PETRAssoTrackingHead.predict_by_feat is not used in ADA-Track. '
            'Inference calls head(...) directly from the tracker.'
        )
    
    def forward(self, mlvl_feats, radar_feats,
                query_embeds, ref_points, ref_size, img_metas, track_mask, track_logits, **kwargs):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        
        x = mlvl_feats[0]
        batch_size, num_cams = x.size(0), x.size(1)
        
        # Safe access to img_metas structure
        try:
            if isinstance(img_metas, list) and len(img_metas) > 0:
                if isinstance(img_metas[0], dict) and 'pad_shape' in img_metas[0]:
                    input_img_h, input_img_w, _ = img_metas[0]['pad_shape'][0]
                else:
                    # Fallback: use default values or extract from tensor shape
                    input_img_h, input_img_w = x.shape[-2], x.shape[-1]
            else:
                # Fallback: use default values or extract from tensor shape
                input_img_h, input_img_w = x.shape[-2], x.shape[-1]
        except (KeyError, IndexError, TypeError):
            # Fallback: use default values or extract from tensor shape
            input_img_h, input_img_w = x.shape[-2], x.shape[-1]
        
        masks = x.new_ones(
            (batch_size, num_cams, input_img_h, input_img_w))
        for img_id in range(batch_size):
            for cam_id in range(num_cams):
                try:
                    if isinstance(img_metas, list) and len(img_metas) > img_id:
                        if isinstance(img_metas[img_id], dict) and 'img_shape' in img_metas[img_id]:
                            img_h, img_w, _ = img_metas[img_id]['img_shape'][cam_id]
                        else:
                            img_h, img_w = input_img_h, input_img_w
                    else:
                        img_h, img_w = input_img_h, input_img_w
                except (KeyError, IndexError, TypeError):
                    img_h, img_w = input_img_h, input_img_w
                masks[img_id, cam_id, :img_h, :img_w] = 0
        x = self.input_proj(x.flatten(0,1))
        x = x.view(batch_size, num_cams, *x.shape[-3:])
        # interpolate masks to have the same spatial shape with x
        masks = F.interpolate(
            masks, size=x.shape[-2:]).to(torch.bool)

        if self.with_position:
            # DEBUG: print meta once
            if not hasattr(self, '_printed_meta'):
                try:
                    meta0 = img_metas[0] if isinstance(img_metas, list) else img_metas
                    pad_shape_dbg = meta0.get('pad_shape', None)
                    img_shape_dbg = meta0.get('img_shape', None)
                    lidar2img_dbg = meta0.get('lidar2img', None)
                    print('DBG META: pad_shape[0]=', pad_shape_dbg)
                    print('DBG META: img_shape[0]=', img_shape_dbg)
                    print('DBG META: lidar2img len=', (len(lidar2img_dbg) if lidar2img_dbg is not None else None))
                except Exception as e:
                    print('DBG META error:', e)
                self._printed_meta = True
            coords_position_embeding, _ = self.position_embeding(mlvl_feats, img_metas, masks)
            pos_embed = coords_position_embeding
            if self.with_multiview:
                sin_embed = self.positional_encoding(masks)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0, 1)).view(x.size())
                pos_embed = pos_embed + sin_embed
            else:
                pos_embeds = []
                for i in range(num_cams):
                    xy_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(xy_embed.unsqueeze(1))
                sin_embed = torch.cat(pos_embeds, 1)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0, 1)).view(x.size())
                pos_embed = pos_embed + sin_embed
        else:
            if self.with_multiview:
                pos_embed = self.positional_encoding(masks)
                pos_embed = self.adapt_pos3d(pos_embed.flatten(0, 1)).view(x.size())
            else:
                pos_embeds = []
                for i in range(num_cams):
                    pos_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(pos_embed.unsqueeze(1))
                pos_embed = torch.cat(pos_embeds, 1)

        # reference_points = self.reference_points.weight
        # query_embeds = self.query_embedding(pos2posemb3d(reference_points))
        # reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1) #.sigmoid()

        outs_dec, _, inter_edge_index, inter_edge_attr = \
                      self.transformer(x, masks, query_embeds, pos_embed, 
                                       ref_points=ref_points,
                                       track_mask=track_mask, 
                                       reg_branches=self.reg_branches,
                                       cls_branches=self.cls_branches,
                                    #    direction_branches=self.direction_branches,
                                    #    velo_branches=self.velo_branches,
                                       pc_range=self.pc_range,
                                       **kwargs)
        outs_dec = torch.nan_to_num(outs_dec)

        outputs_classes = []
        outputs_coords = []
        output_affinities = []
        for lvl in range(outs_dec.shape[0]):
            reference = inverse_sigmoid(ref_points.clone())
            assert reference.shape[-1] == 3
            outputs_class = self.cls_branches[lvl](outs_dec[lvl])
            tmp = self.reg_branches[lvl](outs_dec[lvl])
            # direction_pred = self.direction_branches[lvl](outs_dec[lvl])
            # velo_pred = self.velo_branches[lvl](outs_dec[lvl])

            tmp[..., 0:2] += reference[..., 0:2]
            tmp[..., 0:2] = tmp[..., 0:2].sigmoid()
            tmp[..., 4:5] += reference[..., 2:3]
            tmp[..., 4:5] = tmp[..., 4:5].sigmoid()

            # last level
            if lvl == outs_dec.shape[0] - 1:
                last_reference_points = torch.cat((tmp[..., 0:2], tmp[..., 4:5]), dim=-1)

            # outputs_coord = torch.cat([tmp, direction_pred, velo_pred], dim=2)
            outputs_coord = tmp
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

            if track_mask is not None:
                outputs_affinity = self.asso_branches[lvl](inter_edge_attr[lvl])
                output_affinities.append(outputs_affinity)

        all_cls_scores = torch.stack(outputs_classes)
        all_bbox_preds = torch.stack(outputs_coords)

        all_bbox_preds[..., 0:1] = (all_bbox_preds[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])
        all_bbox_preds[..., 1:2] = (all_bbox_preds[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])
        all_bbox_preds[..., 4:5] = (all_bbox_preds[..., 4:5] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])

        # record the query features for the next frame
        # pick the results from the last decoder
        last_query_feats = outs_dec[-1]

        return all_cls_scores, all_bbox_preds, output_affinities, inter_edge_index, \
            last_query_feats, last_reference_points

    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           gt_labels,
                           gt_bboxes,
                           gt_bboxes_ignore=None):
        pass

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None):
        pass

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None):
        pass
    
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             preds_dicts,
             gt_bboxes_ignore=None):
        pass

    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        pass