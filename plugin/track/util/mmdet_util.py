import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Union
from mmcv.utils import ext_loader
import torch.distributed as dist
import numpy as np
ext_module = ext_loader.load_ext(
    '_ext', ['nms', 'softnms', 'nms_match', 'nms_rotated', 'nms_quadri'])

from mmdet.registry import Registry
LINEAR_LAYERS = Registry('linear layers')

LINEAR_LAYERS.register_module('Linear', module=nn.Linear)


def build_linear_layer(cfg, *args, **kwargs):
    """Build linear layer.
    Args:
        cfg (None or dict): The linear layer config, which should contain:
            - type (str): Layer type.
            - layer args: Args needed to instantiate an linear layer.
        args (argument list): Arguments passed to the `__init__`
            method of the corresponding linear layer.
        kwargs (keyword arguments): Keyword arguments passed to the `__init__`
            method of the corresponding linear layer.
    Returns:
        nn.Module: Created linear layer.
    """
    if cfg is None:
        cfg_ = dict(type='Linear')
    else:
        if not isinstance(cfg, dict):
            raise TypeError('cfg must be a dict')
        if 'type' not in cfg:
            raise KeyError('the cfg dict must contain the key "type"')
        cfg_ = cfg.copy()

    layer_type = cfg_.pop('type')
    if layer_type not in LINEAR_LAYERS:
        raise KeyError(f'Unrecognized linear type {layer_type}')
    else:
        linear_layer = LINEAR_LAYERS.get(layer_type)

    layer = linear_layer(*args, **kwargs, **cfg_)

    return layer


@LINEAR_LAYERS.register_module(name='NormedLinear')
class NormedLinear(nn.Linear):
    """Normalized Linear Layer.

    Args:
        tempeature (float, optional): Tempeature term. Default to 20.
        power (int, optional): Power term. Default to 1.0.
        eps (float, optional): The minimal value of divisor to
             keep numerical stability. Default to 1e-6.
    """

    def __init__(self, *args, tempearture=20, power=1.0, eps=1e-6, **kwargs):
        super(NormedLinear, self).__init__(*args, **kwargs)
        self.tempearture = tempearture
        self.power = power
        self.eps = eps
        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.weight, mean=0, std=0.01)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)


    def forward(self, x):
        weight_ = self.weight / (
            self.weight.norm(dim=1, keepdim=True).pow(self.power) + self.eps)
        x_ = x / (x.norm(dim=1, keepdim=True).pow(self.power) + self.eps)
        x_ = x_ * self.tempearture

        return F.linear(x_, weight_, self.bias)



def inverse_sigmoid(x, eps=1e-5):
    """Inverse function of sigmoid.

    Args:
        x (Tensor): The tensor to do the
            inverse.
        eps (float): EPS avoid numerical
            overflow. Defaults 1e-5.
    Returns:
        Tensor: The x has passed the inverse
            function of sigmoid, has same
            shape with input.
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)



# def nms_gpu(boxes, scores, thresh, pre_maxsize=None, post_max_size=None):
#     """Nms function with gpu implementation.

#     Args:
#         boxes (torch.Tensor): Input boxes with the shape of [N, 5]
#             ([x1, y1, x2, y2, ry]).
#         scores (torch.Tensor): Scores of boxes with the shape of [N].
#         thresh (int): Threshold.
#         pre_maxsize (int): Max size of boxes before nms. Default: None.
#         post_maxsize (int): Max size of boxes after nms. Default: None.

#     Returns:
#         torch.Tensor: Indexes after nms.
#     """
#     order = scores.sort(0, descending=True)[1]

#     if pre_maxsize is not None:
#         order = order[:pre_maxsize]
#     boxes = boxes[order].contiguous()

#     keep = torch.zeros(boxes.size(0), dtype=torch.long)
#     num_out = iou3d_cuda.nms_gpu(boxes, keep, thresh, boxes.device.index)
#     keep = order[keep[:num_out].cuda(boxes.device)].contiguous()
#     if post_max_size is not None:
#         keep = keep[:post_max_size]
#     return keep


# def nms_normal_gpu(boxes, scores, thresh):
#     """Normal non maximum suppression on GPU.

#     Args:
#         boxes (torch.Tensor): Input boxes with shape (N, 5).
#         scores (torch.Tensor): Scores of predicted boxes with shape (N).
#         thresh (torch.Tensor): Threshold of non maximum suppression.

#     Returns:
#         torch.Tensor: Remaining indices with scores in descending order.
#     """
#     order = scores.sort(0, descending=True)[1]

#     boxes = boxes[order].contiguous()

#     keep = torch.zeros(boxes.size(0), dtype=torch.long)
#     num_out = iou3d_cuda.nms_normal_gpu(boxes, keep, thresh,
#                                         boxes.device.index)
#     return order[keep[:num_out].cuda(boxes.device)].contiguous()

def _xyxyr_to_cxcywhd(boxes_xyxyr: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2, a = boxes_xyxyr.split(1, dim=-1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w  = (x2 - x1).clamp(min=1e-6)
    h  = (y2 - y1).clamp(min=1e-6)
    angle_deg = a * (180.0 / torch.pi)
    return torch.cat([cx, cy, w, h, angle_deg], dim=-1)

def nms_rotated(dets: Tensor,
                scores: Tensor,
                iou_threshold: float,
                labels: Optional[Tensor] = None,
                clockwise: bool = True) -> Tuple[Tensor, Tensor]:
    """Performs non-maximum suppression (NMS) on the rotated boxes according to
    their intersection-over-union (IoU).

    Rotated NMS iteratively removes lower scoring rotated boxes which have an
    IoU greater than iou_threshold with another (higher scoring) rotated box.

    Args:
        dets (torch.Tensor):  Rotated boxes in shape (N, 5).
            They are expected to be in
            (x_ctr, y_ctr, width, height, angle_radian) format.
        scores (torch.Tensor): scores in shape (N, ).
        iou_threshold (float): IoU thresh for NMS.
        labels (torch.Tensor, optional): boxes' label in shape (N,).
        clockwise (bool): flag indicating whether the positive angular
            orientation is clockwise. default True.
            `New in version 1.4.3.`

    Returns:
        tuple: kept dets(boxes and scores) and indice, which is always the
        same data type as the input.
    """
    if dets.shape[0] == 0:
        return dets, None
    if not clockwise:
        flip_mat = dets.new_ones(dets.shape[-1])
        flip_mat[-1] = -1
        dets_cw = dets * flip_mat
    else:
        dets_cw = dets
    multi_label = labels is not None
    if labels is None:
        input_labels = scores.new_empty(0, dtype=torch.int)
    else:
        input_labels = labels
    if dets.device.type in ('npu', 'mlu'):
        order = scores.new_empty(0, dtype=torch.long)
        keep_inds = ext_module.nms_rotated(dets_cw, scores, order, dets_cw,
                                           input_labels, iou_threshold,
                                           multi_label)
        dets = torch.cat((dets[keep_inds], scores[keep_inds].reshape(-1, 1)),
                         dim=1)
        return dets, keep_inds

    if multi_label:
        dets_wl = torch.cat((dets_cw, labels.unsqueeze(1)), 1)  # type: ignore
    else:
        dets_wl = dets_cw
    _, order = scores.sort(0, descending=True)
    dets_sorted = dets_wl.index_select(0, order)

    if torch.__version__ == 'parrots':
        keep_inds = ext_module.nms_rotated(
            dets_wl,
            scores,
            order,
            dets_sorted,
            input_labels,
            iou_threshold=iou_threshold,
            multi_label=multi_label)
    else:
        keep_inds = ext_module.nms_rotated(dets_wl, scores, order, dets_sorted,
                                           input_labels, iou_threshold,
                                           multi_label)
    dets = torch.cat((dets[keep_inds], scores[keep_inds].reshape(-1, 1)),
                     dim=1)
    return dets, keep_inds

def nms_gpu(boxes_xyxyr: torch.Tensor,
            scores: torch.Tensor,
            iou_thr: float,
            pre_maxsize: int = None,
            post_max_size: int = None) -> torch.Tensor:
    """Rotated BEV NMS using mmcv.ops.nms_rotated."""
    order = scores.sort(descending=True).indices
    if pre_maxsize is not None:
        order = order[:pre_maxsize]

    boxes_sel = boxes_xyxyr[order]
    rboxes = _xyxyr_to_cxcywhd(boxes_sel).contiguous()
    # nms_rotated returns (dets, keep_indices)
    _, keep_rel = nms_rotated(rboxes, scores[order], float(iou_thr))
    keep = order[keep_rel]

    if post_max_size is not None:
        keep = keep[:post_max_size]
    return keep


def nms_normal_gpu(boxes_xyxyr: torch.Tensor,
                   scores: torch.Tensor,
                   iou_thr: float) -> torch.Tensor:
    """Axis-aligned BEV NMS by zeroing angle and reusing rotated NMS."""
    boxes0 = boxes_xyxyr.clone()
    boxes0[:, 4] = 0.0  # no rotation
    return nms_gpu(boxes0, scores, iou_thr)


def reduce_mean(tensor):
    """"Obtain the mean of tensor on different GPUs."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    tensor = tensor.clone()
    dist.all_reduce(tensor.div_(dist.get_world_size()), op=dist.ReduceOp.SUM)
    return tensor



def _ensure_rng(rng=None):
    """Return a NumPy RandomState from None/int/RandomState/Generator."""
    if rng is None:
        return np.random.RandomState()
    if isinstance(rng, (int, np.integer)):
        return np.random.RandomState(int(rng))
    if isinstance(rng, np.random.RandomState):
        return rng
    if isinstance(rng, np.random.Generator):  # numpy >= 1.17
        # mimic .rand using uniform
        class _Shim:
            def __init__(self, g): self.g = g
            def rand(self, *shape): return self.g.random(shape)
        return _Shim(rng)
    return rng  # assume compatible

def random_boxes(num=1, scale=1, rng=None):
    """Return (num,4) boxes [x1,y1,x2,y2] with 0<=coords<scale."""
    rng = _ensure_rng(rng)
    tlbr = rng.rand(num, 4).astype(np.float32)

    tl_x = np.minimum(tlbr[:, 0], tlbr[:, 2])
    tl_y = np.minimum(tlbr[:, 1], tlbr[:, 3])
    br_x = np.maximum(tlbr[:, 0], tlbr[:, 2])
    br_y = np.maximum(tlbr[:, 1], tlbr[:, 3])

    tlbr[:, 0] = tl_x * scale
    tlbr[:, 1] = tl_y * scale
    tlbr[:, 2] = br_x * scale
    tlbr[:, 3] = br_y * scale

    boxes = torch.from_numpy(tlbr)
    # Optional: avoid zero-area boxes
    eps = torch.finfo(boxes.dtype).eps
    boxes[:, 2] = torch.clamp(boxes[:, 2], min=boxes[:, 0] + eps)
    boxes[:, 3] = torch.clamp(boxes[:, 3], min=boxes[:, 1] + eps)
    return boxes

