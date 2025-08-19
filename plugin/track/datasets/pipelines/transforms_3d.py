# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MUTR3D (https://github.com/a1600012888/MUTR3D)
# Copyright (c) 2022 MARS Lab. All Rights Reserved.
# ------------------------------------------------------------------------

import numpy as np
import mmcv
# from mmcv import is_tuple_of # (1)
try:
     from mmengine.utils import is_tuple_of  # if available
except Exception:
     def is_tuple_of(seq, expected_type, length=None):
         ok = isinstance(seq, tuple) and all(isinstance(x, expected_type) for x in seq)
         return ok and (length is None or len(seq) == length)

from mmengine.registry import TRANSFORMS  
from mmcv.transforms import BaseTransform

# from mmcv.utils import build_from_cfg # (2)
from mmengine.registry import build_from_cfg

# from mmdet3d.core import VoxelGenerator # (3)
from plugin.track.util.voxel_generator import VoxelGenerator

# from mmdet3d.core.bbox import box_np_ops # (4)
from plugin.track.util import box_np_ops 


# from mmdet.datasets.builder import PIPELINES
# from mmdet.datasets.pipelines import RandomFlip
try:
    # MMDet 2.x (legacy)
    from mmdet.datasets.builder import PIPELINES
except Exception:
    try:
        # MMDet3D 1.x (MMEngine-based)
        from mmdet3d.registry import TRANSFORMS as PIPELINES
    except Exception:
        # MMDet 3.x (MMEngine-based)
        from mmdet.registry import TRANSFORMS as PIPELINES

# --- RandomFlip path moved in MMDet 3.x ---
try:
    # MMDet 2.x
    from mmdet.datasets.pipelines import RandomFlip
except Exception:
    # MMDet 3.x
    from mmdet.datasets.transforms import RandomFlip
import torch

@TRANSFORMS.register_module()
class FormatBundle3DTrack(BaseTransform):
    """Convert images to torch (V,C,H,W) and numpy arrays to tensors."""
    def __init__(self, keys=None):
        self.keys = keys  # kept for compatibility; not strictly needed here

    def transform(self, results):
        imgs = results['img']
        if isinstance(imgs, list):
            tens = []
            for im in imgs:
                if im.ndim == 3:  # HWC -> CHW
                    im = im.transpose(2, 0, 1)
                tens.append(torch.from_numpy(im))
            results['img'] = torch.stack(tens, dim=0)  # [V, C, H, W]
        elif isinstance(imgs, np.ndarray):
            if imgs.ndim == 3:
                imgs = imgs.transpose(2, 0, 1)
            results['img'] = torch.from_numpy(imgs)

        # convert any remaining numpy arrays to tensors
        for k, v in list(results.items()):
            if k == 'img':
                continue
            if isinstance(v, np.ndarray):
                results[k] = torch.from_numpy(v)

        # ensure img_metas-like dict
        meta = results.get('img_metas') or {}
        for mk in ('filename', 'ori_shape', 'img_shape', 'pad_shape',
                   'lidar2img', 'depth2img', 'cam2img',
                   'scale_factor', 'flip',
                   'pcd_horizontal_flip', 'pcd_vertical_flip',
                   'box_mode_3d', 'box_type_3d',
                   'img_norm_cfg', 'pcd_trans', 'sample_idx',
                   'pcd_scale_factor', 'pcd_rotation',
                   'pts_filename', 'transformation_3d_flow',
                   'scene_token'):
            if mk in results:
                meta[mk] = results[mk]
        results['img_metas'] = meta
        return results
    
@TRANSFORMS.register_module()
class Collect3D(BaseTransform):
    """Old-style collector: returns just the requested keys and meta."""
    def __init__(self, keys, meta_keys=()):
        self.keys = keys
        self.meta_keys = meta_keys

    def transform(self, results):
        data = {k: results[k] for k in self.keys if k in results}
        meta = {k: results[k] for k in self.meta_keys if k in results}
        # keep img if present but not explicitly listed
        if 'img' in results and 'img' not in data:
            data['img'] = results['img']
        data['img_metas'] = meta
        return data


@TRANSFORMS.register_module()
class Pad3D(BaseTransform):
    """Pad single or multi-view images in `results['img']`.
    Either `size_divisor` or `size` must be given.
    """
    def __init__(self, size_divisor: int = None, size=None, pad_val: int = 0):
        assert (size_divisor is None) ^ (size is None), \
            'Provide exactly one of `size_divisor` or `size`.'
        self.size_divisor = size_divisor
        self.size = size
        self.pad_val = pad_val

    def _pad_img(self, img):
        h, w = img.shape[:2]
        if self.size is not None:
            th, tw = int(self.size[0]), int(self.size[1])
        else:
            th = int(np.ceil(h / self.size_divisor) * self.size_divisor)
            tw = int(np.ceil(w / self.size_divisor) * self.size_divisor)
        pad_h, pad_w = max(th - h, 0), max(tw - w, 0)
        if (pad_h | pad_w) == 0:
            return img, (h, w)
        if img.ndim == 3:
            pad_cfg = ((0, pad_h), (0, pad_w), (0, 0))
        else:
            pad_cfg = ((0, pad_h), (0, pad_w))
        img = np.pad(img, pad_cfg, mode='constant', constant_values=self.pad_val)
        return img, (th, tw)

    def transform(self, results: dict) -> dict:
        imgs = results.get('img', None)
        if imgs is None:
            # try alternate common keys if your pipeline uses them
            imgs = results.get('imgs', results.get('img_list', None))
        if imgs is None:
            return results  # nothing to do

        if isinstance(imgs, list):
            new_imgs, pad_shapes = [], []
            for im in imgs:
                new_im, (H, W) = self._pad_img(im)
                new_imgs.append(new_im)
                pad_shapes.append((H, W))
            results['img'] = new_imgs
            results['pad_shape'] = pad_shapes
        else:
            new_im, (H, W) = self._pad_img(imgs)
            results['img'] = new_im
            results['pad_shape'] = (H, W)

        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor
        return results



@TRANSFORMS.register_module()
class LoadMultiViewImageFromFilesCustom(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
    """

    def __init__(self, to_float32=False, color_type='unchanged'):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data. \
                Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        filename = results['img_filename']
        img = [mmcv.imread(name, self.color_type) for name in filename]
        if self.to_float32:
            img = [i.astype(np.float32) for i in img]
        results['filename'] = filename
        results['img'] = img
        results['img_shape'] = [i.shape for i in img]
        results['ori_shape'] = [i.shape for i in img]
        # Set initial values for default meta_keys
        results['pad_shape'] = [i.shape for i in img]
        results['scale_factor'] = 1.0
        num_channels = 1 if len(img[0].shape) < 3 else img[0].shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        results['img_fields'] = ['img']
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        return f'{self.__class__.__name__} (to_float32={self.to_float32}, '\
            f"color_type='{self.color_type}')"


@PIPELINES.register_module()
class Normalize3D(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        """
        for key in results.get('img_fields', ['img']):
            results[key] = [mmcv.imnormalize(
                img, self.mean, self.std, self.to_rgb) for img in results[key]]
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str


@PIPELINES.register_module()
class Pad3D(object):
    """Pad the image & mask.
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    Args:
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        for key in results.get('img_fields', ['img']):
            if self.size is not None:
                padded_img = mmcv.impad(
                    results[key], shape=self.size, pad_val=self.pad_val)
            elif self.size_divisor is not None:
                padded_img = [mmcv.impad_to_multiple(
                    img, self.size_divisor, pad_val=self.pad_val) for img in results[key]]
            results[key] = padded_img
        results['img_shape'] = [img.shape for img in padded_img]
        results['img_fixed_size'] = self.size
        results['img_size_divisor'] = self.size_divisor

    def _pad_masks(self, results):
        """Pad masks according to ``results['pad_shape']``."""
        pad_shape = results['pad_shape'][:2]
        for key in results.get('mask_fields', []):
            results[key] = results[key].pad(pad_shape, pad_val=self.pad_val)

    def _pad_seg(self, results):
        """Pad semantic segmentation map according to
        ``results['pad_shape']``."""
        for key in results.get('seg_fields', []):
            results[key] = mmcv.impad(
                results[key], shape=results['pad_shape'][:2])

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        self._pad_masks(results)
        self._pad_seg(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str