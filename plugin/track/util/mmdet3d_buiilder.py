# # Copyright (c) OpenMMLab. All rights reserved.
# import warnings

# from mmdet3d.registry import MODELS

# BACKBONES = MODELS
# NECKS = MODELS
# ROI_EXTRACTORS = MODELS
# SHARED_HEADS = MODELS
# HEADS = MODELS
# LOSSES = MODELS
# DETECTORS = MODELS
# SEGMENTORS = MODELS
# VOXEL_ENCODERS = MODELS
# MIDDLE_ENCODERS = MODELS
# FUSION_LAYERS = MODELS
# SEGMENTORS = MODELS


# def build_backbone(cfg):
#     """Build backbone."""
#     warnings.warn('``build_backbone`` would be deprecated soon, please use '
#                   '``mmdet3d.registry.MODELS.build()`` ')

#     return BACKBONES.build(cfg)


# def build_neck(cfg):
#     """Build neck."""
#     warnings.warn('``build_neck`` would be deprecated soon, please use '
#                   '``mmdet3d.registry.MODELS.build()`` ')

#     return NECKS.build(cfg)


# def build_roi_extractor(cfg):
#     """Build roi extractor."""
#     warnings.warn(
#         '``build_roi_extractor`` would be deprecated soon, please use '
#         '``mmdet3d.registry.MODELS.build()`` ')
#     return ROI_EXTRACTORS.build(cfg)


# def build_shared_head(cfg):
#     """Build shared head."""
#     warnings.warn('``build_shared_head`` would be deprecated soon, please use '
#                   '``mmdet3d.registry.MODELS.build()`` ')
#     return SHARED_HEADS.build(cfg)


# def build_head(cfg):
#     """Build head."""
#     warnings.warn('``build_head`` would be deprecated soon, please use '
#                   '``mmdet3d.registry.MODELS.build()`` ')
#     return MODELS.build(cfg)


# def build_loss(cfg):
#     """Build loss."""
#     warnings.warn('``build_loss`` would be deprecated soon, please use '
#                   '``mmdet3d.registry.MODELS.build()`` ')
#     return LOSSES.build(cfg)


# def build_detector(cfg, train_cfg=None, test_cfg=None):
#     """Build detector."""
#     if train_cfg is not None or test_cfg is not None:
#         warnings.warn(
#             'train_cfg and test_cfg is deprecated, '
#             'please specify them in model', UserWarning)
#     assert cfg.get('train_cfg') is None or train_cfg is None, \
#         'train_cfg specified in both outer field and model field '
#     assert cfg.get('test_cfg') is None or test_cfg is None, \
#         'test_cfg specified in both outer field and model field '
#     if cfg['type'] in DETECTORS._module_dict.keys():
#         return DETECTORS.build(
#             cfg, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))


# def build_segmentor(cfg, train_cfg=None, test_cfg=None):
#     """Build segmentor."""
#     if train_cfg is not None or test_cfg is not None:
#         warnings.warn(
#             'train_cfg and test_cfg is deprecated, '
#             'please specify them in model', UserWarning)
#     assert cfg.get('train_cfg') is None or train_cfg is None, \
#         'train_cfg specified in both outer field and model field '
#     assert cfg.get('test_cfg') is None or test_cfg is None, \
#         'test_cfg specified in both outer field and model field '
#     return SEGMENTORS.build(
#         cfg, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))


# def build_model(cfg, train_cfg=None, test_cfg=None):
#     """A function warpper for building 3D detector or segmentor according to
#     cfg.

#     Should be deprecated in the future.
#     """
#     if cfg.type in ['EncoderDecoder3D']:
#         return build_segmentor(cfg, train_cfg=train_cfg, test_cfg=test_cfg)
#     else:
#         return build_detector(cfg, train_cfg=train_cfg, test_cfg=test_cfg)


# def build_voxel_encoder(cfg):
#     """Build voxel encoder."""
#     warnings.warn('``build_voxel_encoder`` would be deprecated soon, please '
#                   'use ``mmdet3d.registry.MODELS.build()`` ')
#     return VOXEL_ENCODERS.build(cfg)


# def build_middle_encoder(cfg):
#     """Build middle level encoder."""
#     warnings.warn('``build_middle_encoder`` would be deprecated soon, please '
#                   'use ``mmdet3d.registry.MODELS.build()`` ')
#     return MIDDLE_ENCODERS.build(cfg)


# def build_fusion_layer(cfg):
#     """Build fusion layer."""
#     warnings.warn('``build_fusion_layer`` would be deprecated soon, please '
#                   'use ``mmdet3d.registry.MODELS.build()`` ')
#     return FUSION_LAYERS.build(cfg)


# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from mmdet3d.registry import MODELS

# Backward-compat aliases — all point to the single MODELS registry
BACKBONES = MODELS
NECKS = MODELS
ROI_EXTRACTORS = MODELS
SHARED_HEADS = MODELS
HEADS = MODELS
LOSSES = MODELS
DETECTORS = MODELS
SEGMENTORS = MODELS
VOXEL_ENCODERS = MODELS
MIDDLE_ENCODERS = MODELS
FUSION_LAYERS = MODELS


def _deprecate(name: str):
    warnings.warn(
        f'`{name}` is deprecated; use `mmdet3d.registry.MODELS.build(cfg)` instead.',
        DeprecationWarning,
        stacklevel=2,
    )


def build_backbone(cfg):
    _deprecate('build_backbone')
    return BACKBONES.build(cfg)


def build_neck(cfg):
    _deprecate('build_neck')
    return NECKS.build(cfg)


def build_roi_extractor(cfg):
    _deprecate('build_roi_extractor')
    return ROI_EXTRACTORS.build(cfg)


def build_shared_head(cfg):
    _deprecate('build_shared_head')
    return SHARED_HEADS.build(cfg)


def build_head(cfg):
    _deprecate('build_head')
    return HEADS.build(cfg)


def build_loss(cfg):
    _deprecate('build_loss')
    return LOSSES.build(cfg)


def build_detector(cfg, train_cfg=None, test_cfg=None):
    """Build detector via MODELS registry (preferred)."""
    if train_cfg is not None or test_cfg is not None:
        warnings.warn('`train_cfg`/`test_cfg` are deprecated; put them inside `cfg`.', UserWarning)
    if ('train_cfg' in cfg and train_cfg is not None) or ('test_cfg' in cfg and test_cfg is not None):
        raise AssertionError('`train_cfg`/`test_cfg` specified both inside and outside `cfg`.')

    default_args = None
    if train_cfg is not None or test_cfg is not None:
        default_args = dict(train_cfg=train_cfg, test_cfg=test_cfg)

    # Let the registry resolve the class; no manual membership checks.
    return MODELS.build(cfg, default_args=default_args)


def build_segmentor(cfg, train_cfg=None, test_cfg=None):
    if train_cfg is not None or test_cfg is not None:
        warnings.warn('`train_cfg`/`test_cfg` are deprecated; put them inside `cfg`.', UserWarning)
    if ('train_cfg' in cfg and train_cfg is not None) or ('test_cfg' in cfg and test_cfg is not None):
        raise AssertionError('`train_cfg`/`test_cfg` specified both inside and outside `cfg`.')

    default_args = None
    if train_cfg is not None or test_cfg is not None:
        default_args = dict(train_cfg=train_cfg, test_cfg=test_cfg)

    return SEGMENTORS.build(cfg, default_args=default_args)


def build_model(cfg, train_cfg=None, test_cfg=None):
    """Legacy wrapper: dispatch to detector or segmentor."""
    model_type = cfg.get('type') if isinstance(cfg, dict) else getattr(cfg, 'type', None)
    if model_type in ['EncoderDecoder3D']:
        return build_segmentor(cfg, train_cfg=train_cfg, test_cfg=test_cfg)
    return build_detector(cfg, train_cfg=train_cfg, test_cfg=test_cfg)


def build_voxel_encoder(cfg):
    _deprecate('build_voxel_encoder')
    return VOXEL_ENCODERS.build(cfg)


def build_middle_encoder(cfg):
    _deprecate('build_middle_encoder')
    return MIDDLE_ENCODERS.build(cfg)


def build_fusion_layer(cfg):
    _deprecate('build_fusion_layer')
    return FUSION_LAYERS.build(cfg)
