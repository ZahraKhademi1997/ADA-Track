# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MUTR3D (https://github.com/a1600012888/MUTR3D)
# Copyright (c) 2022 MARS Lab. All Rights Reserved.
# ------------------------------------------------------------------------

import random
import warnings

import numpy as np
from plugin.track.util.t_util import get_root_logger
import torch
# from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
try:
     from mmcv.parallel import MMDataParallel, MMDistributedDataParallel  # old MMCV 1.x
except Exception:
     from torch.nn.parallel import DataParallel as MMDataParallel
     from torch.nn.parallel import DistributedDataParallel as MMDistributedDataParallel
     
# from mmcv.runner import (HOOKS, DistSamplerSeedHook, EpochBasedRunner,
#                          Fp16OptimizerHook, OptimizerHook, build_optimizer,
#                          build_runner)

from mmengine.hooks import DistSamplerSeedHook
from mmengine.registry import HOOKS
from mmengine.runner import Runner
from mmengine.optim import build_optim_wrapper
from mmengine import build_runner_from_cfg

from plugin.track.util.t_util import Fp16OptimizerHook, OptimizerHook

# from mmcv.utils import build_from_cfg
from mmengine.registry import build_from_cfg


# from mmdet.datasets import (build_dataloader, build_dataset,
#                             replace_ImageToTensor)
from mmdet3d.registry import DATASETS  # MMEngine registry
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data._utils.collate import default_collate
import copy
import warnings

def replace_ImageToTensor(pipelines):
    """Replace the ImageToTensor transform in a data pipeline to
    DefaultFormatBundle, which is normally useful in batch inference.

    Args:
        pipelines (list[dict]): Data pipeline configs.

    Returns:
        list: The new pipeline list with all ImageToTensor replaced by
            DefaultFormatBundle.

    Examples:
        >>> pipelines = [
        ...    dict(type='LoadImageFromFile'),
        ...    dict(
        ...        type='MultiScaleFlipAug',
        ...        img_scale=(1333, 800),
        ...        flip=False,
        ...        transforms=[
        ...            dict(type='Resize', keep_ratio=True),
        ...            dict(type='RandomFlip'),
        ...            dict(type='Normalize', mean=[0, 0, 0], std=[1, 1, 1]),
        ...            dict(type='Pad', size_divisor=32),
        ...            dict(type='ImageToTensor', keys=['img']),
        ...            dict(type='Collect', keys=['img']),
        ...        ])
        ...    ]
        >>> expected_pipelines = [
        ...    dict(type='LoadImageFromFile'),
        ...    dict(
        ...        type='MultiScaleFlipAug',
        ...        img_scale=(1333, 800),
        ...        flip=False,
        ...        transforms=[
        ...            dict(type='Resize', keep_ratio=True),
        ...            dict(type='RandomFlip'),
        ...            dict(type='Normalize', mean=[0, 0, 0], std=[1, 1, 1]),
        ...            dict(type='Pad', size_divisor=32),
        ...            dict(type='DefaultFormatBundle'),
        ...            dict(type='Collect', keys=['img']),
        ...        ])
        ...    ]
        >>> assert expected_pipelines == replace_ImageToTensor(pipelines)
    """
    pipelines = copy.deepcopy(pipelines)
    for i, pipeline in enumerate(pipelines):
        if pipeline['type'] == 'MultiScaleFlipAug':
            assert 'transforms' in pipeline
            pipeline['transforms'] = replace_ImageToTensor(
                pipeline['transforms'])
        elif pipeline['type'] == 'ImageToTensor':
            warnings.warn(
                '"ImageToTensor" pipeline is replaced by '
                '"DefaultFormatBundle" for batch inference. It is '
                'recommended to manually replace it in the test '
                'data pipeline in your config file.', UserWarning)
            pipelines[i] = {'type': 'DefaultFormatBundle'}
    return pipelines

def build_dataset(cfg):
    """Build a dataset from its cfg dict via MMEngine registry."""
    # print(f"🔍 Building dataset with config: {cfg}")
    dataset = DATASETS.build(cfg)
    # print(f"🔍 Dataset built: {type(dataset)}")
    # print(f"🔍 Dataset file: {dataset.__class__.__module__}")
    return dataset

def custom_collate_fn(batch):
    """Custom collate function to handle DataContainer objects and other edge cases."""
    from plugin.track.util.data_container import DataContainer
    
    if not batch:
        return batch
    
    elem = batch[0]
    if isinstance(elem, dict):
        return {key: custom_collate_fn([d[key] for d in batch]) for key in elem}
    elif isinstance(elem, DataContainer):
        if elem.stack:
            # Stack the data if stack=True
            data = [item.data for item in batch]
            if isinstance(data[0], torch.Tensor):
                return DataContainer(torch.stack(data), stack=elem.stack, 
                                   padding_value=elem.padding_value, 
                                   cpu_only=elem.cpu_only, 
                                   pad_dims=elem.pad_dims)
            else:
                return DataContainer(data, stack=elem.stack, 
                                   padding_value=elem.padding_value, 
                                   cpu_only=elem.cpu_only, 
                                   pad_dims=elem.pad_dims)
        else:
            # Don't stack if stack=False
            return DataContainer([item.data for item in batch], stack=elem.stack, 
                               padding_value=elem.padding_value, 
                               cpu_only=elem.cpu_only, 
                               pad_dims=elem.pad_dims)
    elif isinstance(elem, (int, float, str, bool, type(None))):
        # For primitive types, just return the list
        return batch
    elif isinstance(elem, type):
        # For type objects, just return the list
        return batch
    elif isinstance(elem, list):
        # For lists, try to collate each element
        try:
            return [custom_collate_fn([b[i] for b in batch]) for i in range(len(elem))]
        except:
            # If that fails, just return the list
            return batch
    else:
        # For other types, try default collate, but fall back to list if it fails
        try:
            return torch.utils.data.dataloader.default_collate(batch)
        except:
            # If default collate fails, just return the batch as a list
            return batch


def build_dataloader(dataset,
                     samples_per_gpu=1,
                     workers_per_gpu=2,
                     dist=False,
                     shuffle=False,
                     seed=None):
    """Simple PyTorch DataLoader wrapper matching old signature."""
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(
        dataset,
        batch_size=samples_per_gpu,
        num_workers=workers_per_gpu,
        sampler=sampler,
        collate_fn=custom_collate_fn,
        pin_memory=True,
        persistent_workers=(workers_per_gpu > 0),
        drop_last=False,
    )
# from mmdet.utils import get_root_logger
from mmengine.logging import MMLogger
# from mmdet.core import DistEvalHook, EvalHook
from mmengine.registry import HOOKS
from mmengine.hooks import Hook

class EvalHook(Hook):
    """Evaluation hook.

    Attributes:
        dataloader (DataLoader): A PyTorch dataloader.
        interval (int): Evaluation interval (by epochs). Default: 1.
    """

    def __init__(self, dataloader, interval=1, **eval_kwargs):
        if not isinstance(dataloader, DataLoader):
            raise TypeError('dataloader must be a pytorch DataLoader, but got'
                            f' {type(dataloader)}')
        self.dataloader = dataloader
        self.interval = interval
        self.eval_kwargs = eval_kwargs

    def after_train_epoch(self, runner):
        if not self.every_n_epochs(runner, self.interval):
            return
        # from mmdet.apis import single_gpu_test
        from plugin.track.util.apis_test import single_gpu_test
        results = single_gpu_test(runner.model, self.dataloader, show=False)
        self.evaluate(runner, results)

    def evaluate(self, runner, results):
        eval_res = self.dataloader.dataset.evaluate(
            results, logger=runner.logger, **self.eval_kwargs)
        for name, val in eval_res.items():
            runner.log_buffer.output[name] = val
        runner.log_buffer.ready = True



def set_random_seed(seed, deterministic=False):
    """Set random seed.

    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_tracker(model,
                   dataset,
                   cfg,
                   distributed=False,
                   validate=False,
                   timestamp=None,
                   meta=None):
    logger = get_root_logger(log_level=cfg.log_level)

    # prepare data loaders
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    if 'imgs_per_gpu' in cfg.data:
        logger.warning('"imgs_per_gpu" is deprecated in MMDet V2.0. '
                       'Please use "samples_per_gpu" instead')
        if 'samples_per_gpu' in cfg.data:
            logger.warning(
                f'Got "imgs_per_gpu"={cfg.data.imgs_per_gpu} and '
                f'"samples_per_gpu"={cfg.data.samples_per_gpu}, "imgs_per_gpu"'
                f'={cfg.data.imgs_per_gpu} is used in this experiments')
        else:
            logger.warning(
                'Automatically set "samples_per_gpu"="imgs_per_gpu"='
                f'{cfg.data.imgs_per_gpu} in this experiments')
        cfg.data.samples_per_gpu = cfg.data.imgs_per_gpu

    data_loaders = [
        build_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            cfg.data.workers_per_gpu,
            distributed,  # dist parameter
            shuffle=True,
            seed=cfg.seed) for ds in dataset
    ]

    # put model on gpus
    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # Sets the `find_unused_parameters` parameter in
        # torch.nn.parallel.DistributedDataParallel
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
    else:
        model = MMDataParallel(
            model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)

    # build runner
    # Convert old optimizer config to new MMEngine format
    if 'optimizer' in cfg and isinstance(cfg.optimizer, dict):
        # Handle paramwise_cfg for parameter grouping
        optimizer_dict = cfg.optimizer.copy()
        paramwise_cfg = optimizer_dict.pop('paramwise_cfg', None)
        
        # New MMEngine format requires optimizer wrapper
        optimizer_cfg = dict(
            type='OptimWrapper',
            optimizer=optimizer_dict,
            clip_grad=cfg.get('optimizer_config', {}).get('grad_clip', None)
        )
        
        # If paramwise_cfg is specified, we'll handle it after creating the optimizer
        optimizer = build_optim_wrapper(model, optimizer_cfg)
        
        # Apply parameter grouping if specified
        if paramwise_cfg is not None:
            custom_keys = paramwise_cfg.get('custom_keys', {})
            base_lr = optimizer_dict.get('lr', 1e-3)
            
            # Create new parameter groups
            param_groups = []
            param_dict = {}
            
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                    
                # Check if parameter matches any custom key
                matched_key = None
                for key in custom_keys:
                    if key in name:
                        matched_key = key
                        break
                
                if matched_key is not None:
                    if matched_key not in param_dict:
                        param_dict[matched_key] = []
                    param_dict[matched_key].append(param)
                else:
                    # Default group
                    if 'default' not in param_dict:
                        param_dict['default'] = []
                    param_dict['default'].append(param)
            
            # Create parameter groups
            for key, params in param_dict.items():
                if key == 'default':
                    param_groups.append({
                        'params': params,
                        'lr': base_lr,
                        'weight_decay': optimizer_dict.get('weight_decay', 0.0)
                    })
                else:
                    custom_cfg = custom_keys[key]
                    param_groups.append({
                        'params': params,
                        'lr': base_lr * custom_cfg.get('lr_mult', 1.0),
                        'weight_decay': optimizer_dict.get('weight_decay', 0.0) * custom_cfg.get('weight_decay_mult', 1.0)
                    })
            
            # Replace the optimizer's parameter groups
            optimizer.optimizer.param_groups = param_groups
    else:
        optimizer = build_optim_wrapper(model, cfg.optimizer)

    if 'runner' not in cfg:
        cfg.runner = {
            'type': 'Runner',
            'max_epochs': cfg.total_epochs
        }
        warnings.warn(
            'config is now expected to have a `runner` section, '
            'please set `runner` in your config.', UserWarning)
    else:
        if 'total_epochs' in cfg:
            assert cfg.total_epochs == cfg.runner.max_epochs

    # Update runner config with required arguments
    runner_cfg = cfg.runner.copy()
    runner_cfg.update(dict(
        model=model,
        optimizer=optimizer,
        work_dir=cfg.work_dir,
        logger=logger,
        meta=meta
    ))
    
    from mmengine.registry import RUNNERS
    runner = build_runner_from_cfg(runner_cfg, registry=RUNNERS)

    # an ugly workaround to make .log and .log.json filenames the same
    runner.timestamp = timestamp

    # fp16 setting
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        optimizer_config = Fp16OptimizerHook(
            **cfg.optimizer_config, **fp16_cfg, distributed=distributed)
    elif distributed and 'type' not in cfg.optimizer_config:
        optimizer_config = OptimizerHook(**cfg.optimizer_config)
    else:
        optimizer_config = cfg.optimizer_config

    # register hooks
    runner.register_training_hooks(cfg.lr_config, optimizer_config,
                                   cfg.checkpoint_config, cfg.log_config,
                                   cfg.get('momentum_config', None))
    if distributed:
        if isinstance(runner, Runner):
            runner.register_hook(DistSamplerSeedHook())

    # register eval hooks
    if validate:
        # Support batch_size > 1 in validation
        val_samples_per_gpu = cfg.data.val.pop('samples_per_gpu', 1)
        if val_samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.val.pipeline = replace_ImageToTensor(
                cfg.data.val.pipeline)
        val_dataset = build_dataset(cfg.data.val, dict(test_mode=True))
        val_dataloader = build_dataloader(
            val_dataset,
            samples_per_gpu=val_samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=False,
            shuffle=False)
        eval_cfg = cfg.get('evaluation', {})
        eval_cfg['by_epoch'] = cfg.runner['type'] != 'IterBasedRunner'
        eval_hook = EvalHook
        runner.register_hook(eval_hook(val_dataloader, **eval_cfg))

    # user-defined hooks
    if cfg.get('custom_hooks', None):
        custom_hooks = cfg.custom_hooks
        assert isinstance(custom_hooks, list), \
            f'custom_hooks expect list type, but got {type(custom_hooks)}'
        for hook_cfg in cfg.custom_hooks:
            assert isinstance(hook_cfg, dict), \
                'Each item in custom_hooks expects dict type, but got ' \
                f'{type(hook_cfg)}'
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL')
            hook = build_from_cfg(hook_cfg, HOOKS)
            runner.register_hook(hook, priority=priority)

    if cfg.resume_from:
        runner.resume(cfg.resume_from)
    elif cfg.load_from:
        runner.load_checkpoint(cfg.load_from)
    runner.run(data_loaders, cfg.workflow)