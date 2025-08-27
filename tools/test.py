# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MUTR3D (https://github.com/a1600012888/MUTR3D)
# Copyright (c) 2022 MARS Lab. All Rights Reserved.
# ------------------------------------------------------------------------

# Force use of our dataset version instead of SOTA_models
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)  # Add our project root first

# Set logging level to reduce verbose output - do this BEFORE any imports
import logging
import warnings
import sys

# Completely suppress all INFO and WARNING messages
logging.getLogger('mmengine').setLevel(logging.CRITICAL)
logging.getLogger('mmdet3d').setLevel(logging.CRITICAL)
logging.getLogger('mmdet').setLevel(logging.CRITICAL)
logging.getLogger('mmcv').setLevel(logging.CRITICAL)

# Also suppress warnings
warnings.filterwarnings('ignore')

# Set root logger to CRITICAL level to catch any other verbose logging
logging.getLogger().setLevel(logging.CRITICAL)

# Disable stdout for mmengine logging
class SuppressMMEngineLogging:
    def __enter__(self):
        self.original_stdout = sys.stdout
        sys.stdout = open('/dev/null', 'w')
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self.original_stdout

# Create a custom handler that filters out INFO messages
class InfoFilter(logging.Filter):
    def filter(self, record):
        return record.levelno >= logging.ERROR

# Apply the filter to all loggers
for logger_name in ['mmengine', 'mmdet3d', 'mmdet', 'mmcv']:
    logger = logging.getLogger(logger_name)
    logger.addFilter(InfoFilter())
    logger.propagate = False  # Prevent propagation to root logger

# Disable all logging output globally
logging.disable(logging.CRITICAL)

import argparse
import mmcv
import os
import torch
# from mmcv import Config, DictAction
try:
     # MMEngine / MMCV 2.x
     from mmengine.config import Config, DictAction
except Exception:
     # Legacy MMCV 1.x fallback
     from mmcv import Config, DictAction

from mmcv.cnn import fuse_conv_bn
# from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
 # MMCV 2.x no longer has mmcv.parallel; fall back to torch wrappers
try:
     from mmcv.parallel import MMDataParallel, MMDistributedDataParallel  # old MMCV 1.x
except Exception:
     from torch.nn.parallel import DataParallel as MMDataParallel
     from torch.nn.parallel import DistributedDataParallel as MMDistributedDataParallel
 
# is_module_wrapper helper (used by some test scripts)
# try:
#      from mmcv.parallel import is_module_wrapper  # old MMCV 1.x
# except Exception:
#      import torch.nn.parallel as tnp
#      def is_module_wrapper(m):
#          return isinstance(m, (tnp.DataParallel, tnp.DistributedDataParallel))



# from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
#                          wrap_fp16_model)
from mmengine.dist import get_dist_info, init_dist, get_rank, get_world_size
from mmengine.runner.checkpoint import load_checkpoint

# from mmdet3d.apis import single_gpu_test
from plugin.track.util.apis_test import single_gpu_test


# from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.registry import DATASETS  # MMEngine registry
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data._utils.collate import default_collate

def build_dataset(cfg):
    """Build a dataset from its cfg dict via MMEngine registry."""
    # print(f"🔍 Building dataset with config: {cfg}")
    dataset = DATASETS.build(cfg)
    # print(f"🔍 Dataset built: {type(dataset)}")
    # print(f"🔍 Dataset file: {dataset.__class__.__module__}")
    return dataset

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

# from mmdet3d.models import build_detector
from plugin.track.util.mmdet3d_buiilder import build_detector
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS
# force-import your plugin so its @MODELS.register_module() decorators execute
# put this near the top of tools/test.py
import os, sys, importlib
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS

init_default_scope('mmdet3d')

# ensure project root is on sys.path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# --- import only the modules that declare @MODELS.register_module ---
print("🔧 Importing model components (suppressing verbose output)...")
from contextlib import redirect_stdout, redirect_stderr
with open(os.devnull, 'w') as devnull:
    with redirect_stdout(devnull), redirect_stderr(devnull):
        importlib.import_module('plugin.track.models.dense_heads.petr_head')        # registers PETRAssoTrackingHead
        importlib.import_module('plugin.track.models.detectors.mutr_mvx_two_stage') # your detector base
        importlib.import_module('plugin.track.models.trackers.tracker')             # AlternatingDetAssoCamTracker
        # Import attention modules to register them
        importlib.import_module('plugin.track.models.attentions.petr_attention')    # registers PETRMultiheadAttention
        importlib.import_module('plugin.track.models.attentions.detr3d_attention')  # registers Detr3DCrossAtten
        importlib.import_module('plugin.track.models.attentions.masked_self_attention')  # registers MaskedDetectionAndTrackSelfAttention
        importlib.import_module('plugin.track.models.attentions.association_network')  # registers association network components
        # Disable flash attention for better compatibility
        # importlib.import_module('plugin.track.models.attentions.flash_attention')  # registers FlashMHA
        # Import transformer modules to register them
        importlib.import_module('plugin.track.models.transformers.petr_transformer')  # registers PETRAssoTrackingTransformer
        importlib.import_module('plugin.track.models.transformers.detr3d_transformer')  # registers DETR3D transformer components
        # Import dense head modules to register them
        importlib.import_module('plugin.track.models.dense_heads.detr3d_head')  # registers DETR3DAssoTrackingHead
        # Import backbone and neck modules to register them
        importlib.import_module('plugin.track.models.backbones.vov_net_cp')  # registers VoVNetCP backbone
        importlib.import_module('plugin.track.models.necks.cp_fpn')  # registers CPFPN neck
        # Import loss modules to register them
        importlib.import_module('plugin.track.models.losses.parallel_matcher')  # registers ParallelMatcher
        importlib.import_module('plugin.track.models.losses.clip_matcher')  # registers ClipMatcher
        # Import utils modules to register them
        importlib.import_module('plugin.track.models.utils.positional_encoding')  # registers positional encoding components
        importlib.import_module('plugin.track.models.utils.assigner')  # registers assigner components
        # Import core components to register them
        importlib.import_module('plugin.track.core.bbox.coders.bbox_coder')  # registers DETRTrack3DCoder
        importlib.import_module('plugin.track.core.bbox.match_costs.match_cost')  # registers match cost components
        # Import dataset components to register them
        importlib.import_module('plugin.track.datasets.nusc_track_dataset')  # registers NuScenesTrackDataset
        # Import pipeline components to register them
        importlib.import_module('plugin.track.datasets.pipelines.mutr_pipelines')  # registers pipeline components
        importlib.import_module('plugin.track.datasets.pipelines.transforms_3d')  # registers transform components
print("✅ Model components imported successfully")
# (add others you need: datasets, transforms, etc., but DO NOT import plugin.track.api.*)
# -------------------------------------------------------------------

# quick sanity check:
print('Has PETRAssoTrackingHead? ', 'PETRAssoTrackingHead' in MODELS.module_dict)

# Import and register mmdet losses with global registry
try:
    from mmdet.models.losses import FocalLoss, L1Loss
    MODELS.register_module(name='FocalLoss', module=FocalLoss)
    MODELS.register_module(name='L1Loss', module=L1Loss)
    print('Registered mmdet losses with global registry')
except ImportError:
    print('Warning: Could not import mmdet losses')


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


def _build_detector(cfg, test_cfg=None):
    cfg = cfg.copy()
    if test_cfg is not None and 'test_cfg' not in cfg:
        cfg['test_cfg'] = test_cfg
    return MODELS.build(cfg)




# from mmdet.apis import multi_gpu_test, set_random_seed
# set_random_seed moved in MMEngine-era; provide a robust fallback
try:
    # some MMEngine builds expose it here
    from mmengine.utils.dl_utils import set_random_seed as _set_seed
except Exception:
    try:
    # others re-export under mmengine.utils
         from mmengine.utils import set_random_seed as _set_seed
    except Exception:
         # last-resort: define our own
         def _set_seed(seed, deterministic=False):
             import random, numpy as np, torch
             random.seed(seed)
             np.random.seed(seed)
             torch.manual_seed(seed)
             if torch.cuda.is_available():
                 torch.cuda.manual_seed_all(seed)
             if deterministic:
                 torch.backends.cudnn.deterministic = True
                 torch.backends.cudnn.benchmark = False

# def import_all_plugin_modules():
#     import pkgutil, importlib, plugin.track as plg
#     for m in pkgutil.walk_packages(plg.__path__, prefix=plg.__name__ + '.'):
#         importlib.import_module(m.name)

# import_all_plugin_modules()

def multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False):
    # We’re not launching distributed here; just reuse single-GPU loop.
    return single_gpu_test(model, data_loader, show=False, out_dir=None)

# from mmdet.datasets import replace_ImageToTensor
def replace_ImageToTensor(pipeline):
    """Upgrade legacy pipeline entries to MMEngine-era packs.

    - 'ImageToTensor'            -> 'PackDetInputs'
    - 'DefaultFormatBundle'      -> 'PackDetInputs'
    - 'DefaultFormatBundle3D'    -> 'Pack3DDetInputs'
    Leaves everything else unchanged.
    """
    patched = []
    for t in pipeline:
        t = dict(t)  # shallow copy
        typ = t.get('type', '')
        if typ == 'ImageToTensor':
            t['type'] = 'PackDetInputs'
        elif typ == 'DefaultFormatBundle':
            t['type'] = 'PackDetInputs'
        elif typ == 'DefaultFormatBundle3D':
            t['type'] = 'Pack3DDetInputs'
        patched.append(t)
    return patched



def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    # if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
    #     raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plguin/xx, registry will be updated
    if hasattr(cfg, 'plugin') & cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]

            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            plg_lib = importlib.import_module(_module_path)
        else:
            # import dir is the dirpath for the config file
            _module_dir = os.path.dirname(args.config)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            plg_lib = importlib.import_module(_module_path)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        # set_random_seed(args.seed, deterministic=args.deterministic)
        _set_seed(args.seed, deterministic=args.deterministic)


    # build the dataloader
    import datetime
    
    # Use the same output directory as the test script
    if args.out:
        results_dir = args.out
    else:
        results_dir = "work_dirs/results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Set environment variable so dataset can use the same directory
    os.environ['TEST_OUTPUT_DIR'] = results_dir
    
    # Find the most recent log file or create a new one
    log_files = [f for f in os.listdir(results_dir) if f.startswith("pkl_loading_log_")]
    if log_files:
        latest_log = max(log_files, key=lambda x: os.path.getctime(os.path.join(results_dir, x)))
        log_file = os.path.join(results_dir, latest_log)
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(results_dir, f"pkl_loading_log_{timestamp}.txt")
    
    # with open(log_file, 'a') as f:
    #     f.write(f"\n🔧 BUILDING DATASET:\n")
    #     f.write(f"   - Config file: {args.config}\n")
    #     f.write(f"   - Test data config: {cfg.data.test}\n")
    
    dataset = build_dataset(cfg.data.test)
    
            # print(f"🔍 DEBUG: Dataset built successfully")
        # print(f"🔍 DEBUG: Dataset type: {type(dataset)}")
        # print(f"🔍 DEBUG: Dataset class name: {dataset.__class__.__name__}")
        # print(f"🔍 DEBUG: Dataset module: {dataset.__class__.__module__}")
    
    # with open(log_file, 'a') as f:
    #     f.write(f"   - Dataset type: {type(dataset)}\n")
    #     f.write(f"   - Dataset class name: {dataset.__class__.__name__}\n")
    #     f.write(f"   - Dataset module: {dataset.__class__.__module__}\n")
    #     f.write(f"   - Dataset length: {len(dataset)}\n")
    #     f.write(f"   - Samples per GPU: {samples_per_gpu}\n")
    #     f.write(f"   - Workers per GPU: {cfg.data.workers_per_gpu}\n")
    #     f.write("="*80 + "\n")
    
    # print(f"\n" + "="*80)
    # print(f"📄 Dataset building details logged to: {log_file}")
    # print(f"   - Results directory: {results_dir}")
    # print(f"   - Log file exists: {os.path.exists(log_file)}")
    # print(f"   - Current working directory: {os.getcwd()}")
    # print(f"="*80 + "\n")
    
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False)

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    # model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    
    # Suppress output during model building
    from contextlib import redirect_stdout, redirect_stderr
    
    print("🔧 Building model (suppressing verbose output)...")
    with open(os.devnull, 'w') as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            model = _build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    print("✅ Model built successfully")
    # print('Model built:', type(model))
    
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    
    print('Loading checkpoint from {}'.format(args.checkpoint))
    with open(os.devnull, 'w') as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    print('✅ Checkpoint loaded successfully')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES

    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = multi_gpu_test(model, data_loader, args.tmpdir,
                                 args.gpu_collect)

    # Visualize combined GT + detection results for the first few samples
    print("🎨 Visualizing combined GT + detection results...")
    try:
        dataset.visualize_combined_results(outputs, max_samples=3)
        print("✅ Combined visualization completed")
    except Exception as e:
        print(f"❌ Combined visualization failed: {e}")
        import traceback
        traceback.print_exc()

    rank, _ = get_dist_info()
    if rank == 0:
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.out:
            print(f'\nwriting results to {args.out}')
            pkl_filename = os.path.join(args.out, 'results.pkl')
            # Use mmengine.dump if available, else fallback to pickle
            try:
                from mmengine.fileio import dump as mm_dump
                mm_dump(outputs, pkl_filename)
            except Exception:
                import pickle
                with open(pkl_filename, 'wb') as f:
                    pickle.dump(outputs, f)
            kwargs.update({'jsonfile_prefix': args.out})
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))

            eval_res = dataset.evaluate(outputs, **eval_kwargs)
            eval_res_filtered = {}
            for k, v in eval_res.items():
                if "plot" in k:
                    # TODO refactor identification of plots
                    continue
                eval_res_filtered[k] = v
            print(eval_res_filtered)


if __name__ == '__main__':
    main()
