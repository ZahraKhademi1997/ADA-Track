# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MUTR3D (https://github.com/a1600012888/MUTR3D)
# Copyright (c) 2022 MARS Lab. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from nuScenes devkit (https://github.com/nutonomy/nuscenes-devkit)
# Copyright 2021 Motional. All Rights Reserved.
# ------------------------------------------------------------------------

import os
import json
import mmcv
import numpy as np
import pyquaternion
import tempfile
import warnings
from nuscenes.utils.data_classes import Box as NuScenesBox
from os import path as osp
import copy
from typing import List, Tuple, Union

from nuscenes.eval.tracking.evaluate import TrackingEval
# from mmdet.datasets import DATASETS
try:
    # preferred for 3D projects on the new stack
    from mmdet3d.registry import DATASETS
except Exception:
    try:
        # mmdet 3.x (2D registry path)
        from mmdet.registry import DATASETS
    except Exception:
        # legacy mmdet 2.x
        from mmdet.datasets import DATASETS
        
# from mmdet3d.core import show_result
from plugin.track.util.core.visualizer import show_result
# from mmdet3d.core.bbox import Box3DMode, Coord3DMode, LiDARInstance3DBoxes
from plugin.track.util.bbox_3d.box_3d_mode import Box3DMode
from plugin.track.util.bbox_3d.lidar_box3d import LiDARInstance3DBoxes
from plugin.track.util.bbox_3d.coord_3d_mode import Coord3DMode

# from mmdet3d.core.bbox import get_box_type
from mmdet3d.structures.bbox_3d import get_box_type

# from mmdet3d.datasets.pipelines import Compose
from mmengine.dataset import Compose

from torch.utils.data import Dataset
import torch
from pyquaternion import Quaternion
from nuscenes.eval.common.utils import quaternion_yaw
from nuscenes import NuScenes
import pathlib


class NuScenesTrackingBox(NuScenesBox):
    def __init__(self,
                 center: List[float],
                 size: List[float],
                 orientation: Quaternion,
                 label: int = np.nan,
                 score: float = np.nan,
                 velocity: Tuple = (np.nan, np.nan, np.nan),
                 name: str = None,
                 token: str = None,
                 ):
        """
        :param center: Center of box given as x, y, z.
        :param size: Size of box in width, length, height.
        :param orientation: Box orientation.
        :param label: Integer label, optional.
        :param score: Classification score, optional.
        :param velocity: Box velocity in x, y, z direction.
        :param name: Box name, optional. Can be used e.g. for denote category name.
        :param token: Unique string identifier from DB.
        """
        super(NuScenesTrackingBox, self).__init__(center, size, orientation, label,
                                                  score, velocity, name, token)

    def rotate(self, quaternion: Quaternion) -> None:
        self.center = np.dot(quaternion.rotation_matrix, self.center)
        self.orientation = quaternion * self.orientation
        self.velocity = np.dot(quaternion.rotation_matrix, self.velocity)

    def copy(self) -> 'NuScenesTrackingBox':
        return copy.deepcopy(self)


class CustomTrackingEval(TrackingEval):

    # custom eval to be a bit less verbose than orig nusc version
    def main(self, render_curves: bool = True):
        """
        Main function that loads the evaluation code, visualizes samples, runs the evaluation and renders stat plots.
        :param render_curves: Whether to render PR and TP curves to disk.
        :return: The serialized TrackingMetrics computed during evaluation.
        """
        # Run evaluation.
        metrics, metric_data_list = self.evaluate()

        # Dump the metric data, meta and metrics to disk.
        if self.verbose:
            print('Saving metrics to: %s' % self.output_dir)
        metrics_summary = metrics.serialize()
        metrics_summary['meta'] = self.meta.copy()
        with open(os.path.join(self.output_dir, 'metrics_summary.json'), 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        with open(os.path.join(self.output_dir, 'metrics_details.json'), 'w') as f:
            json.dump(metric_data_list.serialize(), f, indent=2)

        # Print metrics to stdout.
        from nuscenes.eval.tracking.utils import print_final_metrics

        print_final_metrics(metrics)

        # Render curves.
        if render_curves:
            self.render(metric_data_list)

        return metrics_summary


@DATASETS.register_module()
class NuScenesTrackDataset(Dataset):
    # print("🔍 DEBUG: NuScenesTrackDataset class definition loaded")
    
    def __new__(cls, *args, **kwargs):
        # print(f"🔍 DEBUG: NuScenesTrackDataset.__new__ called")
        # Create a simple test file to confirm this class is being used
        import os
        test_file = "work_dirs/class_loaded_test.txt"
        os.makedirs("work_dirs", exist_ok=True)
        with open(test_file, 'w') as f:
            f.write(f"NuScenesTrackDataset class loaded from: {__file__}\n")
        return super().__new__(cls)
    
    r"""NuScenes Dataset.

    This class serves as the API for experiments on the NuScenes Dataset.

    Please refer to `NuScenes Dataset <https://www.nuscenes.org/download>`_
    for data downloading.

    Args:
        ann_file (str): Path of annotation file.
        pipeline (list[dict], optional): Pipeline used for data processing.
            Defaults to None.
        data_root (str): Path of dataset root.
        classes (tuple[str], optional): Classes used in the dataset.
            Defaults to None.
        load_interval (int, optional): Interval of loading the dataset. It is
            used to uniformly sample the dataset. Defaults to 1.
        with_velocity (bool, optional): Whether include velocity prediction
            into the experiments. Defaults to True.
        modality (dict, optional): Modality to specify the sensor data used
            as input. Defaults to None.
        box_type_3d (str, optional): Type of 3D box of this dataset.
            Based on the `box_type_3d`, the dataset will encapsulate the box
            to its original format then converted them to `box_type_3d`.
            Defaults to 'LiDAR' in this dataset. Available options includes.
            - 'LiDAR': Box in LiDAR coordinates.
            - 'Depth': Box in depth coordinates, usually for indoor dataset.
            - 'Camera': Box in camera coordinates.
        filter_empty_gt (bool, optional): Whether to filter empty GT.
            Defaults to True.
        test_mode (bool, optional): Whether the dataset is in test mode.
            Defaults to False.
        eval_version (bool, optional): Configuration version of evaluation.
            Defaults to  'detection_cvpr_2019'.
        use_valid_flag (bool): Whether to use `use_valid_flag` key in the info
            file as mask to filter gt_boxes and gt_names. Defaults to False.
    """
    NameMapping = {
        'movable_object.barrier': 'barrier',
        'vehicle.bicycle': 'bicycle',
        'vehicle.bus.bendy': 'bus',
        'vehicle.bus.rigid': 'bus',
        'vehicle.car': 'car',
        'vehicle.construction': 'construction_vehicle',
        'vehicle.motorcycle': 'motorcycle',
        'human.pedestrian.adult': 'pedestrian',
        'human.pedestrian.child': 'pedestrian',
        'human.pedestrian.construction_worker': 'pedestrian',
        'human.pedestrian.police_officer': 'pedestrian',
        'movable_object.trafficcone': 'traffic_cone',
        'vehicle.trailer': 'trailer',
        'vehicle.truck': 'truck'
    }
    DefaultAttribute = {
        'car': 'vehicle.parked',
        'pedestrian': 'pedestrian.moving',
        'trailer': 'vehicle.parked',
        'truck': 'vehicle.parked',
        'bus': 'vehicle.moving',
        'motorcycle': 'cycle.without_rider',
        'construction_vehicle': 'vehicle.parked',
        'bicycle': 'cycle.without_rider',
        'barrier': '',
        'traffic_cone': '',
    }
    AttrMapping = {
        'cycle.with_rider': 0,
        'cycle.without_rider': 1,
        'pedestrian.moving': 2,
        'pedestrian.standing': 3,
        'pedestrian.sitting_lying_down': 4,
        'vehicle.moving': 5,
        'vehicle.parked': 6,
        'vehicle.stopped': 7,
    }
    AttrMapping_rev = [
        'cycle.with_rider',
        'cycle.without_rider',
        'pedestrian.moving',
        'pedestrian.standing',
        'pedestrian.sitting_lying_down',
        'vehicle.moving',
        'vehicle.parked',
        'vehicle.stopped',
    ]

    CLASSES = ['car', 'truck', 'bus', 'trailer',
               'motorcycle', 'bicycle', 'pedestrian']

    _fps = 2

    def __init__(self,
                 ann_file,
                 pipeline_single=None,
                 pipeline_post=None,
                 data_root=None,
                 classes=None,
                 load_interval=1,
                 with_velocity=True,
                 modality=None,
                 box_type_3d='LiDAR',
                 filter_empty_gt=True,
                 test_mode=False,
                 eval_version='detection_cvpr_2019',
                 sample_mode='fixed_interval',
                 sample_interval=1,
                 num_frames_per_sample=3,
                 use_valid_flag=True,
                 **kwargs,
                 ):
        # Log to file instead of print (for DataLoader workers)
        import os
        import time
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🎯 NuScenesTrackDataset.__init__ called with test_mode={test_mode}\n")
        
        # Also create a simple test file
        test_file = "work_dirs/init_called_test.txt"
        with open(test_file, 'w') as f:
            f.write(f"NuScenesTrackDataset.__init__ called with test_mode={test_mode}\n")
            f.write(f"File: {__file__}\n")
            f.write(f"Time: {time.time()}\n")
        # print(f"🔍 DEBUG: NuScenesTrackDataset.__init__ called with ann_file: {ann_file}")
        self.load_interval = load_interval
        self.use_valid_flag = use_valid_flag
        super().__init__()

        self.data_root = data_root

        self.ann_file = ann_file
        self.test_mode = test_mode
        self.modality = modality
        self.filter_empty_gt = filter_empty_gt
        self.box_type_3d, self.box_mode_3d = get_box_type(box_type_3d)

        self.CLASSES = self.get_classes(classes)
        self.cat2id = {name: i for i, name in enumerate(self.CLASSES)}
        # print(f"\n" + "="*80)
        # print(f"🔍 DEBUG: About to call load_annotations")
        # print(f"🔍 DEBUG: self.ann_file = {self.ann_file}")
        self.data_infos = self.load_annotations(self.ann_file)
        # print(f"🔍 DEBUG: load_annotations completed, got {len(self.data_infos)} data_infos")
        # print(f"="*80 + "\n")

        self.sample_mode = sample_mode
        self.sample_interval = sample_interval
        self.num_frames_per_sample = num_frames_per_sample

        if not self.test_mode:
            self.num_frames_per_sample += 1
        self.num_samples = len(self.data_infos) - (self.num_frames_per_sample - 1) * \
            self.sample_interval
            
        # # (LOGGING) Log dataset initialization summary to the same file
        # import datetime
        
        # # Find the most recent log file
        # results_dir = "work_dirs/results"
        # try:
        #     log_files = [f for f in os.listdir(results_dir) if f.startswith("pkl_loading_log_")]
        #     if log_files:
        #         latest_log = max(log_files, key=lambda x: os.path.getctime(os.path.join(results_dir, x)))
        #         log_file = os.path.join(results_dir, latest_log)
                
        #         with open(log_file, 'a') as f:
        #             f.write(f"\n📈 DATASET INITIALIZATION SUMMARY:\n")
        #             f.write(f"   - Total data_infos: {len(self.data_infos)}\n")
        #             f.write(f"   - Sample mode: {self.sample_mode}\n")
        #             f.write(f"   - Sample interval: {self.sample_interval}\n")
        #             f.write(f"   - Num frames per sample: {self.num_frames_per_sample}\n")
        #             f.write(f"   - Final num_samples: {self.num_samples}\n")
        #             f.write(f"   - Test mode: {self.test_mode}\n")
        #             f.write(f"   - Classes: {self.CLASSES}\n")
        #             f.write(f"   - Modality: {self.modality}\n")
        #             f.write("="*80 + "\n")
                
        #         print(f"📄 Dataset initialization details appended to: {log_file}")
        #     else:
        #         print("⚠️  No log files found in results directory")
        # except Exception as e:
        #     print(f"⚠️  Error writing to log file: {e}")

        if pipeline_single is not None:
            self.pipeline_single = Compose(pipeline_single)

        if pipeline_post is not None:
            self.pipeline_post = Compose(pipeline_post)

        # set group flag for the sampler
        if not self.test_mode:
            self._set_group_flag()

        self.with_velocity = with_velocity
        self.eval_version = eval_version
        from nuscenes.eval.detection.config import config_factory
        self.eval_detection_configs = config_factory(self.eval_version)
        if self.modality is None:
            self.modality = dict(
                use_camera=False,
                use_lidar=True,
                use_radar=False,
                use_map=False,
                use_external=False,
            )

    def __len__(self):
        """Return the length of data infos.

        Returns:
            int: Length of data infos.
        """
        return self.num_samples

    @classmethod
    def get_classes(cls, classes=None):
        """Get class names of current dataset.

        Args:
            classes (Sequence[str] | str | None): If classes is None, use
                default CLASSES defined by builtin dataset. If classes is a
                string, take it as a file name. The file contains the name of
                classes where each line contains one class name. If classes is
                a tuple or list, override the CLASSES defined by the dataset.

        Return:
            list[str]: A list of class names.
        """
        if classes is None:
            return cls.CLASSES

        if isinstance(classes, str):
            # take it as a file path
            class_names = mmcv.list_from_file(classes)
        elif isinstance(classes, (tuple, list)):
            class_names = classes
        else:
            raise ValueError(f'Unsupported type {type(classes)} of classes.')

        return class_names

    def get_cat_ids(self, idx):
        """Get category distribution of single scene.

        Args:
            idx (int): Index of the data_info.

        Returns:
            dict[list]: for each category, if the current scene
                contains such boxes, store a list containing idx,
                otherwise, store empty list.
        """
        info = self.data_infos[idx]
        if self.use_valid_flag:
            mask = info['valid_flag']
            gt_names = set(info['gt_names'][mask])
        else:
            gt_names = set(info['gt_names'])

        cat_ids = []
        for name in gt_names:
            if name in self.CLASSES:
                cat_ids.append(self.cat2id[name])
        return cat_ids

    def load_annotations(self, ann_file):
        """Load annotations from ann_file.

        Args:
            ann_file (str): Path of the annotation file.

        Returns:
            list[dict]: List of annotations sorted by timestamps.
        """
        # print(f"🔍 DEBUG: load_annotations called with ann_file: {ann_file}")
        from mmengine.fileio import load
        import datetime
        
        # Create results directory if it doesn't exist
        # Try to use the same output directory as the test script
        results_dir = "work_dirs/results"  # default fallback
        
        # Try to get the output directory from environment or use default
        import os
        if 'TEST_OUTPUT_DIR' in os.environ:
            results_dir = os.environ['TEST_OUTPUT_DIR']
        elif hasattr(self, 'test_output_dir'):
            results_dir = self.test_output_dir
            
        os.makedirs(results_dir, exist_ok=True)
        
        # Try to find existing log file, otherwise create new one
        log_files = [f for f in os.listdir(results_dir) if f.startswith("pkl_loading_log_")]
        if log_files:
            latest_log = max(log_files, key=lambda x: os.path.getctime(os.path.join(results_dir, x)))
            log_file = os.path.join(results_dir, latest_log)
            mode = 'a'  # append
        else:
            # Create log file with timestamp
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = os.path.join(results_dir, f"pkl_loading_log_{timestamp}.txt")
            mode = 'w'  # write
        ## (LOGGING)
        # print(f"🔍 DEBUG: About to write to log file: {log_file}")
        # with open(log_file, mode) as f:
        #     f.write(f"🔍 LOADING PKL FILE: {ann_file}\n")
        #     f.write(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        #     f.write("="*80 + "\n\n")
        # print(f"🔍 DEBUG: Successfully wrote header to log file")
            
        # print(f"🔍 DEBUG: About to load pkl file")
        data = load(ann_file)
        
        # Process the data
        data_infos = list(sorted(data['infos'], key=lambda e: e['timestamp']))
        data_infos = data_infos[::self.load_interval]
        self.metadata = data['metadata']
        self.version = self.metadata['version']
        
        return data_infos

    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data \
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations \
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        # standard protocal modified from SECOND.Pytorch

        input_dict = dict(
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            sweeps=info['sweeps'],
            timestamp=info['timestamp'] / 1e6,
            radar=info['radars'],
            scene_token=info['scene_token'],
        )

        l2e_r = info['lidar2ego_rotation']
        l2e_t = info['lidar2ego_translation']
        e2g_r = info['ego2global_rotation']
        e2g_t = info['ego2global_translation']
        l2e_r_mat = Quaternion(l2e_r).rotation_matrix
        e2g_r_mat = Quaternion(e2g_r).rotation_matrix


        l2g_r_mat = l2e_r_mat.T @ e2g_r_mat.T  # [3, 3]
        l2g_t = l2e_t @ e2g_r_mat.T + e2g_t  # [1, 3]
        # previously, for using R and t from info[''],
        # you should points @ info['lidar2ego_rotation'].T + info['lidar2ego_translation']
        # but in https://github.com/a1600012888/MUTR3D/blob/main/plugin/track/models/tracker.py#L209
        # I am directly calling points @ R + t, rather than points @ R.T + t.
        # so need some process metioned two lines above.

        input_dict.update(
            dict(
                l2g_r_mat=l2g_r_mat.astype(np.float32),
                l2g_t=l2g_t.astype(np.float32)))

        if self.modality['use_camera']:
            image_paths = []
            lidar2img_rts = []
            intrinsics = []
            extrinsics = []
            for cam_type, cam_info in info['cams'].items():
                image_paths.append(cam_info['data_path'])
                # obtain lidar to image transformation matrix
                # Build lidar->camera extrinsic as [R|t]
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = -lidar2cam_r @ cam_info['sensor2lidar_translation']
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r
                lidar2cam_rt[:3, 3] = lidar2cam_t
                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                # lidar2img = K @ [R|t]
                lidar2img_rt = viewpad @ lidar2cam_rt
                lidar2img_rts.append(lidar2img_rt)
                intrinsics.append(viewpad)
                extrinsics.append(lidar2cam_rt)

            input_dict.update(
                dict(
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    intrinsic=intrinsics,
                    extrinsic=extrinsics,
                ))

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos

        return input_dict

    def get_ann_info(self, index):
        """Get annotation info according to the given index.

        Args:
            index (int): Index of the annotation data to get.

        Returns:
            dict: Annotation information consists of the following keys:

                - gt_bboxes_3d (:obj:`LiDARInstance3DBoxes`): \
                    3D ground truth bboxes
                - gt_labels_3d (np.ndarray): Labels of ground truths.
                - gt_names (list[str]): Class names of ground truths.
        """
        info = self.data_infos[index]
        # filter out bbox containing no points
        if self.use_valid_flag:
            mask = info['valid_flag']
        else:
            mask = info['num_lidar_pts'] > 0
        gt_bboxes_3d = info['gt_boxes'][mask]
        gt_names_3d = info['gt_names'][mask]
        instance_inds = np.array(info['instance_inds'], dtype=np.int)[mask]
        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat in self.CLASSES:
                gt_labels_3d.append(self.CLASSES.index(cat))
            else:
                gt_labels_3d.append(-1)
        gt_labels_3d = np.array(gt_labels_3d)

        if self.with_velocity:
            gt_velocity = info['gt_velocity'][mask]
            nan_mask = np.isnan(gt_velocity[:, 0])
            gt_velocity[nan_mask] = [0.0, 0.0]
            gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)

        # the nuscenes box center is [0.5, 0.5, 0.5], we change it to be
        # the same as KITTI (0.5, 0.5, 0)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d,
            box_dim=gt_bboxes_3d.shape[-1],
            origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)

        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d,
            instance_inds=instance_inds)
        return anns_results

    def pre_pipeline(self, results):
        """Initialization before data preparation.

        Args:
            results (dict): Dict before data preprocessing.

                - img_fields (list): Image fields.
                - bbox3d_fields (list): 3D bounding boxes fields.
                - pts_mask_fields (list): Mask fields of points.
                - pts_seg_fields (list): Mask fields of point segments.
                - bbox_fields (list): Fields of bounding boxes.
                - mask_fields (list): Fields of masks.
                - seg_fields (list): Segment fields.
                - box_type_3d (str): 3D box type.
                - box_mode_3d (str): 3D box mode.
        """
        results['img_fields'] = []
        results['bbox3d_fields'] = []
        results['pts_mask_fields'] = []
        results['pts_seg_fields'] = []
        results['bbox_fields'] = []
        results['mask_fields'] = []
        results['seg_fields'] = []
        results['box_type_3d'] = self.box_type_3d
        results['box_mode_3d'] = self.box_mode_3d

    def _get_sample_range(self, start_idx):

        # take default sampling method for normal dataset.
        assert self.sample_mode in [
            'fixed_interval', 'random_interval'], 'invalid sample mode: {}'.format(self.sample_mode)
        if self.sample_mode == 'fixed_interval':
            sample_interval = self.sample_interval
        elif self.sample_mode == 'random_interval':
            sample_interval = np.random.randint(1, self.sample_interval + 1)
        default_range = start_idx, start_idx + \
            (self.num_frames_per_sample - 1) * \
            sample_interval + 1, sample_interval
        return default_range

    def pre_continuous_frames(self, start, end, interval=1):
        targets = []
        images = []
        for i in range(start, end, interval):
            img_i, targets_i = self._pre_single_frame(i)
            images.append(img_i)
            targets.append(targets_i)
        return images, targets

    def prepare_train_data_single(self, index):
        """Training data preparation.

        Args:
            index (int): Index for accessing the target data.

        Returns:
            dict: Training data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        example = self.pipeline_single(input_dict)

        example['instance_inds'] = example['ann_info']['instance_inds']
        if self.filter_empty_gt and \
                (example is None or
                    ~(example['gt_labels_3d'] != -1).any()):
            return None
        return example

    def prepare_train_data(self, index):
        start, end, interval = self._get_sample_range(index)

        ret = None

        scene_token = None
        for i in range(start, end, interval):

            data_i = self.prepare_train_data_single(i)

            if data_i is None:
                return None
            if scene_token:
                if not scene_token == data_i['scene_token']:
                    return None
            else:
                scene_token = data_i['scene_token']

            if ret is None:
                ret = {key: [] for key in data_i.keys()}

            for key, value in data_i.items():
                ret[key].append(value)

        ret = self.pipeline_post(ret)
        return ret

    def prepare_test_data_single(self, index):
        """Prepare data for testing.

        Args:
            index (int): Index for accessing the target data.

        Returns:
            dict: Testing data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        example = self.pipeline_single(input_dict)
        return example

    def prepare_test_data(self, index):
        start, end, interval = self._get_sample_range(index)

        ret = None
        for i in range(start, end, interval):
            data_i = self.prepare_test_data_single(i)

            if ret is None:
                ret = {key: [] for key in data_i.keys()}

            for key, value in data_i.items():
                ret[key].append(value)
        ret = self.pipeline_post(ret)
        
        # Save visualization with 3D bounding boxes
        # Log to file instead of print (for DataLoader workers)
        import os
        import time
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🎯 prepare_test_data called for sample {index}\n")
        
        # Only save GT visualization if the flag is enabled
        if getattr(self, '_visualize_gt', True):
            try:
                self._save_visualization_with_bboxes(index, ret)
            except Exception as e:
                print(f"Visualization error for sample {index}: {e}")
                import traceback
                traceback.print_exc()
        
        return ret

    def _rand_another(self, idx):
        """Randomly get another item with the same flag.

        Returns:
            int: Another index of item with the same flag.
        """
        pool = np.where(self.flag == self.flag[idx])[0]
        return np.random.choice(pool)

    def __getitem__(self, idx):
        """Get item from infos according to the given index.

        Returns:
            dict: Data dictionary of the corresponding index.
        """
        # Log to file instead of print (for DataLoader workers)
        import os
        import time
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🎯 __getitem__ called for sample {idx}\n")
        
        if self.test_mode:
            data = self.prepare_test_data(idx)
        else:
            while True:
                data = self.prepare_train_data(idx)
                if data is None:
                    idx = self._rand_another(idx)
                    continue
                break
        
        # Note: Visualization is now handled in prepare_test_data
        # to ensure it works with DataLoader workers
        
        return data

    def _format_bbox(self, results, jsonfile_prefix=None):
        """Convert the results to the standard format.

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of the output jsonfile.
                You can specify the output directory/filename by
                modifying the jsonfile_prefix. Default: None.

        Returns:
            str: Path of the output json file.
        """
        nusc_annos = {}
        mapped_class_names = self.CLASSES

        print('Start to convert detection format...')
        try:
            from mmengine import track_iter_progress as _track
            iterator = _track(results)
        except Exception:
            try:
                from mmengine.logging import print_log  # noqa: F401
                from mmengine import track_iter_progress as _track2
                iterator = _track2(results)
            except Exception:
                # Fallback: no progress bar
                iterator = results
        for sample_id, det in enumerate(iterator):
            annos = []
            sample_token = self.data_infos[sample_id]['token']
            if det is None:
                nusc_annos[sample_token] = annos
                continue
            boxes = output_to_nusc_box(det)
            boxes = lidar_nusc_box_to_global(self.data_infos[sample_id], boxes,
                                             mapped_class_names,
                                             self.eval_detection_configs,
                                             self.eval_version)
            for i, box in enumerate(boxes):
                name = mapped_class_names[box.label]
                if np.sqrt(box.velocity[0]**2 + box.velocity[1]**2) > 0.2:
                    if name in [
                            'car',
                            'construction_vehicle',
                            'bus',
                            'truck',
                            'trailer',
                    ]:
                        attr = 'vehicle.moving'
                    elif name in ['bicycle', 'motorcycle']:
                        attr = 'cycle.with_rider'
                    else:
                        attr = NuScenesTrackDataset.DefaultAttribute[name]
                else:
                    if name in ['pedestrian']:
                        attr = 'pedestrian.standing'
                    elif name in ['bus']:
                        attr = 'vehicle.stopped'
                    else:
                        attr = NuScenesTrackDataset.DefaultAttribute[name]

                center_ = box.center.tolist()
                # change from ground height to center height
                center_[2] = center_[2] + (box.wlh.tolist()[2] / 2.0)

                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=box.center.tolist(),
                    size=box.wlh.tolist(),
                    rotation=box.orientation.elements.tolist(),
                    velocity=box.velocity[:2].tolist(),
                    tracking_name=name,
                    attribute_name=attr,
                    tracking_score=box.score,
                    tracking_id=box.token,
                )
                annos.append(nusc_anno)
            nusc_annos[sample_token] = annos
        nusc_submissions = {
            'meta': self.modality,
            'results': nusc_annos,
        }

        try:
            from mmengine import mkdir_or_exist as _mkdir
            _mkdir(jsonfile_prefix)
        except Exception:
            mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, 'results_nusc.json')
        print('Results writes to', res_path)
        try:
            from mmengine.fileio import dump as mm_dump
            mm_dump(nusc_submissions, res_path, indent=4)
        except Exception:
            import json
            with open(res_path, 'w') as f:
                json.dump(nusc_submissions, f, indent=4)
        return res_path

    def _evaluate_single(self,
                         result_path,
                         logger=None,
                         metric='bbox',
                         result_name='pts_bbox'):
        """Evaluation for a single model in nuScenes protocol.

        Args:
            result_path (str): Path of the result file.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            metric (str): Metric name used for evaluation. Default: 'bbox'.
            result_name (str): Result name in the metric prefix.
                Default: 'pts_bbox'.

        Returns:
            dict: Dictionary of evaluation details.
        """
        from nuscenes import NuScenes
        from nuscenes.eval.detection.evaluate import NuScenesEval
        # Pandas >=2 removed DataFrame.append; older nuScenes code still uses it
        try:
            import pandas as pd  # noqa: F401
            if not hasattr(pd.DataFrame, 'append'):
                def _df_append(self, other, ignore_index=False, verify_integrity=False, sort=False):
                    import pandas as _pd
                    return _pd.concat([self, other], ignore_index=ignore_index,
                                      verify_integrity=verify_integrity, sort=sort)
                pd.DataFrame.append = _df_append  # type: ignore[attr-defined]
        except Exception:
            pass

        output_dir = osp.join(*osp.split(result_path)[:-1])

        eval_set_map = {
            'v1.0-mini': 'mini_val',
            'v1.0-trainval': 'val',
        }

        from nuscenes.eval.common.config import config_factory as track_configs

        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=FutureWarning)

            cfg = track_configs("tracking_nips_2019")
            nusc_eval = CustomTrackingEval(
                config=cfg,
                result_path=result_path,
                eval_set=eval_set_map[self.version],
                output_dir=output_dir,
                verbose=False,
                nusc_version=self.version,
                nusc_dataroot=self.data_root
            )
            metrics = nusc_eval.main()

        # record metrics
        metrics_path = osp.join(output_dir, 'metrics_summary.json')
        try:
            from mmengine.fileio import load as mm_load
            metrics = mm_load(metrics_path)
        except Exception:
            try:
                metrics = mmcv.load(metrics_path)
            except Exception:
                import json
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
        print(metrics)
        detail = dict()
        metric_prefix = f'{result_name}_NuScenes'
        keys = ['amota', 'amotp', 'recall', 'motar',
                'gt', 'mota', 'motp', 'mt', 'ml', 'faf',
                'tp', 'fp', 'fn', 'ids', 'frag', 'tid', 'lgd']
        for key in keys:
            detail['{}/{}'.format(metric_prefix, key)] = metrics[key]

        return detail

    def format_results(self, results, jsonfile_prefix=None):
        """Format the results to json (standard format for COCO evaluation).

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.

        Returns:
            tuple: Returns (result_files, tmp_dir), where `result_files` is a \
                dict containing the json filepaths, `tmp_dir` is the temporal \
                directory created for saving json files when \
                `jsonfile_prefix` is not specified.
        """
        assert isinstance(results, list), 'results must be a list'
        assert len(results) == len(self), (
            'The length of results is not equal to the dataset len: {} != {}'.
            format(len(results), len(self)))

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            tmp_dir = None

        result_files = self._format_bbox(results, jsonfile_prefix)

        return result_files, tmp_dir

    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None):
        """Evaluation in nuScenes protocol.

        Args:
            results (list[dict]): Testing results of the dataset.
            metric (str | list[str]): Metrics to be evaluated.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            show (bool): Whether to visualize.
                Default: False.
            out_dir (str): Path to save the visualization results.
                Default: None.
            pipeline (list[dict], optional): raw data loading for showing.
                Default: None.

        Returns:
            dict[str, float]: Results of each evaluation metric.
        """
        result_files, tmp_dir = self.format_results(results, jsonfile_prefix)

        if isinstance(result_files, dict):

            for name in result_names:
                print('Evaluating bboxes of {}'.format(name))
                ret_dict = self._evaluate_single(result_files[name])
                if self.evaluate_detection:
                    ret_dict.update(
                        self._evaluate_single_detection(result_files[name]))
            results_dict.update(ret_dict)

        elif isinstance(result_files, str):
            results_dict = self._evaluate_single(result_files)


        if tmp_dir is not None:
            tmp_dir.cleanup()

        if show:
            self.show(results, out_dir, pipeline=pipeline) 
        return results_dict

    def _build_default_pipeline(self):
        """Build the default pipeline for this dataset."""
        pipeline = [
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5,
                file_client_args=dict(backend='disk')),
            dict(
                type='LoadPointsFromMultiSweeps',
                sweeps_num=10,
                file_client_args=dict(backend='disk')),
            dict(
                type='DefaultFormatBundle3D',
                class_names=self.CLASSES,
                with_label=False),
            dict(type='Collect3D', keys=['points'])
        ]
        return Compose(pipeline)

    def show(self, results, out_dir, show=True, pipeline=None):
        """Results visualization.

        Args:
            results (list[dict]): List of bounding boxes results.
            out_dir (str): Output directory of visualization result.
            show (bool): Visualize the results online.
            pipeline (list[dict], optional): raw data loading for showing.
                Default: None.
        """
        assert out_dir is not None, 'Expect out_dir, got none.'
        pipeline = self._get_pipeline(pipeline)
        for i, result in enumerate(results):
            if 'pts_bbox' in result.keys():
                result = result['pts_bbox']
            data_info = self.data_infos[i]
            pts_path = data_info['lidar_path']
            file_name = osp.split(pts_path)[-1].split('.')[0]
            points = self._extract_data(i, pipeline, 'points').numpy()
            # for now we convert points into depth mode
            points = Coord3DMode.convert_point(points, Coord3DMode.LIDAR,
                                               Coord3DMode.DEPTH)
            inds = result['scores_3d'] > 0.1
            gt_bboxes = self.get_ann_info(i)['gt_bboxes_3d'].tensor.numpy()
            show_gt_bboxes = Box3DMode.convert(gt_bboxes, Box3DMode.LIDAR,
                                               Box3DMode.DEPTH)
            pred_bboxes = result['boxes_3d'][inds].tensor.numpy()
            show_pred_bboxes = Box3DMode.convert(pred_bboxes, Box3DMode.LIDAR,
                                                 Box3DMode.DEPTH)
            show_result(points, show_gt_bboxes, show_pred_bboxes, out_dir,
                        file_name, show)

    def _set_group_flag(self):
        """Set flag according to image aspect ratio.

        Images with aspect ratio greater than 1 will be set as group 1,
        otherwise group 0. In 3D datasets, they are all the same, thus are all
        zeros.
        """
        self.flag = np.zeros(len(self), dtype=np.uint8)

    def _save_visualization_with_bboxes(self, index, example):
        """Save multi-view images with 3D bounding boxes projected onto them.
        
        Args:
            index (int): Sample index
            example (dict): Processed data example
        """
        # Debug: Check what's available in example
        import os
        import time
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🔍 Example keys: {list(example.keys())}\n")
            if 'lidar2img' in example:
                f.write(f"[{time.time()}] 🔍 lidar2img shape: {example['lidar2img'].shape}\n")
            if 'img' in example:
                # Handle DataContainer objects
                img_data = example['img']
                if hasattr(img_data, 'data'):
                    f.write(f"[{time.time()}] 🔍 img shape: {img_data.data.shape}\n")
                elif hasattr(img_data, 'shape'):
                    f.write(f"[{time.time()}] 🔍 img shape: {img_data.shape}\n")
                else:
                    f.write(f"[{time.time()}] 🔍 img type: {type(img_data)}\n")
        import os
        import cv2
        import numpy as np
        import matplotlib.pyplot as plt
        from pyquaternion import Quaternion
        # Try different import paths for LiDARInstance3DBoxes
        try:
            from mmdet3d.core.bbox import LiDARInstance3DBoxes
        except ImportError:
            try:
                from mmdet3d.structures.bbox_3d import LiDARInstance3DBoxes
            except ImportError:
                # Create a simple 3D box class if mmdet3d is not available
                class Simple3DBoxes:
                    def __init__(self, boxes, box_dim=7):
                        self.boxes = boxes
                        self.box_dim = box_dim
                    
                    @property
                    def corners(self):
                        """Get 3D box corners."""
                        import numpy as np
                        from pyquaternion import Quaternion
                        
                        corners_list = []
                        for box in self.boxes:
                            center = box[:3]
                            size = box[3:6]
                            orientation = box[6]
                            
                            # Convert orientation from yaw to quaternion
                            quat = Quaternion(axis=[0, 0, 1], angle=orientation)
                            
                            # Create box corners in local coordinates
                            l, w, h = size
                            corners_local = np.array([
                                [-l/2, -w/2, -h/2],  # 0: bottom front left
                                [l/2, -w/2, -h/2],   # 1: bottom front right
                                [l/2, w/2, -h/2],    # 2: bottom back right
                                [-l/2, w/2, -h/2],   # 3: bottom back left
                                [-l/2, -w/2, h/2],   # 4: top front left
                                [l/2, -w/2, h/2],    # 5: top front right
                                [l/2, w/2, h/2],     # 6: top back right
                                [-l/2, w/2, h/2],    # 7: top back left
                            ])
                            
                            # Rotate corners
                            rotation_matrix = quat.rotation_matrix
                            corners_rotated = corners_local @ rotation_matrix.T
                            
                            # Translate to center
                            corners_3d = corners_rotated + center
                            corners_list.append(corners_3d)
                        
                        return np.array(corners_list)
                
                LiDARInstance3DBoxes = Simple3DBoxes
        
        # Log to file instead of print (for DataLoader workers)
        import os
        import time
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🔍 Starting visualization for sample {index}\n")
        
        # Only save first few samples to avoid too many files
        if index > 5:
            return
        
        # Create output directory
        output_dir = "work_dirs/visualization_with_bboxes"
        os.makedirs(output_dir, exist_ok=True)
        
        # Get sample info
        sample_info = self.data_infos[index]
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}]   📊 Sample info: {sample_info['token']}, {len(sample_info['gt_boxes'])} GT boxes\n")
        
        # Get ground truth boxes
        gt_boxes = sample_info['gt_boxes']  # [N, 7] - center, size, orientation
        # Converter stored boxes in SECOND convention: dims [w, l, h], yaw = -yaw - pi/2
        # LiDARInstance3DBoxes expects [dx, dy, dz] aligned with x,y,z axes and standard yaw.
        # For visualization, convert to [l, w, h] and undo the yaw shift.
        if gt_boxes.shape[1] >= 7:
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, [3, 4]] = gt_boxes[:, [4, 3]]  # w,l,h -> l,w,h
            gt_boxes[:, 6] = gt_boxes[:, 6] + np.pi / 2.0
        gt_names = sample_info['gt_names']  # [N] - class names
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}]   🎯 GT classes: {set(gt_names)}\n")
            f.write(f"[{time.time()}]   📦 GT boxes shape: {gt_boxes.shape}\n")
            f.write(f"[{time.time()}]   📦 First 3 GT boxes:\n")
            for i in range(min(3, len(gt_boxes))):
                f.write(f"[{time.time()}]     Box {i}: center=({gt_boxes[i, 0]:.2f}, {gt_boxes[i, 1]:.2f}, {gt_boxes[i, 2]:.2f}), size=({gt_boxes[i, 3]:.2f}, {gt_boxes[i, 4]:.2f}, {gt_boxes[i, 5]:.2f}), yaw={gt_boxes[i, 6]:.2f}, class={gt_names[i]}\n")
        
        # Camera names
        camera_names = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 
                       'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
        
        # Create figure with subplots for each camera
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.flatten()
        
        # Process each camera
        for cam_idx, cam_name in enumerate(camera_names):
            # Get camera data
            cam_data = sample_info['cams'][cam_name]
            img_path = cam_data['data_path']
            
            # Load image
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                # Create blank image if not found
                img = np.zeros((800, 1600, 3), dtype=np.uint8)
                cv2.putText(img, f"Image not found", (50, 400), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            
            # Create LiDARInstance3DBoxes from ground truth
            if len(gt_boxes) > 0:
                # Convert nuScenes center coordinates to bottom-center for LiDARInstance3DBoxes
                # nuScenes: center origin (geometric center)
                # LiDARInstance3DBoxes: bottom-center origin
                gt_boxes_converted = gt_boxes.copy()
                gt_boxes_converted[:, 2] = gt_boxes[:, 2] - gt_boxes[:, 5] / 2  # z_center -> z_bottom
                
                # Convert to LiDARInstance3DBoxes format
                gt_boxes_lidar = LiDARInstance3DBoxes(gt_boxes_converted, box_dim=gt_boxes_converted.shape[-1])
                
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   🔄 Converted nuScenes center to bottom-center for {cam_name}\n")
                    f.write(f"[{time.time()}]   🔍 Original z range: [{gt_boxes[:, 2].min():.3f}, {gt_boxes[:, 2].max():.3f}]\n")
                    f.write(f"[{time.time()}]   🔍 Converted z range: [{gt_boxes_converted[:, 2].min():.3f}, {gt_boxes_converted[:, 2].max():.3f}]\n")
                
                # Debug: Check the shape of corners
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   🔍 DEBUG: gt_boxes_lidar.corners shape: {gt_boxes_lidar.corners.shape}\n")
                    f.write(f"[{time.time()}]   🔍 DEBUG: img shape: {img.shape}\n")
                
                # Use the existing lidar2img transformation from the data loader
                if 'lidar2img' in example:
                    # Debug: Check what's available in example
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   🔍 DEBUG: example keys: {list(example.keys())}\n")
                        f.write(f"[{time.time()}]   🔍 DEBUG: lidar2img type: {type(example['lidar2img'])}\n")
                        f.write(f"[{time.time()}]   🔍 DEBUG: lidar2img length: {len(example['lidar2img']) if hasattr(example['lidar2img'], '__len__') else 'no len'}\n")
                        f.write(f"[{time.time()}]   🔍 DEBUG: cam_idx: {cam_idx}\n")
                    
                    # lidar2img is a list of transformation matrices
                    if isinstance(example['lidar2img'], list) and len(example['lidar2img']) > cam_idx:
                        lidar2img_rt = example['lidar2img'][cam_idx]  # Use the pre-computed transformation
                        # Canonicalize: ensure translation is in last column
                        if (abs(lidar2img_rt[3, 3] - 1.0) < 1e-6 and
                            np.allclose(lidar2img_rt[:3, 3], 0, atol=1e-6) and
                            not np.allclose(lidar2img_rt[3, :3], 0, atol=1e-6)):
                            lidar2img_rt = lidar2img_rt.T
                            with open(log_file, 'a') as f:
                                f.write(f"[{time.time()}]   🔁 Transposed pre-computed lidar2img for {cam_name} to column convention\n")
                        with open(log_file, 'a') as f:
                            f.write(f"[{time.time()}]   ✅ Using pre-computed lidar2img for {cam_name}\n")
                            f.write(f"[{time.time()}]   🔍 DEBUG: lidar2img_rt shape: {lidar2img_rt.shape}\n")
                    else:
                        with open(log_file, 'a') as f:
                            f.write(f"[{time.time()}]   ⚠️ Pre-computed lidar2img not available for {cam_name}\n")
                else:
                    # Fallback: compute it manually using the same logic as the data loader
                    camera_matrix = cam_data['cam_intrinsic']  # [3, 3]
                    sensor2lidar_rotation = cam_data['sensor2lidar_rotation']  # [3, 3]
                    sensor2lidar_translation = cam_data['sensor2lidar_translation']  # [3]
                    
                    # Create lidar to camera transformation (inverse of sensor2lidar)
                    # FIX: Use the exact same logic as the data loader
                    # Compute lidar->camera transform from camera->lidar (sensor2lidar)
                    # x_lidar = R_sl @ x_cam + t_sl
                    # => x_cam = R_sl^{-1} @ x_lidar - R_sl^{-1} @ t_sl
                    lidar2cam_r = np.linalg.inv(sensor2lidar_rotation)
                    lidar2cam_t = -lidar2cam_r @ sensor2lidar_translation
                    lidar2cam_rt = np.eye(4)
                    lidar2cam_rt[:3, :3] = lidar2cam_r
                    lidar2cam_rt[:3, 3] = lidar2cam_t
                    
                    # Debug: Check the translation calculation
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   🔍 TRANSFORM DEBUG for {cam_name}:\n")
                        f.write(f"[{time.time()}]     - sensor2lidar_translation (t_sl): {sensor2lidar_translation}\n")
                        f.write(f"[{time.time()}]     - sensor2lidar_rotation (R_sl):\n{sensor2lidar_rotation}\n")
                        f.write(f"[{time.time()}]     - lidar2cam_r (R_lc = inv(R_sl)):\n{lidar2cam_r}\n")
                        f.write(f"[{time.time()}]     - lidar2cam_t (t_lc = -R_lc @ t_sl): {lidar2cam_t}\n")
                    
                    # Create camera intrinsic matrix (4x4)
                    viewpad = np.eye(4)
                    viewpad[:camera_matrix.shape[0], :camera_matrix.shape[1]] = camera_matrix
                    
                    # lidar2img must be K @ [R|t]; do NOT transpose.
                    lidar2img_rt = viewpad @ lidar2cam_rt
                    
                    # Debug: Check the transformation matrix
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   🔍 TRANSFORMATION DEBUG for {cam_name}:\n")
                        f.write(f"[{time.time()}]     - sensor2lidar_rotation shape: {sensor2lidar_rotation.shape}\n")
                        f.write(f"[{time.time()}]     - sensor2lidar_translation shape: {sensor2lidar_translation.shape}\n")
                        f.write(f"[{time.time()}]     - lidar2cam_rt:\n{lidar2cam_rt}\n")
                        f.write(f"[{time.time()}]     - camera_matrix:\n{camera_matrix}\n")
                        f.write(f"[{time.time()}]     - final lidar2img_rt (pre-canon):\n{lidar2img_rt}\n")

                    # Canonicalize fallback too if needed
                    if (abs(lidar2img_rt[3, 3] - 1.0) < 1e-6 and
                        np.allclose(lidar2img_rt[:3, 3], 0, atol=1e-6) and
                        not np.allclose(lidar2img_rt[3, :3], 0, atol=1e-6)):
                        lidar2img_rt = lidar2img_rt.T
                        with open(log_file, 'a') as f:
                            f.write(f"[{time.time()}]   🔁 Transposed fallback lidar2img for {cam_name} to column convention\n")
                            f.write(f"[{time.time()}]     - final lidar2img_rt (canon):\n{lidar2img_rt}\n")
                    
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   ⚠️ Using fallback lidar2img for {cam_name}\n")
                        f.write(f"[{time.time()}]   🔍 DEBUG: lidar2img_rt shape: {lidar2img_rt.shape}\n")
                
                # Use the existing visualization function
                try:
                    from plugin.track.util.core.image_vis import draw_lidar_bbox3d_on_img
                    
                    # Debug: Check coordinate systems
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   🔍 {cam_name} - GT boxes range: x[{gt_boxes[:, 0].min():.2f}, {gt_boxes[:, 0].max():.2f}], y[{gt_boxes[:, 1].min():.2f}, {gt_boxes[:, 1].max():.2f}], z[{gt_boxes[:, 2].min():.2f}, {gt_boxes[:, 2].max():.2f}]\n")
                        f.write(f"[{time.time()}]   🔍 {cam_name} - Camera matrix:\n{camera_matrix}\n")
                    
                    # Debug: Check what we're actually passing to the function
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   🔍 {cam_name} DEBUG:\n")
                        f.write(f"[{time.time()}]     - gt_boxes_lidar type: {type(gt_boxes_lidar)}\n")
                        f.write(f"[{time.time()}]     - gt_boxes_lidar has .corners: {hasattr(gt_boxes_lidar, 'corners')}\n")
                        f.write(f"[{time.time()}]     - lidar2img_rt shape: {lidar2img_rt.shape}\n")
                        f.write(f"[{time.time()}]     - img shape: {img.shape}\n")
                        if hasattr(gt_boxes_lidar, 'corners'):
                            corners = gt_boxes_lidar.corners
                            f.write(f"[{time.time()}]     - corners shape: {corners.shape}\n")
                            f.write(f"[{time.time()}]     - corners range: x[{corners[..., 0].min():.2f}, {corners[..., 0].max():.2f}], y[{corners[..., 1].min():.2f}, {corners[..., 1].max():.2f}], z[{corners[..., 2].min():.2f}, {corners[..., 2].max():.2f}]\n")
                    
                    # Use the existing visualization function
                    try:
                        # Add debug logging for Y coordinate analysis
                        corners_3d = gt_boxes_lidar.corners  # Shape: [N, 8, 3]
                        if corners_3d.shape[0] > 0:
                            # Project first few boxes to check Y coordinates
                            first_box_corners = corners_3d[0]  # [8, 3]
                            pts_4d = np.hstack([first_box_corners, np.ones((8, 1))])  # [8, 4]
                            pts_2d = pts_4d @ lidar2img_rt.T  # [8, 4]
                            
                            # Perspective division
                            pts_2d[:, 2] = np.clip(pts_2d[:, 2], a_min=1e-5, a_max=1e5)
                            pts_2d_normalized = pts_2d[:, :2] / pts_2d[:, 2:3]  # [8, 2]
                            
                            with open(log_file, 'a') as f:
                                f.write(f"[{time.time()}]   🔍 Y-COORDINATE DEBUG for {cam_name}:\n")
                                f.write(f"[{time.time()}]     - First box 3D Y range: [{first_box_corners[:, 1].min():.3f}, {first_box_corners[:, 1].max():.3f}]\n")
                                f.write(f"[{time.time()}]     - First box 2D Y range: [{pts_2d_normalized[:, 1].min():.1f}, {pts_2d_normalized[:, 1].max():.1f}]\n")
                                f.write(f"[{time.time()}]     - Image height: {img.shape[0]}\n")
                                f.write(f"[{time.time()}]     - Expected Y offset: {pts_2d_normalized[:, 1].mean() - img.shape[0]/2:.1f} pixels from center\n")
                        
                        # Test different transformation adjustments
                        test_y_flip = False  # Set to True to test Y-axis flip
                        y_offset = 0  # Try values like -10, -5, 5, 10 to adjust Y position
                        
                        if test_y_flip:
                            # Test Y-axis flip (common issue in coordinate systems)
                            adjusted_lidar2img_rt = lidar2img_rt.copy()
                            adjusted_lidar2img_rt[1, :] *= -1  # Flip Y-axis
                            img_with_boxes = draw_lidar_bbox3d_on_img(
                                gt_boxes_lidar, img, adjusted_lidar2img_rt, color=(0, 255, 0), thickness=5)
                            
                            # Ensure we get a single image, not a batch
                            if len(img_with_boxes.shape) == 4:
                                img_with_boxes = img_with_boxes[0]
                        elif y_offset != 0:
                            # Create adjusted transformation matrix
                            adjusted_lidar2img_rt = lidar2img_rt.copy()
                            adjusted_lidar2img_rt[1, 3] += y_offset  # Adjust Y translation
                            img_with_boxes = draw_lidar_bbox3d_on_img(
                                gt_boxes_lidar, img, adjusted_lidar2img_rt, color=(0, 255, 0), thickness=5)
                            
                            # Ensure we get a single image, not a batch
                            if len(img_with_boxes.shape) == 4:
                                img_with_boxes = img_with_boxes[0]
                        else:
                            img_with_boxes = draw_lidar_bbox3d_on_img(
                                gt_boxes_lidar, img, lidar2img_rt, color=(0, 255, 0), thickness=5)
                            
                            # Ensure we get a single image, not a batch
                            if len(img_with_boxes.shape) == 4:
                                # If it's a batch, take the first one
                                img_with_boxes = img_with_boxes[0]
                                with open(log_file, 'a') as f:
                                    f.write(f"[{time.time()}]   🔍 DEBUG: Fixed batch image shape from {img_with_boxes.shape} to {img_with_boxes.shape}\n")
                        
                        with open(log_file, 'a') as f:
                            f.write(f"[{time.time()}]   ✅ draw_lidar_bbox3d_on_img succeeded for {cam_name}\n")
                        
                    except Exception as e:
                        # If all fail, just use original image
                        img_with_boxes = img
                        with open(log_file, 'a') as f:
                            f.write(f"[{time.time()}]   ❌ draw_lidar_bbox3d_on_img failed for {cam_name}: {str(e)}\n")
                    
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   ✅ Drew {len(gt_boxes)} boxes on {cam_name}\n")
                    
                except Exception as e:
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   ❌ Error drawing boxes on {cam_name}: {str(e)}\n")
                    img_with_boxes = img
            else:
                img_with_boxes = img
            
            # Display image
            axes[cam_idx].imshow(img_with_boxes)
            axes[cam_idx].set_title(f'{cam_name}\n{len(gt_boxes)} GT boxes', fontsize=12)
            axes[cam_idx].axis('off')
            
            # Save individual camera image
            individual_path = os.path.join(output_dir, f"{cam_name}_sample_{index}.jpg")
            cv2.imwrite(individual_path, cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR))
        
        # Add overall title
        fig.suptitle(f'Multi-view Images with 3D Bounding Boxes - Sample {index}\n'
                    f'Scene: {sample_info["scene_token"]}\n'
                    f'GT Objects: {len(gt_boxes)} ({", ".join(set(gt_names))})', 
                    fontsize=16, y=0.98)
        
        # Save combined visualization
        plt.tight_layout()
        combined_path = os.path.join(output_dir, f"multiview_with_bboxes_sample_{index}.jpg")
        plt.savefig(combined_path, dpi=150, bbox_inches='tight')
        plt.close()  # Close figure to free memory
        
        # Check if files were actually saved
        files_saved = []
        for cam_name in camera_names:
            individual_path = os.path.join(output_dir, f"{cam_name}_sample_{index}.jpg")
            if os.path.exists(individual_path):
                files_saved.append(f"{cam_name}_sample_{index}.jpg")
        
        if os.path.exists(combined_path):
            files_saved.append(f"multiview_with_bboxes_sample_{index}.jpg")
        
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] ✅ Saved visualization for sample {index} to {output_dir}\n")
            f.write(f"[{time.time()}]    📁 Files saved: {len(files_saved)} files\n")
            f.write(f"[{time.time()}]    📂 Output dir exists: {os.path.exists(output_dir)}\n")
            f.write(f"[{time.time()}]    📂 Output dir size: {len(os.listdir(output_dir)) if os.path.exists(output_dir) else 'N/A'} files\n")

    def _save_combined_visualization(self, index, example, detection_result):
        """Save multi-view images with both GT boxes (green) and detection boxes (red) projected onto them.
        
        Args:
            index (int): Sample index
            example (dict): Processed data example
            detection_result (dict): Detection results from model
        """
        # Log to file instead of print (for DataLoader workers)
        import os
        import time
        import numpy as np
        import cv2
        import matplotlib.pyplot as plt
        try:
            from mmdet3d.core.bbox import LiDARInstance3DBoxes
        except Exception:
            try:
                from mmdet3d.structures.bbox_3d import LiDARInstance3DBoxes
            except Exception:
                from plugin.track.util.bbox_3d.lidar_box3d import LiDARInstance3DBoxes
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🔍 Starting combined GT + detection visualization for sample {index}\n")
            f.write(f"[{time.time()}] 🔍 Sample token: {sample_info['token']}\n")
            f.write(f"[{time.time()}] 🔍 Scene token: {sample_info['scene_token']}\n")
            f.write(f"[{time.time()}] 🔍 Timestamp: {sample_info.get('timestamp', 'N/A')}\n")
        
        # Only save first few samples to avoid too many files
        if index > 5:
            return
        
        # Create output directory
        output_dir = "work_dirs/combined_visualization"
        os.makedirs(output_dir, exist_ok=True)
        
        # Get sample info
        sample_info = self.data_infos[index]
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}]   📊 Sample info: {sample_info['token']}\n")
            f.write(f"[{time.time()}]   🔍 Detection result keys: {list(detection_result.keys())}\n")
        
        # Extract detection boxes
        if 'boxes_3d' in detection_result and 'scores_3d' in detection_result:
            # Filter by confidence threshold
            score_threshold = 0.1
            scores = detection_result['scores_3d']
            if hasattr(scores, 'cpu'):
                scores = scores.cpu().numpy()
            else:
                scores = scores.numpy()
            
            valid_inds = scores > score_threshold
            if valid_inds.sum() > 0:
                # Get the LiDARInstance3DBoxes object
                det_boxes_obj = detection_result['boxes_3d']
                
                # Apply the same filtering to the boxes object
                det_boxes_obj = det_boxes_obj[valid_inds]
                det_scores = scores[valid_inds]
                
                # Get the tensor from the boxes object
                det_boxes = det_boxes_obj.tensor
                if hasattr(det_boxes, 'cpu'):
                    det_boxes = det_boxes.cpu().numpy()
                else:
                    det_boxes = det_boxes.numpy()
                
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   ✅ Found {len(det_boxes)} detections above threshold {score_threshold}\n")
                    f.write(f"[{time.time()}]   📦 Detection boxes shape: {det_boxes.shape}\n")
                    f.write(f"[{time.time()}]   📊 Score range: [{det_scores.min():.3f}, {det_scores.max():.3f}]\n")
                    f.write(f"[{time.time()}]   🔍 Box format: {det_boxes.shape[-1]}D (x,y,z,w,l,h,yaw,vx,vy)\n")
            else:
                det_boxes = np.array([])
                det_scores = np.array([])
                det_boxes_obj = None
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   ⚠️ No detections above threshold {score_threshold}\n")
        else:
            det_boxes = np.array([])
            det_scores = np.array([])
            det_boxes_obj = None
            with open(log_file, 'a') as f:
                f.write(f"[{time.time()}]   ❌ No detection boxes found in result\n")
        
        # Load GT boxes for comparison (same as GT visualization)
        sample_info = self.data_infos[index]
        gt_boxes = sample_info['gt_boxes']  # [N, 7] - center, size, orientation
        gt_names = sample_info['gt_names']  # [N] - class names
        
        # Convert GT boxes format (same as GT visualization)
        # Converter stored boxes in SECOND convention: dims [w, l, h], yaw = -yaw - pi/2
        # LiDARInstance3DBoxes expects [dx, dy, dz] aligned with x,y,z axes and standard yaw.
        # For visualization, convert to [l, w, h] and undo the yaw shift.
        if gt_boxes.shape[1] >= 7:
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, [3, 4]] = gt_boxes[:, [4, 3]]  # w,l,h -> l,w,h
            gt_boxes[:, 6] = gt_boxes[:, 6] + np.pi / 2.0
        
        # Convert nuScenes center coordinates to bottom-center for LiDARInstance3DBoxes
        # nuScenes: center origin (geometric center)
        # LiDARInstance3DBoxes: bottom-center origin
        gt_boxes_converted = gt_boxes.copy()
        gt_boxes_converted[:, 2] = gt_boxes[:, 2] - gt_boxes[:, 5] / 2  # z_center -> z_bottom
        
        # Create LiDARInstance3DBoxes for GT
        gt_boxes_lidar = LiDARInstance3DBoxes(gt_boxes_converted, box_dim=gt_boxes_converted.shape[-1])
        
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}]   📊 GT boxes: {len(gt_boxes)} objects\n")
            f.write(f"[{time.time()}]   📊 GT classes: {set(gt_names)}\n")
            f.write(f"[{time.time()}]   📊 GT boxes range: x[{gt_boxes[:, 0].min():.3f}, {gt_boxes[:, 0].max():.3f}], y[{gt_boxes[:, 1].min():.3f}, {gt_boxes[:, 1].max():.3f}], z[{gt_boxes[:, 2].min():.3f}, {gt_boxes[:, 2].max():.3f}]\n")
            f.write(f"[{time.time()}]   📊 Detection boxes range: x[{det_boxes[:, 0].min():.3f}, {det_boxes[:, 0].max():.3f}], y[{det_boxes[:, 1].min():.3f}, {det_boxes[:, 1].max():.3f}], z[{det_boxes[:, 2].min():.3f}, {det_boxes[:, 2].max():.3f}]\n")
        
        # Camera names
        camera_names = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 
                       'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
        
        # Create figure with subplots for each camera
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.flatten()
        
        # Process each camera
        for cam_idx, cam_name in enumerate(camera_names):
            # Get camera data
            cam_data = sample_info['cams'][cam_name]
            img_path = cam_data['data_path']
            
            # Load image
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                # Create blank image if not found
                img = np.zeros((800, 1600, 3), dtype=np.uint8)
                cv2.putText(img, f"Image not found", (50, 400), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            
            # Get lidar2img transformation from the dataset's data_infos (needed for both GT and detection)
            cam_data = sample_info['cams'][cam_name]
            
            # Get camera intrinsics and extrinsics (same as GT visualization)
            cam_intrinsic = cam_data['cam_intrinsic']
            sensor2lidar_rotation = cam_data['sensor2lidar_rotation']  # [3, 3]
            sensor2lidar_translation = cam_data['sensor2lidar_translation']  # [3]
            
            # Convert sensor2lidar to lidar2cam (same as GT visualization)
            lidar2cam_r = np.linalg.inv(sensor2lidar_rotation)
            lidar2cam_t = sensor2lidar_translation @ lidar2cam_r.T
            
            # Build the transformation matrix manually (same as in prepare_test_data)
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r
            lidar2cam_rt[:3, 3] = -lidar2cam_t
            
            # Build viewpad
            viewpad = np.eye(4)
            viewpad[:3, :3] = cam_intrinsic
            
            # Compute lidar2img transformation
            lidar2img_rt = viewpad @ lidar2cam_rt
            
            with open(log_file, 'a') as f:
                f.write(f"[{time.time()}]   ✅ Computed lidar2img for {cam_name}\n")
                f.write(f"[{time.time()}]   🔍 DEBUG: lidar2img_rt shape: {lidar2img_rt.shape}\n")
            
            # Draw both GT boxes (green) and detection boxes (red) on the same image
            img_with_boxes = img.copy()
            
            # Draw GT boxes first (green) - only first 3 for debugging
            gt_boxes_drawn = 0
            try:
                from plugin.track.util.core.image_vis import draw_lidar_bbox3d_on_img
                
                # For debugging: only draw first 3 GT boxes
                if len(gt_boxes_lidar) > 0:
                    gt_boxes_debug = gt_boxes_lidar[:3]  # Only first 3 boxes
                    img_with_boxes = draw_lidar_bbox3d_on_img(
                        gt_boxes_debug, img_with_boxes, lidar2img_rt, color=(0, 255, 0), thickness=2)
                else:
                    img_with_boxes = img_with_boxes
                
                # Ensure we get a single image, not a batch
                if len(img_with_boxes.shape) == 4:
                    img_with_boxes = img_with_boxes[0]
                
                # Count how many GT boxes were actually drawn (visible in this camera view)
                # Check which GT boxes are in front of the camera (positive z in camera coordinates)
                gt_corners = gt_boxes_lidar.corners  # [N, 8, 3]
                gt_centers = gt_boxes_lidar.gravity_center  # [N, 3]
                
                # Transform GT centers to camera coordinates
                gt_centers_homo = np.concatenate([gt_centers, np.ones((len(gt_centers), 1))], axis=1)  # [N, 4]
                gt_centers_cam = (lidar2img_rt @ gt_centers_homo.T).T  # [N, 4]
                
                # Check which boxes are in front of camera (positive z in camera coordinates)
                gt_visible = gt_centers_cam[:, 2] > 0  # [N]
                gt_boxes_drawn = min(3, gt_visible.sum())  # Only count first 3 for debugging
                
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   ✅ Drew {gt_boxes_drawn} GT boxes (green) on {cam_name}\n")
                    f.write(f"[{time.time()}]   🔍 GT visibility check: {gt_visible.sum()}/{len(gt_boxes)} boxes in front of camera\n")
                    if gt_visible.sum() > 0:
                        f.write(f"[{time.time()}]   🔍 GT camera z range: [{gt_centers_cam[gt_visible, 2].min():.3f}, {gt_centers_cam[gt_visible, 2].max():.3f}]\n")
                
            except Exception as e:
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   ❌ Error drawing GT boxes on {cam_name}: {str(e)}\n")
                img_with_boxes = img
            
            # Draw detection boxes on top (red)
            det_boxes_drawn = 0
            if len(det_boxes) > 0:
                # The detection boxes are already in the correct format from the model
                # They should already be in bottom-center format since the model outputs LiDARInstance3DBoxes
                # Commented out z-conversion - using original model coordinates
                # det_boxes_converted = det_boxes.copy()
                # det_boxes_converted[:, 2] = det_boxes[:, 2] - det_boxes[:, 5] / 2  # z_center -> z_bottom
                
                # Convert to LiDARInstance3DBoxes format (using original coordinates)
                det_boxes_lidar = LiDARInstance3DBoxes(det_boxes, box_dim=det_boxes.shape[-1])
                
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}]   🔄 Converted detection boxes to bottom-center for {cam_name}\n")
                    f.write(f"[{time.time()}]   📦 Detection boxes range: x[{det_boxes[:, 0].min():.3f}, {det_boxes[:, 0].max():.3f}], y[{det_boxes[:, 1].min():.3f}, {det_boxes[:, 1].max():.3f}], z[{det_boxes[:, 2].min():.3f}, {det_boxes[:, 2].max():.3f}]\n")
                
                # Draw detection boxes on top of GT boxes (red) - only first 3 for debugging
                try:
                    # For debugging: only draw first 3 detection boxes
                    if len(det_boxes_lidar) > 0:
                        det_boxes_debug = det_boxes_lidar[:3]  # Only first 3 boxes
                        img_with_boxes = draw_lidar_bbox3d_on_img(
                            det_boxes_debug, img_with_boxes, lidar2img_rt, color=(255, 0, 0), thickness=3)
                    else:
                        img_with_boxes = img_with_boxes
                    
                    # Ensure we get a single image, not a batch
                    if len(img_with_boxes.shape) == 4:
                        img_with_boxes = img_with_boxes[0]
                    
                    # Count how many detection boxes were actually drawn (visible in this camera view)
                    # Check which detection boxes are in front of the camera (positive z in camera coordinates)
                    det_centers = det_boxes_lidar.gravity_center  # [N, 3]
                    
                    # Transform detection centers to camera coordinates
                    det_centers_homo = np.concatenate([det_centers, np.ones((len(det_centers), 1))], axis=1)  # [N, 4]
                    det_centers_cam = (lidar2img_rt @ det_centers_homo.T).T  # [N, 4]
                    
                    # Check which boxes are in front of camera (positive z in camera coordinates)
                    det_visible = det_centers_cam[:, 2] > 0  # [N]
                    det_boxes_drawn = min(3, det_visible.sum())  # Only count first 3 for debugging
                    
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   ✅ Drew {det_boxes_drawn} detection boxes (red) on {cam_name}\n")
                        f.write(f"[{time.time()}]   🔍 Detection visibility check: {det_visible.sum()}/{len(det_boxes)} boxes in front of camera\n")
                        if det_visible.sum() > 0:
                            f.write(f"[{time.time()}]   🔍 Detection camera z range: [{det_centers_cam[det_visible, 2].min():.3f}, {det_centers_cam[det_visible, 2].max():.3f}]\n")
                    
                except Exception as e:
                    with open(log_file, 'a') as f:
                        f.write(f"[{time.time()}]   ❌ Error drawing detection boxes on {cam_name}: {str(e)}\n")
            else:
                # No detection boxes, but we still have GT boxes
                det_boxes_drawn = 0
            
            # Display image
            axes[cam_idx].imshow(img_with_boxes)
            axes[cam_idx].set_title(f'{cam_name}\n{gt_boxes_drawn} GT (green) + {det_boxes_drawn} Det (red)', fontsize=12)
            axes[cam_idx].axis('off')
            
            # Save individual camera image
            individual_path = os.path.join(output_dir, f"{cam_name}_combined_sample_{index}.jpg")
            cv2.imwrite(individual_path, cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR))
        
        # Add overall title
        fig.suptitle(f'Combined GT + Detection Results - Sample {index}\n'
                    f'Scene: {sample_info["scene_token"]}\n'
                    f'Total GT: {len(gt_boxes)} objects | Total Detections: {len(det_boxes)} (score > {score_threshold})\n'
                    f'Note: Individual camera views show boxes visible in that view', 
                    fontsize=16, y=0.98)
        
        # Save combined visualization
        plt.tight_layout()
        combined_path = os.path.join(output_dir, f"combined_multiview_sample_{index}.jpg")
        plt.savefig(combined_path, dpi=150, bbox_inches='tight')
        plt.close()  # Close figure to free memory
        
        # Check if files were actually saved
        files_saved = []
        for cam_name in camera_names:
            individual_path = os.path.join(output_dir, f"{cam_name}_combined_sample_{index}.jpg")
            if os.path.exists(individual_path):
                files_saved.append(f"{cam_name}_combined_sample_{index}.jpg")
        
        if os.path.exists(combined_path):
            files_saved.append(f"combined_multiview_sample_{index}.jpg")
        
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] ✅ Saved combined GT + detection visualization for sample {index} to {output_dir}\n")
            f.write(f"[{time.time()}]    📁 Files saved: {len(files_saved)} files\n")

    # ============================================================================
    # SEPARATE VISUALIZATION FUNCTIONS (COMMENTED OUT)
    # ============================================================================
    # If you need separate GT and detection visualizations instead of combined,
    # uncomment these functions and comment out the combined visualization calls.
    # 
    # def _save_gt_visualization(self, index, example):
    #     """Save multi-view images with only GT boxes (green) projected onto them.
    #     
    #     Args:
    #         index (int): Sample index
    #         example (dict): Processed data example
    #     """
    #     # Implementation would be similar to _save_combined_visualization but only draw GT boxes
    #     pass
    # 
    # def _save_detection_visualization(self, index, example, detection_result):
    #     """Save multi-view images with only detection boxes (red) projected onto them.
    #     
    #     Args:
    #         index (int): Sample index
    #         example (dict): Processed data example
    #         detection_result (dict): Detection results from model
    #     """
    #     # Implementation would be similar to _save_combined_visualization but only draw detection boxes
    #     pass
    # 
    # ============================================================================
    # COMBINED VISUALIZATION FUNCTIONS (ACTIVE)
    # ============================================================================

    def visualize_combined_results(self, results, max_samples=5):
        """Visualize combined GT + detection results for the first few samples.
        
        Args:
            results (list[dict]): Detection results from model inference
            max_samples (int): Maximum number of samples to visualize
        """
        import os
        import time
        log_file = "work_dirs/dataset_debug.log"
        os.makedirs("work_dirs", exist_ok=True)
        
        with open(log_file, 'a') as f:
            f.write(f"[{time.time()}] 🎯 Starting combined GT + detection visualization for {min(len(results), max_samples)} samples\n")
        
        for i in range(min(len(results), max_samples)):
            try:
                # Get the processed data for this sample with lidar2img transformations
                # We need to call prepare_test_data to get the proper transformations
                # but we'll temporarily disable GT visualization
                original_visualize_gt = getattr(self, '_visualize_gt', False)
                self._visualize_gt = False  # Temporarily disable GT visualization
                
                example = self.prepare_test_data(i)
                detection_result = results[i]
                
                # Restore GT visualization setting
                self._visualize_gt = original_visualize_gt
                
                # Add debug info about the detection result
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}] 🔍 Sample {i} - Detection result type: {type(detection_result)}\n")
                    if detection_result is not None:
                        f.write(f"[{time.time()}] 🔍 Sample {i} - Detection result keys: {list(detection_result.keys())}\n")
                        if 'boxes_3d' in detection_result:
                            boxes = detection_result['boxes_3d']
                            f.write(f"[{time.time()}] 🔍 Sample {i} - Boxes type: {type(boxes)}, shape: {getattr(boxes, 'tensor', 'N/A')}\n")
                        if 'scores_3d' in detection_result:
                            scores = detection_result['scores_3d']
                            f.write(f"[{time.time()}] 🔍 Sample {i} - Scores shape: {scores.shape}, range: [{scores.min():.3f}, {scores.max():.3f}]\n")
                
                # Call the combined visualization function
                self._save_combined_visualization(i, example, detection_result)
                
            except Exception as e:
                with open(log_file, 'a') as f:
                    f.write(f"[{time.time()}] ❌ Error visualizing detection for sample {i}: {str(e)}\n")
                print(f"Detection visualization error for sample {i}: {e}")
                import traceback
                traceback.print_exc()


def output_to_nusc_box(detection):
    """Convert the output to the box class in the nuScenes.

    Args:
        detection (dict): Detection results.

            - boxes_3d (:obj:`BaseInstance3DBoxes`): Detection bbox.
            - scores_3d (torch.Tensor): Detection scores.
            - labels_3d (torch.Tensor): Predicted box labels.
            - tracking (bool): if convert for tracking evaluation

    Returns:
        list[:obj:`NuScenesBox`]: List of NuScenesTrackingBoxes.
    """
    box3d = detection['boxes_3d']
    scores = detection['scores_3d'].numpy()
    # overwrite the scores with the tracking scores
    if 'track_scores' in detection.keys() and detection['track_scores'] is not None:
        scores = detection['track_scores'].numpy()
    labels = detection['labels_3d'].numpy()

    if 'track_ids' in detection.keys() and detection['track_ids'] is not None:
        track_ids = detection['track_ids'].numpy()
    else:
        track_ids = [None for _ in range(len(box3d))]

    box_gravity_center = box3d.gravity_center.numpy()
    box_dims = box3d.dims.numpy()
    box_yaw = box3d.yaw.numpy()
    # TODO: check whether this is necessary
    # with dir_offset & dir_limit in the head
    box_yaw = -box_yaw - np.pi / 2

    box_list = []
    for i in range(len(box3d)):
        quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw[i])
        velocity = (*box3d.tensor[i, 7:9], 0.0)
        # velo_val = np.linalg.norm(box3d[i, 7:9])
        # velo_ori = box3d[i, 6]
        # velocity = (
        # velo_val * np.cos(velo_ori), velo_val * np.sin(velo_ori), 0.0)
        box = NuScenesTrackingBox(
            box_gravity_center[i],
            box_dims[i],
            quat,
            label=labels[i],
            score=scores[i],
            velocity=velocity,
            token=str(track_ids[i]))
        box_list.append(box)
    return box_list


def lidar_nusc_box_to_global(info,
                             boxes,
                             classes,
                             eval_configs,
                             eval_version='detection_cvpr_2019'):
    """Convert the box from ego to global coordinate.

    Args:
        info (dict): Info for a specific sample data, including the
            calibration information.
        boxes (list[:obj:`NuScenesBox`]): List of predicted NuScenesBoxes.
        classes (list[str]): Mapped classes in the evaluation.
        eval_configs (object): Evaluation configuration object.
        eval_version (str): Evaluation version.
            Default: 'detection_cvpr_2019'

    Returns:
        list: List of standard NuScenesBoxes in the global
            coordinate.
    """
    box_list = []
    for box in boxes:
        # Move box to ego vehicle coord system
        box.rotate(pyquaternion.Quaternion(info['lidar2ego_rotation']))
        box.translate(np.array(info['lidar2ego_translation']))
        # filter det in ego.
        cls_range_map = eval_configs.class_range
        radius = np.linalg.norm(box.center[:2], 2)
        det_range = cls_range_map[classes[box.label]]
        if radius > det_range:
            continue
        # Move box to global coord system
        box.rotate(pyquaternion.Quaternion(info['ego2global_rotation']))
        box.translate(np.array(info['ego2global_translation']))
        box_list.append(box)
    return box_list


def _test():

    file_client_args = dict(backend='disk')
    point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    voxel_size = [0.2, 0.2, 8]

    img_norm_cfg = dict(
        mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
    dataset_type = 'NuScenesTrackDataset'
    data_root = 'data/nuscenes/'
    class_names = [
        'car', 'truck', 'bus', 'trailer',
        'motorcycle', 'bicycle', 'pedestrian',
    ]
    input_modality = dict(
        use_lidar=True,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False)
    train_pipeline = [
        dict(
            type='LoadPointsFromFile',
            coord_type='LIDAR',
            load_dim=5,
            use_dim=5,
            file_client_args=file_client_args),
        dict(type='LoadMultiViewImageFromFiles'),
        dict(
            type='LoadPointsFromMultiSweeps',
            sweeps_num=1,
            use_dim=[0, 1, 2, 3, 4],
            file_client_args=file_client_args,
            pad_empty_sweeps=True,
            remove_close=True),
        dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
        dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
        dict(type='ObjectNameFilter', classes=class_names),
        dict(type='Normalize3D', **img_norm_cfg),
        dict(type='Pad3D', size_divisor=32)]

    train_pipeline_post = [
        dict(type='FormatBundle3DTrack', class_names=class_names),
        dict(type='Collect3D', keys=[
             'points', 'gt_bboxes_3d', 'gt_labels_3d', 'img'])
    ]

    data = dict(
        samples_per_gpu=1,
        workers_per_gpu=4,
        train=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=data_root + 'track_infos_train.pkl',  # this is user generated
            pipeline_single=train_pipeline,
            pipeline_post=train_pipeline_post,
            classes=class_names,
            modality=input_modality,
            test_mode=False,
            use_valid_flag=True,
            box_type_3d='LiDAR'),)

    from plugin.track.datasets.pipelines.mutr_pipelines import FormatBundle3DTrack
    from mmdet3d.datasets import build_dataset

    dataset = build_dataset(data['train'])

    from IPython import embed
    embed()


if __name__ == '__main__':
    _test()
