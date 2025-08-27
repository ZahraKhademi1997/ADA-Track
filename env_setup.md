# Conda Environment Setup
## Conda environment for Cuda 12.4
```
conda create -n 3DMOT python=3.9 -y
conda activate 3DMOT
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

```

## mm library dependencies for Cuda 12.4
```
pip install -U openmim
mim install "mmengine>=0.10,<1.0"
mim install "mmcv>=2.0.0rc4,<2.2.0"
pip install "mmdet==3.2.0"
mim install "mmdet3d>=1.4,<2.0"
pip install "mmsegmentation>=1.2,<2.0"
```

## Code dependencies
```
pip install "numpy>=1.21" einops tqdm shapely pyquaternion pyyaml
pip install -f https://data.pyg.org/whl/torch-2.6.0+cu124.html \
  pyg_lib torch-scatter torch-sparse torch-cluster torch-spline-conv
pip install torch-geometric==2.6.* 
```

## nuScenes Developer Kit
```
pip uninstall -y openxlab opendatalab openmim
pip install -U "requests>=2.31,<3"
pip check
pip install nuscenes-devkit==1.1.10 motmetrics==1.1.3
```

# Running
## Inference
```
PYTHONPATH=/home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main:$PYTHONPATH python ./tools/test.py     /home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main/plugin/configs/ada_track_petr.py     /home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main/work_dirs/pretrained/ada_track_petr_epoch24.pth     --seed 42     --eval map     --out work_dirs/results
```

## Training on 8 GPUs
```
PYTHONPATH=/home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main:$PYTHONPATH python ./tools/train_tracker.py /home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main/plugin/configs/ada_track_petr.py 8 --out work_dirs/results --seed 42
```

## Training on single GPU
```
PYTHONPATH=/home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main:$PYTHONPATH \
python ./tools/train_tracker.py \
/home/zahra/Documents/Projects/prototype/3D-MOTR-codes/SOTA_models/ADA-Track-main/plugin/configs/ada_track_petr.py \
--work-dir /home/zahra/Documents/Projects/prototype/3D-MOTR-codes/Reproduced/ADA-Track/work_dirs/train \
--seed 42
```

# Sanity Check
## Torch
```
conda list | grep torch
torch                     2.6.0+cu124              pypi_0    pypi
torch-cluster             1.6.3+pt26cu124          pypi_0    pypi
torch-geometric           2.6.1                    pypi_0    pypi
torch-scatter             2.1.2+pt26cu124          pypi_0    pypi
torch-sparse              0.6.18+pt26cu124          pypi_0    pypi
torch-spline-conv         1.2.2+pt26cu124          pypi_0    pypi
torchaudio                2.6.0+cu124              pypi_0    pypi
torchvision               0.21.0+cu124             pypi_0    pypi
```

## mm libraries
```
conda list | grep mm
comm                      0.2.3                    pypi_0    pypi
mmcv                      2.1.0                    pypi_0    pypi
mmdet                     3.2.0                    pypi_0    pypi
mmdet3d                   1.4.0                    pypi_0    pypi
mmengine                  0.10.7                   pypi_0    pypi
mmsegmentation            1.2.2                    pypi_0    pypi
```

# Debuging
## REading consistence info from log file
```
tail -100 work_dirs/dataset_debug.log
```

## Model registry
```
find plugin/track/models -name "*.py" -exec grep -l "@MODELS.register_module()" {} \;
```

## Finding the closest match across mm libraries
```
python -c "import mmdet; print([x for x in dir(mmdet) if 'core' in x.lower() or 'eval' in x.lower()])"
```

# 3D Bounding Box Visualization Fixes

## Z-Origin Mismatch Issue

### Problem Description
When visualizing 3D bounding boxes on multi-view camera images, there was a systematic vertical misalignment where boxes appeared shifted upward from their corresponding objects. This was caused by a coordinate system mismatch between:

- **nuScenes annotations**: Use **center origin** (geometric center of the box)
- **MMDet3D's LiDARInstance3DBoxes**: Expects **bottom-center origin** (bottom of the box)

### Technical Details
The `LiDARInstance3DBoxes.corners` method uses relative origin `(0.5, 0.5, 0)` which corresponds to the bottom-center of the box. When nuScenes center coordinates are passed directly to `LiDARInstance3DBoxes`, the corners are computed relative to the wrong origin, causing a vertical offset of approximately `height/2`.

### Solution Implemented
In `plugin/track/datasets/nusc_track_dataset.py`, before creating `LiDARInstance3DBoxes`, we convert the z-coordinates from center to bottom-center:

```python
# Convert nuScenes center coordinates to bottom-center for LiDARInstance3DBoxes
gt_boxes_converted = gt_boxes.copy()
gt_boxes_converted[:, 2] = gt_boxes[:, 2] - gt_boxes[:, 5] / 2  # z_center -> z_bottom
gt_boxes_lidar = LiDARInstance3DBoxes(gt_boxes_converted, box_dim=gt_boxes_converted.shape[-1])
```

### Verification
The fix includes debug logging to verify the conversion:
- Original z range: Shows nuScenes center coordinates
- Converted z range: Shows bottom-center coordinates after conversion
- Boxes should now align properly with ground truth objects in all camera views

### Related Files
- `plugin/track/datasets/nusc_track_dataset.py`: Main fix implementation
- `plugin/track/util/bbox_3d/lidar_box3d.py`: LiDARInstance3DBoxes implementation showing bottom-center origin