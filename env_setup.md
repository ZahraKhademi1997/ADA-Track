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