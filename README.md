# 3D Grasp Transfer: Surface-Aware 6-DoF Grasp Detection with Sparse Window Attention

[Hang Yu](https://rh.nankai.edu.cn/info/1038/1443.htm), [Zhenjie Zhao](https://rh.nankai.edu.cn/info/1016/1169.htm), [Haochong Chen](https://rh.nankai.edu.cn/info/1037/1360.htm), [Xuebo Zhang](https://rh.nankai.edu.cn/info/1016/1136.htm)

[IEEE Robotics and Automation Letters](https://doi.org/10.1109/LRA.2026.3762840)
* The experimental video can be found [here](https://www.youtube.com/watch?v=bjAjpQYosNQ).

## Introduction

Grasping unknown objects from cluttered scenes is a crucial capability for general-purpose robots. Existing voxel-based grasp detection models heavily rely on local feature aggregation through dense convolutions, which limits their ability to capture long-range dependencies. Moreover, they overlook the local constraints imposed by sparse surface voxels. To constrain grasp points and model long-range dependencies in cluttered scenes, we propose 3D Grasp Transfer, a sparse grasp network with the sparse window attention mechanism. Specifically, we first extract the Truncated Signed Distance Function (TSDF) representation of the scene at three different scales using dense convolutional networks. Next, we employ 3D transformer blocks to aggregate features over non-empty voxels while constraining grasp points to object surfaces. Finally, we progressively reconstruct the complete scene in a coarse-to-fine manner and predict reliable grasp candidates. Simulation results demonstrate that our method outperforms the latest baselines by more than 11% in terms of grasp success rates and declutter rates. In real-world experiments, the improvement exceeds 16%, further validating the effectiveness of the proposed method. our results are shown in `data/result`.
![overview](image/theory.jpg)

* [Installation](#installation)
* [Data Generation](#data-generation)
* [Training](#training)
* [Simulated Grasping](#simulated-grasping)
* [Pre-trained Models and Pre-generated Data](#pre-trained-models-and-pre-generated-data)
* [Related Repositories](#related-repositories)
* [Citing](#citing)

## Installation

1. Install the full version of CUDA Toolkit 11.1 and add `src` to the Python search path.
```
export PYTHONPATH=/path/to/transfer/src:$PYTHONPATH
```

2. Create a conda environment.
```
conda create -n transfer python=3.8
```

3. Activate the conda environment.
```
conda activate transfer
```

4. Install in the conda environment.
```
conda install pytorch-gpu=1.10.0 torchvision=0.9 cudatoolkit=11.1
```

5. Install packages list in [requirements.txt](requirements.txt).
```
pip install -r requirements.txt
```

6. Then install `torch-scatter` following [here](https://github.com/rusty1s/pytorch_scatter), based on `pytorch` version and `cuda` version.
```
pip install torch-scatter -f https://data.pyg.org/whl/torch-1.10.0+cu111.html
```

7. Go to the root directory and install using `pip`.

```
pip install -e .
```

9. Build ConvONets dependents by running
```
python scripts/convonet_setup.py build_ext --inplace
```

## Data Generation

Pile scenario:

```bash
python scripts/generate_data_parallel.py --scene pile --object-set pile/train --num-grasps 16000000 --save-scene ./data/pile/data_pile_train_random_raw_16M --num-proc 1 --terminal-num 0 --grasps-per-scene 480
```

Packed scenario:
```bash
python scripts/generate_data_parallel.py --scene packed --object-set packed/train --num-grasps 4000000 --save-scene ./data/pile/data_packed_train_random_raw_4M --num-proc 1 --terminal-num 0
```

### Data clean and processing

First clean and balance the data using:
(pile)
```bash
python scripts/clean_balance_data.py ./data/pile/data_pile_train_random_raw_16M
```
(packed)
```bash
python scripts/clean_balance_data.py ./data/pile/data_packed_train_random_raw_4M
```

Then construct the dataset (add noise):
(pile)
```bash
python scripts/construct_dataset_parallel.py --num-proc 1 --single-view --add-noise dex ./data/pile/data_pile_train_random_raw_16M ./data/new_dataset/data_pile_train_random_new_16M
```
(packed)
```bash
python scripts/construct_dataset_parallel.py --num-proc 1 --single-view --add-noise dex ./data/pile/data_packed_train_random_raw_4M ./data/new_dataset/data_packed_train_random_new_4M
```

### Save occupancy data

(pile)
```bash
python scripts/save_occ_data_parallel.py ./data/pile/data_pile_train_random_raw_16M 100000 2 --num-proc 1
```
(packed)
```bash
python scripts/save_occ_data_parallel.py ./data/pile/data_packed_train_random_raw_4M/ 100000 2 --num-proc 1
```


## Training

### Train 3D Grasp Transfer

Run:
(pile)
```bash
python scripts/train_grasp_transfer.py --config config.yml --gpus 1 --scene pile --num 16
```
(packed)
```bash
python scripts/train_grasp_transfer.py --config config.yml --gpus 1 --scene packed --num 4
```

## Simulated Grasping

Run:
(pile)
```bash
python scripts/sim_grasp_multiple.py --num-view 1 --object-set pile/test --scene pile --num-rounds 100 --sideview --add-noise dex --force --best --model data/models/transfer_pile.ckpt --type tg --result-path data/result/pile.json --config config.yml
```
(packed)
```bash
python scripts/sim_grasp_multiple.py --num-view 1 --object-set packed/test --scene packed --num-rounds 100 --sideview --add-noise dex --force --best --model data/models/transfer_packed.ckpt --type tg --result-path data/result/packed.json --config config.yml
```

This commands will run experiment with each seed specified in the arguments.


## Pre-trained Models and Pre-generated Data

### Pre-trained models

Pretrained models are in the [data.zip](https://huggingface.co/lalayh/transfer/resolve/main/data.zip). They are in `data/models`.

### Pre-generated data

Data generation is very costly, so we upload the generated data . However, the occupancy data of [GIGA](https://github.com/UT-Austin-RPL/GIGA) exceeds 100 GB; therefore, we only uploaded the processed dataset. The new dataset alone is still sufficient to train our model and [VGN](https://github.com/ethz-asl/vgn). After downloading, extract it to the data folder under the repo's root.

| Raw data | Processed data |
| ----------- | ----------- |
| pile | [new dataset](https://huggingface.co/datasets/lalayh/Processed_data/resolve/main/new_dataset.zip) |

## Related Repositories

1. Our code is largely based on [GIGA](https://github.com/UT-Austin-RPL/GIGA) and [former3d](https://github.com/alibaba-damo-academy/former3d)

## Citing

```
@article{11843929,
 author = {Yu, Hang and Zhao, Zhenjie and Chen, Haochong and Zhang, Xuebo},
 journal = {IEEE Robotics and Automation Letters},
 title = {3D Grasp Transfer: Surface-Aware 6-DoF Grasp Detection with Sparse Window Attention},
 year = {2026},
 volume={},
 number={},
 pages={1-8}
}
```
