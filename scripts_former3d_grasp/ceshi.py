from vgn.utils import visual
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

a = np.load(Path("/home/lthpc/yuhang/networks/giga/data/new_dataset/data_pile_train_random_new_16M/scenes/172111eff62846f5902df9470bae5252.npz"))
input = a["grid"]
b = np.load(Path("/home/lthpc/yuhang/networks/giga/data/new_dataset/data_pile_train_random_new_16M/scenes_label/172111eff62846f5902df9470bae5252.npz"))
label = b["tsdf"]
visual.plot_voxel_grid(input[0])
tsdf_real = label + 2
tsdf_real[tsdf_real <= 1.2] = 0
tsdf_real[tsdf_real >= 2.7] = 0
visual.plot_voxel_grid(tsdf_real)
plt.show(block=True)