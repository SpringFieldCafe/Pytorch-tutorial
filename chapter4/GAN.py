import torch
import torch.nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(20261129)
np.random.seed(20261129)

BATCH_SIZE=64
LR_G=0.001
LR_D=0.001
N_IDEAS=5
ART_COMPONETS=20
