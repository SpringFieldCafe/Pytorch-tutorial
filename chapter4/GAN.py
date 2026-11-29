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
PAINT_POINTS=np.vstack([np.linspace(-1,1,ART_COMPONETS) for _ in range(BATCH_SIZE)])

plt.plot(PAINT_POINTS[0],2*np.power(PAINT_POINTS[0],2)+1,c='#3BBBF4',lw=3,label="upper bounder")
plt.plot(PAINT_POINTS[0],1*np.power(PAINT_POINTS[0],2)+0,c='#FFF123',lw=3,label='lower bounder')
plt.legend(loc='upper right')
plt.show()
