import torch
import torchvision
import torchvision.datasets as dsets
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import matplotlib.figure
import mpl_toolkits.axes_grid1
import mpl_toolkits.axisartist

LR=0.005
BATCH_SIZE=64
EPOCH=10
DOWNLOAD_MNIST=False
N_TEST_IMG=5

save_dir=Path(__file__).resolve().parent/'MNIST'

class AutoEncoder(nn.Module):
        def __init__(self):
            super(AutoEncoder,self).__init__()
            self.encoder=nn.Sequential(
                nn.Linear(28*28,128),
                nn.Tanh(),
                nn.Linear(128,64),
                nn.Tanh(),
                nn.Linear(64,32),
                nn.Tanh(),
                nn.Linear(32,12),
                nn.Tanh(),
                nn.Linear(12,3),
                nn.Tanh()
            )
            self.decoder=nn.Sequential(
                nn.Linear(3,12),
                nn.Tanh(),
                nn.Linear(12,32),
                nn.Tanh(),
                nn.Linear(32,64),
                nn.Tanh(),
                nn.Linear(64,128),
                nn.Tanh(),
                nn.Linear(128,28*28),
                nn.Sigmoid(),
            )

        def forward(self,x):
            encoded=self.encoder(x)
            decoded=self.decoder(encoded)
            return encoded,decoded

if __name__=='__main__':
    train_data=dsets.MNIST(train=True,root=save_dir,transform=torchvision.transforms.ToTensor(),download=DOWNLOAD_MNIST,)
    train_loader=torch.utils.data.DataLoader(shuffle=True,num_workers=2,dataset=train_data,batch_size=BATCH_SIZE,)

    #无监督 unsuperior
    # test_data=dsets.MNIST(root=save_dir,train=False,transform=torchvision.transforms.ToTensor(),download=DOWNLOAD_MNIST,)
    # test_loader=torch.utils.data.DataLoader(test_data=test_data,shuffle=False,num_workers=2,)

    autoencoder=AutoEncoder()
    print(autoencoder)

    optimizer=torch.optim.Adam(autoencoder.parameters(),lr=LR)
    loss_func=nn.MSELoss()

    f,a=plt.subplots(2,N_TEST_IMG,figsize=(5,2))
    plt.ion()


    view_data=train_data.data[:N_TEST_IMG].view(-1,28*28).type(torch.FloatTensor)/255.
    for i in range(N_TEST_IMG):
        a[0][i].imshow(np.reshape(view_data.data.numpy()[i],(28,28)),cmap='gray');a[0][i].set_yticks(())

    for epoch in range(EPOCH):
        for step,(x,_) in enumerate(train_loader):
            x=x.view(-1,28*28)
            y=x.view(-1,28*28)

            label=y

            encoded,decoded=autoencoder(x)
            loss=loss_func(decoded,label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()



            if step % 100==0:
                print("Epoch",epoch,"  |  train loss: %.4f",loss.item())

                _,decoded_data=autoencoder(view_data)
                for i in range(N_TEST_IMG):
                    a[1][i].clear()
                    a[1][i].imshow(np.reshape(decoded_data.data.numpy()[i],(28,28)),cmap='gray')
                    a[1][i].set_xticks(());a[1][i].set_yticks(())
                plt.draw();plt.pause(0.05)

    plt.ioff()
    plt.show()

    view_data=train_data.data[:200].view(-1,28*28).type(torch.FloatTensor)/255.
    encoded_data,_=autoencoder(view_data)

    
    fig=plt.figure(2);ax=Axes3D(fig);ax=fig.add_axes(ax)
    X,Y,Z=encoded_data[:,0].detach().numpy(),encoded_data[:,1].detach().numpy(),encoded_data.data[:,2].detach().numpy()
    values=train_data.targets[:200].numpy()
    for x,y,z,s in zip(X,Y,Z,values):
        c=cm.rainbow(int(255*s/9));ax.text(x,y,z,s,backgroundcolor=c)
    ax.set_xlim(X.min(),X.max());ax.set_ylim(Y.min(),Y.max());ax.set_zlim(Z.min(),Z.max())
    plt.show()