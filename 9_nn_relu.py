import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torch.nn import Conv2d
from torch.utils.tensorboard import SummaryWriter
from torch.nn import MaxPool2d
from torch.nn import ReLU
from torch.nn import Sigmoid

dataset = torchvision.datasets.CIFAR10("./dataset", train=False, \
            transform=torchvision.transforms.ToTensor(),download=True)

dataloader = DataLoader(dataset, batch_size=64)

class NN(nn.Module):
    #__init__() 用于设置网络结构和超参数
    def __init__(self):
        super().__init__()
        #stride 卷积核移动步长
        #padding 是否边缘补零
        self.conv1 = Conv2d(in_channels=3, out_channels=3, \
                    kernel_size=3, stride=1, padding=1)
        
        self.maxpool = MaxPool2d(kernel_size=3, stride=1, ceil_mode=True)
        
        self.relu = ReLU(inplace=False)
        self.sigmod = Sigmoid()
        
    #forward() 定义了从输入到输出的完整计算流程
    #调用一个类的实例时，会自动调用该类的forward() 方法
    def forward(self, x):
        x = self.sigmod(x)
        return x
   
res = NN()
writer = SummaryWriter("logs\\relu")
step = 0
for data in dataloader:
    imgs, traget = data
    output = res(imgs)
    writer.add_images("sigmod", output, step)
    
    if step == 0:
        print(imgs.shape)
        print(output.shape)
    
    step = step + 1
    
#tensorboard --logdir logs\relu