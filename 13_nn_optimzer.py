import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torch.nn import Conv2d
from torch.utils.tensorboard import SummaryWriter
from torch.nn import MaxPool2d
from torch.nn import ReLU
from torch.nn import Sigmoid
from torch.nn import Linear
from torch.nn import Flatten


dataset = torchvision.datasets.CIFAR10("./dataset", train=False, \
            transform=torchvision.transforms.ToTensor(),download=True)


dataloader = DataLoader(dataset, batch_size=1, drop_last=True)

class NN(nn.Module):
    #__init__() 用于设置网络结构和超参数
    def __init__(self):
        super().__init__()
        
        #batch_size channles size(n*n)
        #input 1 3 32 32
        
        #conv1 1 32 32 32
        #前后尺寸不变，padding = (kernel-1)/2
        self.conv1 = Conv2d(in_channels=3, out_channels=32, \
                    kernel_size=5, stride=1, padding=2)
        
        #pool1 1 32 16 16
        self.maxpool1 = MaxPool2d(kernel_size=2)
        
        #conv2 1 32 16 16
        self.conv2 = Conv2d(in_channels=32, out_channels=32, \
                    kernel_size=5, stride=1, padding=2)
        
        #pool2 1 32 8 8
        self.maxpool2 = MaxPool2d(kernel_size=2)
        
        #conv2 1 64 8 8
        self.conv3 = Conv2d(in_channels=32, out_channels=64, \
                    kernel_size=5, stride=1, padding=2)
        
        #pool3 1 64 4 4
        self.maxpool3 = MaxPool2d(kernel_size=2)
        
        #flatten 1 1 1 1024
        self.flatten = Flatten()
        
        #linear1 1 1 1 64
        self.linear1 = Linear(in_features=1024, out_features=64)
        
        #linear2 1 1 1 10
        self.linear2 = Linear(in_features=64, out_features=10)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.conv3(x)
        x = self.maxpool3(x)
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.linear2(x)
        return x
    
    
A = NN()
print(A)

#1.模型参数  2.学习速率
optimzer = torch.optim.SGD(A.parameters(), lr=0.01)


loss = nn.CrossEntropyLoss()
for data in dataloader:
    imgs, target = data
    outputs = A(imgs)
    Loss = loss(outputs, target)
    
    #先将梯度置零
    optimzer.zero_grad()
    
    #得到每一个参数的梯度
    Loss.backward()
    
    #梯度调优
    optimzer.step()
    
    print(loss)

# writer = SummaryWriter("logs/module")
# writer.add_graph(A, input)
# writer.close()

#tensorboard --logdir logs\module