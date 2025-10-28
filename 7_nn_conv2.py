import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torch.nn import Conv2d
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10("./dataset", train=False, \
            transform=torchvision.transforms.ToTensor(),download=True)

dataloader = DataLoader(dataset, batch_size=64)

class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        #stride 卷积核移动步长
        #padding 是否边缘补零
        self.conv1 = Conv2d(in_channels=3, out_channels=3, \
                    kernel_size=3, stride=1, padding=1)
        
    def forward(self, x):
        x = self.conv1(x)
        return x
    
ans = Conv()
writer = SummaryWriter("logs\\Conv")

step = 0
for data in dataloader:
    imgs, targets = data
    output = ans(imgs)
    print(output.shape)
    writer.add_images("input", imgs, step)
    
    output = torch.reshape(output, (-1, 3, 32, 32))
    writer.add_images("output", output, step)
    
    step = step + 1
    
    #tensorboard --logdir logs\Conv