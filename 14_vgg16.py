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

#是否预训练
vgg16_true = torchvision.models.vgg16(progress=True)

dataset_train = torchvision.datasets.CIFAR10("./dataset", train=True, \
            transform=torchvision.transforms.ToTensor(),download=True)

#print(vgg16_true)
vgg16_true.classifier.add_module('add_linear', nn.Linear(1000, 10))
#print(vgg16_true)

#保存/加载模型
#torch.save(vgg16_true, "./vgg16/vgg16_method")
#model1 = torch.load("./vgg16/vgg16_method")