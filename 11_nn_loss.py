import torch
from torch import nn


class NN(nn.Module):
    #__init__() 用于设置网络结构和超参数
    def __init__(self):
        super().__init__()
        
        #(a-a' + b-b')/2
        self.loss = nn.L1Loss(reduction='sum')
        
        #(a-a' + b-b')^2/2  用于回归
        self.mseloss = nn.MSELoss()
        
        #交叉熵 用于分类
        self.crossloss = nn.CrossEntropyLoss()
        
        #result = loss(input, target)