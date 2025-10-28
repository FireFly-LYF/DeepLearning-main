from torch import nn
import torch

class NN(nn.Module):
    
    def __init__(self):
        super().__init__()
        
    def forward(self, input):
        output = input + 1
        return output
    
NN = NN()
x = torch.tensor(1.0)
output = NN(x)
print(output)