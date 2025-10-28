from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image

writer = SummaryWriter("logs")

#添加图片
img_path = "D:\\DeepLearning\\Dataset\\Test_data\\train\\ants_image\\0013035.jpg"
img_PIL = Image.open(img_path)
img_array = np.array(img_PIL)

print(img_array.shape) 
writer.add_image("test",img_array,1,dataformats='HWC') # C:通道数 H：高度 W：宽度

#画图
for i in range(100):
    writer.add_scalar("y=x", i, 3*i)

writer.close()

#登入网站tensorboard --logdir logs\Conv