import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class MyData(Dataset):

    def __init__(self, root_dir, image_dir, label_dir):

        self.root_dir = root_dir
        self.image_dir = image_dir
        self.label_dir = label_dir

        #根据目录生成对应列表
        self.img_path = os.listdir(os.path.join(self.root_dir,self.image_dir))
        self.label_path = os.listdir(os.path.join(self.root_dir,self.label_dir))

    def __getitem__(self, index):

        img_name = self.img_path[index]
        img_item_path = os.path.join(self.root_dir, self.image_dir, img_name)
        img = Image.open(img_item_path)

        label_name = self.label_path[index]
        label_item_path = os.path.join(self.root_dir, self.label_dir, label_name)
        label = label_item_path

        return img, label
    
    def __len__(self):
        return len(self.img_path)

root_dir = "D:\\DeepLearning\\Dataset\\Test_data\\train"
image_dir = "ants_image"
label_dir = "ants_label"

ants_dataset = MyData(root_dir, image_dir, label_dir)

img, label = ants_dataset[0]
img.show()
print(ants_dataset.__len__())