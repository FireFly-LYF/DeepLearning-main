from PIL import Image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

img_path = "D:\\DeepLearning\\Dataset\\Test_data\\train\\ants_image\\0013035.jpg"
img = Image.open(img_path)
#print(img)
trans_totensor = transforms.ToTensor()
tensor_img = trans_totensor(img)

#normalize
#output[channel] = (input[channel] - mean[channel]) / std[channel]
trans_norm = transforms.Normalize([0.5, 0.5, 0.5],[0.5, 0.5, 0.5])
img_norm = trans_norm(tensor_img)

#resize
trans_resize = transforms.Resize((512,512))
img_resize = trans_resize(tensor_img)

#RandomCrop
trans_random = transforms.RandomCrop(512)
#trans_composes = transforms.Compose([trans_resize,trans_random])

writer = SummaryWriter("logs")
writer.add_image("tensor_img", img_norm)
writer.add_image("resize_img", img_resize)