import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


dataset_tran = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()  # pyright: ignore[reportUnknownMemberType]
])

#train_set = torchvision.datasets.CIFAR10(root = "./dataset",\
#            train=True, transform=dataset_tran, download=False)

test_data = torchvision.datasets.CIFAR10(root = "./dataset",\
            train=False, transform=dataset_tran, download=False)

#shuffle: whether change sequence in each epoch
#drop_last: whether abandon last pictures which not reach batch_size
test_loader = DataLoader(dataset=test_data, batch_size=64,\
            shuffle=0, drop_last=True)

writer = SummaryWriter("logs")
step = 0

#add epoch loop here
for data in test_loader:
    img, tragets = data
    writer.add_images("test_data", img, step)
    step = step + 1
    
writer.close()