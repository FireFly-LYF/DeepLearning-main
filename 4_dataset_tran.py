import torchvision
from torch.utils.tensorboard import SummaryWriter


dataset_tran = torchvision.transforms.Compose([  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
    torchvision.transforms.ToTensor()  # pyright: ignore[reportUnknownMemberType]
])

train_set = torchvision.datasets.CIFAR10(root = "./dataset",\
            train=True, transform=dataset_tran, download=False)

test_set = torchvision.datasets.CIFAR10(root = "./dataset",\
            train=False, transform=dataset_tran, download=False)

# print(test_set.classes)
# img, traget = test_set[0]
print(test_set[0])

writer = SummaryWriter("logs")
for i in range(10):
    img, traget = test_set[i]
    writer.add_image("test_set", img, i)
    
writer.close()