from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_loaders(batch_size=64, root="data"):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train = datasets.FashionMNIST(root, train=True, download=True, transform=tfm)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tfm)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(test, batch_size=batch_size),
    )
