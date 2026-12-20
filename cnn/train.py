import torch
import torch.nn as nn
from data import get_loaders
from model import SimpleCNN

EPOCHS = 4


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


def main():
    train_loader, test_loader = get_loaders()
    model = SimpleCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item()
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch} | loss {running / len(train_loader):.4f} | test_acc {acc:.4f}")

    torch.save(model.state_dict(), "cnn/cnn.pt")
    print("saved cnn/cnn.pt")


if __name__ == "__main__":
    main()
