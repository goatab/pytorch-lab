"""Can a straight line separate an inner ring from an outer ring?"""
import torch
from torch import nn


def make_rings(count):
    labels = torch.randint(2, (count, 1)).float()
    angles = torch.rand(count, 1) * 2 * torch.pi
    radius = 1 + labels + 0.22 * torch.randn(count, 1)
    points = radius * torch.cat([angles.cos(), angles.sin()], dim=1)
    return points, labels


def accuracy(model, train, test):
    x, y = train
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(200):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    # A logit of zero corresponds to a probability of 0.5.
    with torch.no_grad():
        points, labels = test
        return ((model(points) > 0) == labels).float().mean().item()


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train, test = make_rings(1000), make_rings(400)
    linear = nn.Linear(2, 1)
    network = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    for name, model in [("Linear", linear), ("MLP", network)]:
        print(f"{name} test accuracy: {accuracy(model, train, test):.2%}")
