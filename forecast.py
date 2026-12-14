"""Predict the next sample of a noisy wave from the previous 24."""
import torch
from torch import nn


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = nn.LSTM(input_size=1, hidden_size=12, batch_first=True)
        self.output = nn.Linear(12, 1)

    def forward(self, windows):
        # One hidden vector per time step. Use only the last one.
        states, _ = self.memory(windows)
        return self.output(states[:, -1, :])


def windows(series, length=24):
    samples = series.unfold(0, length + 1, 1)
    return samples[:, :-1, None], samples[:, -1:]


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    t = torch.arange(1000)
    wave = torch.sin(t * 0.2) + 0.1 * torch.randn(len(t))
    # Split before creating windows so no samples cross the boundary.
    x, y = windows(wave[:800])
    test_x, test_y = windows(wave[800:])
    model = Forecast()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.MSELoss()
    for _ in range(100):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        baseline = test_x[:, -1, :]
        print(f"Last value MAE: {(baseline - test_y).abs().mean():.4f}")
        print(f"LSTM MAE: {(model(test_x) - test_y).abs().mean():.4f}")
