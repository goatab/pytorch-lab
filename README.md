# PyTorch lab

Two small experiments with synthetic data. Each script trains on CPU and compares a neural network with a simpler baseline. No dataset downloads or GPU needed.

```bash
python -m pip install -r requirements.txt
python rings.py
python forecast.py
```

## 1. Can a straight line separate two rings?

[The classifier](rings.py) sees only the x and y coordinates of each point. The label depends on distance from the center. A linear classifier can draw one straight boundary. A network with 16 ReLU units can combine several straight edges to approximate a circle.

On 400 held-out points after training on 1,000, the linear model scored **50.25%** accuracy and the network scored **99.25%**.

Try adding distance from the center as a feature. Can the linear model catch up?

## 2. Can an LSTM beat repeating the last value?

[The forecaster](forecast.py) takes 24 consecutive observations of a noisy sine wave and predicts one step ahead. The first 800 points are for training. The final 200 form 176 overlapping test windows. Each prediction gets the actual preceding observations.

| Model | Mean absolute error ↓ |
| --- | ---: |
| Repeat the last observation | 0.1638 |
| Single-layer LSTM, 12 hidden units | 0.0920 |

The wave keeps the same frequency throughout. This tests whether the model learns a regular pattern. It says little about performance on real financial data. Try changing the frequency in the test period and comparing the errors again.

Results from one CPU run with PyTorch 2.8.0 and seed 42. Values may vary across platforms. These learning examples were created with AI assistance.
