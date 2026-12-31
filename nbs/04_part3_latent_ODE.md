---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.5
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Spiral forecasts | RNN and Latent ODE
Five experiments with five conditions each. Run in order. The notebook writes PDF plots to `assets/figures` and RMSE tables to `results`. The reported run uses PyTorch 2.8.0 (CPU) and torchdiffeq 0.2.5.

```python
# %pip install torch torchdiffeq numpy matplotlib pandas
# C01 | Install packages if needed
```

```python
# C02 | Imports and settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchdiffeq import odeint

torch.set_num_threads(1)
seed = 42
iterations = 350
draw_count = 20       # Number of sampled trajectories averaged at test time
names = ["RNN", "Latent ODE"]
from pathlib import Path
figures = Path("assets/figures")
figures.mkdir(parents=True, exist_ok=True)
counts = [10, 30, 50, 70, 100]
checkpoints = [25, 50, 100, 200, 350]

```

## A · Generate spirals
Each spiral turns clockwise or counterclockwise as its radius shrinks. We sample observations from the first 100 positions and use the next 100 clean positions only to evaluate forecasts.

```python
# C03 | Generate and sample spirals
def data(n, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8, 200, dtype=np.float32)
    sign = np.tile([-1, 1], n//2)
    rng.shuffle(sign)
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    radius = rng.uniform(.8, 1.2, (n, 1))*np.exp(-.13*t)
    omega = rng.uniform(1.7, 2.1, (n, 1))
    angle = phase + sign[:, None]*omega*t
    clean = np.stack((radius*np.cos(angle), radius*np.sin(angle)), -1).astype('float32')
    noisy = clean + rng.normal(0, .04, clean.shape).astype('float32')
    return torch.from_numpy(t), torch.from_numpy(clean), torch.from_numpy(noisy), sign


def subset(x, k, seed):
    # Use the same random ordering for all models on each spiral.
    # Keep the first k random indices and sort them by time.
    order = np.random.default_rng(seed).random((len(x), 100)).argsort(1)
    ids = torch.from_numpy(np.sort(order[:, :k], axis=1)).long()
    return x[torch.arange(len(x))[:, None], ids], ids
```

```python
# C04 | Inspect the data
t, _, train, _ = data(800, seed)
_, clean, test, direction = data(200, seed + 1)
future = clean[:, 100:]
x30, ids30 = subset(test[:, :100], 30, seed + 3)

plt.figure(figsize=(5, 4))
plt.plot(*clean[0, :100].T, color="grey", label="True past")
plt.scatter(*x30[0].T, s=18, label="30 observations")
plt.plot(*future[0].T, color="darkorange", label="Future target")
plt.axis("equal")
plt.legend()
plt.show()
```

## B · Define the models
The RNN uses the current position to predict the next observed position. At test time it feeds its predictions back into the network.

```python
# C05 | Recurrent baseline
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(2, 25, batch_first=True)
        self.head = nn.Linear(25, 2)

    def loss(self, x, ids, t):
        h, _ = self.rnn(x[:, :-1])
        return (self.head(h)-x[:, 1:]).square().mean()/(2*.04**2)

    def predict(self, x, ids, t, draws):
        _, h = self.rnn(x[:, :-1])
        last = x[:, -1:]
        future = []
        for target in t[100:]:
            out, h = self.rnn(last, h)
            last = self.head(out)
            future.append(last)
        return torch.cat(future, 1)

```

### Latent ODE
The encoder processes observations backwards to estimate a mean and log variance for the initial latent state. We sample this state and use `odeint` to integrate the velocity predicted by `Dynamics`. The decoder maps four latent coordinates to two observed coordinates.

The loss combines reconstruction error with a KL penalty that encourages the approximate posterior to stay close to a standard normal prior. We draw one sample for training and average multiple decoded trajectories for testing.

```python
# C06 | Latent dynamics and decoder
class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 20), nn.Tanh(), nn.Linear(20, 4))

    def forward(self, t, z):
        return self.net(z)


class LatentODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.RNN(3, 25, batch_first=True)
        self.posterior = nn.Linear(25, 8)
        self.f = Dynamics()
        self.decoder = nn.Sequential(nn.Linear(4, 20), nn.Tanh(), nn.Linear(20, 2))

    def forward(self, x, ids, t, draws=1):
        # Define z0 at the grid origin even when the first point is missing.
        obs = torch.cat([x, t[ids].unsqueeze(-1)/4], -1)
        _, h = self.encoder(obs.flip(1))
        mu, lv = self.posterior(h[0]).chunk(2, -1)
        lv = lv.clamp(-12, 6)
        # Sample z0 using the reparameterization trick.
        eps = torch.randn(draws, *mu.shape)
        z = mu + (.5*lv).exp()*eps
        states = odeint(self.f, z, t, method='dopri5', rtol=1e-5, atol=1e-6)
        # Decode each sample, then average the resulting trajectories.
        y = self.decoder(states).mean(1).transpose(0, 1)
        kl = .5*(mu.square()+lv.exp()-1-lv).sum(-1).mean()
        return y, kl

    def loss(self, x, ids, t):
        y, kl = self(x, ids, t)
        residual = y[torch.arange(len(x))[:, None], ids] - x
        # Negative ELBO per coordinate, omitting the constant term.
        return residual.square().mean()/(2*.04**2) + kl/(2*x.size(1))

    def predict(self, x, ids, t, draws):
        return self(x, ids, t, draws)[0][:, 100:]
```

## C · Measure errors and train
**Root mean squared error (RMSE)** averages squared differences over trajectories, forecast steps and coordinates before taking the square root. Lower is better. All models see the same observations. Evaluation uses a separate random state so that it does not change training.

```python
# C07 | Scoring and prediction
def rmse(prediction, horizon=100):
    error = prediction[:, :horizon] - future[:, :horizon]
    return error.square().mean().sqrt().item()


@torch.no_grad()
def forecast(model, points, indices):
    model.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 5)
        return model.predict(points, indices, t, draw_count)


def make_model(name):
    if name == "Latent ODE":
        return LatentODE()
    return RNN()
```

```python
# C08 | Training loop
def train_model(name, k):
    torch.manual_seed(seed)
    model = make_model(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    x, ids = subset(train[:, :100], k, seed + 2)
    x_test, ids_test = subset(test[:, :100], k, seed + 3)
    generator = torch.Generator().manual_seed(seed + 4)
    history = {}

    for step in range(1, iterations + 1):
        model.train()
        # Use 64 spirals per update and keep future points hidden.
        batch = torch.randint(800, (64,), generator=generator)
        loss = model.loss(x[batch], ids[batch], t[:100])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        # Save intermediate scores for experiment 2.
        if step == iterations or (k == 30 and step in checkpoints):
            prediction = forecast(model, x_test, ids_test)
            history[step] = rmse(prediction)

    return model, prediction, history
```

## 1 · Observation count
Fit both models separately at each count. Score the next 100 positions.

```python
# C09 | Train ten models
models = {}
predictions = {}
curves = {}
scores = {}

for k in counts:
    scores[k] = {}
    for name in names:
        model, prediction, history = train_model(name, k)
        scores[k][name] = rmse(prediction)
        if k == 30:
            models[name] = model
            predictions[name] = prediction
            curves[name] = history
    print(k, "observations — training complete")
```

```python
# C10 | Plot both models and save vector figures
def compare(table, label, filename, categories=False, changes=False):
    table.index.name = label
    print(table.round(6))
    fig, ax = plt.subplots(figsize=(5.5, 3.05))
    colors = ["#25558b", "#b34822"]
    for name, color, marker in zip(names, colors, ["o", "D"]):
        values = table[name]
        if changes:
            values = (values - values.loc[0.04]) * 1000
        if categories:
            ax.scatter(values, table.index, color=color, marker=marker, label=name, s=45)
        else:
            ax.plot(table.index, values, marker=marker, color=color, label=name, lw=2)
    if categories:
        ax.invert_yaxis()
        ax.set_xlabel("Forecast RMSE")
        ax.grid(axis="x", alpha=0.25)
        ax.margins(y=0.13, x=0.1)
    else:
        ax.set_xticks(table.index)
        ax.set_xlabel(label)
        ax.set_ylabel("RMSE change (× 0.001)" if changes else "Forecast RMSE")
        ax.grid(axis="y", alpha=0.25)
        if changes:
            ax.axhline(0, color="#888888", linewidth=0.8, zorder=0)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / filename)
    plt.show()

result1 = pd.DataFrame(scores).T
compare(result1, "Observed points", "latent_count.pdf")

```

**Interpretation.** With all 100 positions, sampling also becomes regular. Both the amount of information and the spacing change.


## 2 · Does training longer improve forecasts?
Track each model after several optimizer updates. Each update uses 64 spirals. The curves show error over 100 future positions. The optimization loss is computed on the observed window.

```python
# C11 | Five training checkpoints
result2 = pd.DataFrame(curves)
compare(result2, "Adam updates", "latent_training.pdf")
```

Higher forecast error can reflect a mismatch between the training task and long-range forecasting. Use a separate validation set to choose a stopping point.


## 3 · How far ahead can we predict?
Keep 30 observations and extend the forecast at a fixed time step. RMSE at horizon 50 covers all of the first 50 future points, including the fiftieth.

```python
# C12 | Score each prefix of the same forecast
result3 = pd.DataFrame(index=counts)
for h in counts:
    for name in names:
        result3.loc[h, name] = rmse(predictions[name], h)
compare(result3, "Forecast horizon (steps)", "latent_horizon.pdf")
```

### Inspect a forecast
Compare the direction, radius and starting position of the orange forecast with the green target. Set `i` to any integer from 0 to 199 to view a different test spiral.

```python
# C13 | Inspect a forecast
i = 0
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
for ax, name in zip(axes, names):
    ax.scatter(*x30[i].T, s=12, color="#395581", label="Observations")
    ax.plot(*future[i].T, color="#00847c", label="True future")
    ax.plot(*predictions[name][i].T, color="#d66b24", label="Forecast")
    ax.set_title(name)
    ax.set_aspect("equal")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

## 4 · Does the sampling pattern matter?
Keep 30 observations including indices 0 and 99. This fixes the delay between the last observation and the first forecast. Only the test pattern changes. The models were trained with random sampling.

Regular sampling is approximate because indices are rounded. Early and late sampling concentrate 24 points at opposite ends of the window. The gap pattern leaves a large central interval unobserved.

```python
# C14 | Sampling patterns
def grid(start, stop, count):
    return np.linspace(start, stop, count).round().astype(int)


regular = grid(0, 99, 30)
clustered = np.concatenate([grid(0, 29, 24), grid(40, 99, 6)])
gap = np.concatenate([grid(0, 24, 15), grid(75, 99, 15)])

rng = np.random.default_rng(seed + 6)
random_times = []
for i in range(len(test)):
    middle = rng.choice(np.arange(1, 99), 28, replace=False)
    random_times.append([0] + sorted(middle.tolist()) + [99])

masks = {
    "Regular": torch.tensor(regular).repeat(len(test), 1),
    "Random": torch.tensor(random_times),
    "Late": torch.tensor(99 - clustered[::-1]).repeat(len(test), 1),
    "Early": torch.tensor(clustered).repeat(len(test), 1),
    "Central gap": torch.tensor(gap).repeat(len(test), 1)
}

plt.figure(figsize=(9, 2.6))
for name, ids in masks.items():
    plt.scatter(ids[0], [name] * 30, marker="|", s=140)
plt.xlabel("Time index in the observation window")
plt.tight_layout()
plt.show()
```

```python
# C15 | Compare patterns
def evaluate(points, ids):
    row = {}
    for name in names:
        prediction = forecast(models[name], points, ids)
        row[name] = rmse(prediction)

    return row


patterns = {}
for scenario, ids in masks.items():
    points = test[torch.arange(len(test))[:, None], ids]
    patterns[scenario] = evaluate(points, ids)

result4 = pd.DataFrame(patterns).T
compare(result4, "Pattern of the 30 observations", "latent_sampling.pdf", categories=True)
```

The random condition differs from experiment 1 because both endpoints are fixed here. Even in the gap condition we score the future beyond the observation window. Interpolation would require scoring the missing points inside the gap.


## 5 · How sensitive are forecasts to noise?
Training used Gaussian noise with standard deviation 0.04. Now keep the same 30 timestamps as in experiment 1 and rescale the same noise realization. Future targets stay clean. The figure subtracts each model’s own RMSE at 0.04 and scales the difference by 1,000. The table reports absolute errors.

```python
# C16 | Noise sensitivity
clean_points = clean[torch.arange(len(test))[:, None], ids30]
original_noise = x30 - clean_points

noise = {}
for sigma in [0.0, 0.02, 0.04, 0.06, 0.08]:
    points = clean_points + (sigma / 0.04) * original_noise
    noise[sigma] = evaluate(points, ids30)

result5 = pd.DataFrame(noise).T
compare(result5, "Test noise standard deviation", "latent_noise.pdf", changes=True)
```

## Check consistency
Experiments 1, 2, 3 and 5 share one configuration. Their scores should agree for each model. We also verify that every sampling pattern in experiment 4 contains exactly 30 distinct timestamps with the intended endpoints.

```python
# C17 | Consistency checks
for name in names:
    reference = result1.loc[30, name]
    assert np.isclose(result2.loc[iterations, name], reference)
    assert np.isclose(result3.loc[100, name], reference)
    assert np.isclose(result5.loc[0.04, name], reference, atol=1e-5)

for ids in masks.values():
    assert ids.shape == (200, 30)
    assert (ids[:, 0] == 0).all() and (ids[:, -1] == 99).all()
    assert (ids.diff(dim=1) > 0).all()

for table in [result1, result2, result3, result4, result5]:
    assert table.shape == (5, 2)
    assert np.isfinite(table.values).all()
print("All checks passed.")
```
