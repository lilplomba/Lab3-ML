"""Прогноз временного ряда. Вариант 1."""

from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (
    RandomForestRegressor,
    BaggingRegressor,
    GradientBoostingRegressor,
)
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

torch.set_num_threads(1)
seed = 42
out = Path("results")
out.mkdir(exist_ok=True)
names = list("abcde")
data = pd.read_excel("data.xlsx", header=1, usecols="A:F").astype(float)
assert (
    list(data) == names + ["y"] and np.isfinite(data).all().all() and len(data) == 1000
)
X = data[names].values
y = data.y.values
sx = StandardScaler().fit(X[:799])
sy = StandardScaler().fit(y[1:800, None])
joblib.dump((sx, sy), out / "scalers.joblib")
corr = pd.DataFrame(np.c_[X[:799], y[1:800]], columns=names + ["y+1"]).corr()
j = corr.iloc[:-1, -1].abs().argmax()
scores = []
trials = []
curves = []
predictions = []
steps = []
coefficients = []


def nonlinear(x, b, a, c, d, e, f, g):
    return b + x @ np.array([a, c, d, e, f]) + g * x[:, 4] ** 2


def metrics(a, b):
    return [
        mean_absolute_error(a, b),
        mean_squared_error(a, b),
        np.corrcoef(a.ravel(), b.ravel())[0, 1] if np.std(b) > 1e-12 else np.nan,
    ]


def record(name, p, params, count=0):
    pred = p * scale + shift
    scores.append([name, mode, H, *metrics(Y[test], pred[test]), count, str(params)])
    for h in range(H):
        steps.append([name, mode, H, h + 1, *metrics(Y[test, h], pred[test, h])])
        predictions.append(
            pd.DataFrame(
                dict(
                    model=name,
                    mode=mode,
                    H=H,
                    h=h + 1,
                    t=t,
                    target=t + h + 1,
                    part=part,
                    actual=Y[:, h],
                    forecast=pred[:, h],
                    error=Y[:, h] - pred[:, h],
                )
            )
        )
    print(scores[-1][:6], flush=True)


def classic():
    for label, idx in [("Simple", [j]), ("Linear", list(range(5)))]:
        reg = LinearRegression().fit(x[train][:, idx], z[train])
        coefficients.append(
            [mode, label, str([reg.intercept_.item(), *reg.coef_.ravel().tolist()])]
        )
        record(label, reg.predict(x[:, idx]), [names[k] for k in idx])
    pars, _ = curve_fit(nonlinear, x[train], z[train, 0], p0=np.ones(7))
    coefficients.append([mode, "Curve", str(pars.tolist())])
    record("Curve", nonlinear(x, *pars)[:, None], "linear + e²")
    models = [
        (
            "KNN",
            KNeighborsRegressor,
            dict(n_neighbors=[3, 9, 25], weights=["uniform", "distance"]),
        ),
        (
            "SVR",
            SVR,
            dict(kernel=["linear", "rbf"], C=[1, 10, 100], epsilon=[0.03, 0.15]),
        ),
        (
            "Tree",
            DecisionTreeRegressor,
            dict(max_depth=[3, 6, 12], min_samples_leaf=[2, 10]),
        ),
        (
            "Forest",
            RandomForestRegressor,
            dict(n_estimators=[50, 100], max_depth=[6, None], max_features=[0.6, 1.0]),
        ),
        (
            "Bagging",
            BaggingRegressor,
            dict(n_estimators=[30, 80], max_samples=[0.6, 1.0]),
        ),
        (
            "Boost",
            GradientBoostingRegressor,
            dict(n_estimators=[60, 150], learning_rate=[0.05, 0.15], max_depth=[2, 4]),
        ),
    ]
    for name, cls, grid in models:
        best = np.inf
        for cfg in ParameterGrid(grid):
            if name not in ["KNN", "SVR"]:
                cfg["random_state"] = seed
            model = cls(**cfg).fit(x[train], z[train, 0])
            loss = mean_absolute_error(z[val, 0], model.predict(x[val])) * scale
            trials.append([name, mode, H, str(cfg), loss])
            if loss < best:
                best, chosen = loss, model
        if name in ["Tree", "Forest", "Bagging", "Boost"]:
            joblib.dump(chosen, out / f"{name}_{mode}.joblib")
        record(name, chosen.predict(x)[:, None], chosen.get_params())


class Deep(nn.Module):
    def __init__(self, width, h):
        super().__init__()
        self.skip = nn.Linear(5, h)
        self.body = nn.Sequential(
            nn.Linear(5, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, h),
        )

    def forward(self, u):
        return self.skip(u) + self.body(u)


def networks():
    u = torch.tensor(x, dtype=torch.float32)
    v = torch.tensor(z, dtype=torch.float32)
    for name, choices in [
        ("Single", ["Identity", "LeakyReLU"]),
        ("MLP", [(24,), (32, 16)]),
        ("Deep", [16, 32]),
    ]:
        best = np.inf
        for structure in choices:
            for opt, lr, criterion in [
                ("Adam", 0.015, "MSELoss"),
                ("AdamW", 0.008, "SmoothL1Loss"),
            ]:
                torch.manual_seed(seed)
                if name == "Single":
                    net = nn.Sequential(nn.Linear(5, H), getattr(nn, structure)())
                elif name == "MLP":
                    layers = []
                    size = 5
                    for w in structure:
                        layers.extend([nn.Linear(size, w), nn.ReLU()])
                        size = w
                    net = nn.Sequential(*layers, nn.Linear(size, H))
                else:
                    net = Deep(structure, H)
                optimizer = getattr(torch.optim, opt)(net.parameters(), lr=lr)
                fn = getattr(nn, criterion)()
                history = []
                local = np.inf
                for epoch in range(1, 401):
                    optimizer.zero_grad()
                    fn(net(u[train]), v[train]).backward()
                    optimizer.step()
                    with torch.no_grad():
                        p = net(u)
                        row = [epoch]
                        for s in [train, val]:
                            diff = (p[s] - v[s]) * scale
                            row.extend(
                                [
                                    fn(p[s], v[s]).item(),
                                    diff.abs().mean().item(),
                                    diff.square().mean().item(),
                                ]
                            )
                        history.append(row)
                        if row[5] < local:
                            local = row[5]
                            stop = epoch
                        if local < best:
                            best = local
                            winning = p.numpy().copy()
                            desc = (structure, opt, lr, criterion, epoch)
                            num = sum(q.numel() for q in net.parameters())
                            kept = history
                        if epoch - stop >= 65:
                            break
                trials.append(
                    [name, mode, H, str((structure, opt, lr, criterion, stop)), local]
                )
        curves.extend([[name, mode, H, desc[-1], *r] for r in kept])
        record(name, winning, desc, num)


if __name__ == "__main__":
    for H in [1, 7]:
        t = np.arange(len(y) - H)
        part = np.select(
            [t + H < 800, (t >= 799) & (t + H < 900), t >= 899],
            ["train", "val", "test"],
            "gap",
        )
        t = t[part != "gap"]
        part = part[part != "gap"]
        train, val, test = [part == k for k in ["train", "val", "test"]]
        Y = y[t[:, None] + np.arange(1, H + 1)]
        for mode in ["raw", "std"]:
            x = X[t] if mode == "raw" else sx.transform(X[t])
            scale, shift = (1.0, 0.0) if mode == "raw" else (sy.scale_[0], sy.mean_[0])
            z = (Y - shift) / scale
            if H == 1:
                classic()
            networks()
    cols = "model mode H MAE MSE r parameters settings"
    for title, rows, keys in [
        ("scores", scores, cols),
        ("steps", steps, "model mode H h MAE MSE r"),
        ("search", trials, "model mode H settings val_MAE"),
        ("coefficients", coefficients, "mode model params"),
        (
            "history",
            curves,
            "model mode H best epoch loss_train MAE_train MSE_train loss_val MAE_val MSE_val",
        ),
    ]:
        pd.DataFrame(rows, columns=keys.split()).to_csv(
            out / (title + ".csv"), index=False
        )
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    corr.to_csv(out / "correlation.csv")
    import charts

    charts.build(data)
