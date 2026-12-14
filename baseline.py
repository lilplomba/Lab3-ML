"""Инерционный ориентир на тех же тестовых окнах."""
import numpy as np
import pandas as pd

y = pd.read_excel('data.xlsx', header=1, usecols='A:F').y.to_numpy()
rows = []
for horizon in (1, 7):
    t = np.arange(899, len(y) - horizon)
    target = y[t[:, None] + np.arange(1, horizon + 1)]
    prediction = np.broadcast_to(y[t, None], target.shape)
    error = target - prediction
    rows.append([horizon, abs(error).mean(), (error**2).mean(),
                 np.corrcoef(target.ravel(), prediction.ravel())[0, 1]])
frame = pd.DataFrame(rows, columns=['H', 'MAE', 'MSE', 'r'])
frame.to_csv('results/baseline.csv', index=False)
print(frame)
