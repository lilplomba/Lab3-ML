"""Графики и сводная книга по результатам эксперимента."""

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.tree import plot_tree
from openpyxl.styles import PatternFill, Font
from pathlib import Path

out = Path("results")


def read(name):
    return pd.read_csv(out / (name + ".csv"))


def save(name):
    plt.tight_layout()
    plt.savefig(out / (name + ".png"), dpi=135)
    plt.close()


def build(data):
    plt.rcParams.update(
        {
            "figure.figsize": (10, 4),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.45,
        }
    )
    scores = read("scores")
    pred = read("predictions")
    history = read("history")
    data.plot(ax=plt.gca())
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение")
    plt.legend(ncol=6)
    save("series")
    for (model, mode, H), g in pred.groupby(["model", "mode", "H"]):
        tag = f"{model}_{mode}_{H}"
        for h, a in g.groupby("h"):
            _, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
            axes[0].plot(a.target, a.actual, color="#153453", label="Факт")
            for (part, b), color in zip(
                a.groupby("part", sort=False), ["#df702b", "#078f81", "#ac4086"]
            ):
                axes[0].plot(b.target, b.forecast, color=color, label=part)
                axes[1].plot(b.target, b.error, color=color)
            for ax in axes:
                for cut in [800, 900]:
                    ax.axvline(cut, ls=":", color="grey")
            axes[0].legend(ncol=4)
            axes[0].set_title(f"{model} • {mode} • шаг {h} из {H}")
            axes[1].axhline(0, color="black", lw=0.6)
            axes[1].set(xlabel="Целевой индекс", ylabel="Факт − прогноз")
            save(f"forecast_{tag}_{h}")
        if model in ["Simple", "Linear", "Curve"]:
            u = data.d.values[:-1] if model == "Simple" else np.arange(len(g))
            order = np.argsort(u)
            plt.scatter(u, g.actual, s=4, label="Данные")
            plt.plot(
                u[order],
                g.forecast.values[order],
                color="orange",
                label="Функция",
                lw=1,
            )
            plt.scatter(
                u[g.part == "test"],
                g.forecast[g.part == "test"],
                color="crimson",
                s=6,
                label="Прогноз",
            )
            plt.legend()
            plt.xlabel("d" if model == "Simple" else "Индекс входного вектора")
            plt.ylabel("y(t+1)")
            save("fit_" + tag)
        if model in ["Tree", "Forest", "Bagging", "Boost"]:
            reg = joblib.load(out / f"{model}_{mode}.joblib")
            tree = reg if model == "Tree" else np.ravel(reg.estimators_)[0]
            plt.figure(figsize=(13, 5))
            plot_tree(
                tree,
                max_depth=2,
                feature_names=list("abcde"),
                filled=True,
                rounded=True,
                fontsize=8,
            )
            plt.title(f"{model} • {mode} • верхние уровни")
            save("tree_" + tag)
    for (model, mode, H), g in history.groupby(["model", "mode", "H"]):
        _, axes = plt.subplots(1, 3, figsize=(11, 3.3))
        for ax, k in zip(axes, ["loss", "MAE", "MSE"]):
            for part in ["train", "val"]:
                ax.semilogy(g.epoch, g[k + "_" + part], label=part)
            ax.axvline(g.best.iloc[0], color="grey", ls=":")
            ax.set(title=k, xlabel="Эпоха")
        axes[0].legend()
        save(f"learn_{model}_{mode}_{H}")
    _, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    scores.query("H==1").pivot(index="model", columns="mode", values="MAE").plot.barh(
        ax=axes[0], color=["#1b7781", "#df702b"]
    )
    axes[0].set(xlabel="MAE за один шаг", ylabel="")
    steps = read("steps")
    for (name, mode), g in steps.query("H==7").groupby(["model", "mode"]):
        axes[1].plot(g.h, g.MAE, label=name + " " + mode, marker=".")
    axes[1].set(xlabel="Шаг прогноза", ylabel="MAE")
    axes[1].legend(fontsize=8, ncol=2)
    save("comparison")
    with pd.ExcelWriter("results_Comparison.xlsx", engine="openpyxl") as writer:
        for key in [
            "scores",
            "steps",
            "search",
            "coefficients",
            "correlation",
            "history",
            "predictions",
        ]:
            frame = read(key)
            frame.to_excel(writer, sheet_name=key, index=False, na_rep="н/д")
            ws = writer.sheets[key]
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(color="FFFFFF", bold=True)
                cell.fill = PatternFill("solid", fgColor="17576B")
                ws.column_dimensions[cell.column_letter].width = (
                    65 if cell.value in ("settings", "params") else 17
                )
