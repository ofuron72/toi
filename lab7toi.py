"""Лабораторная № 7, вариант 3. Линейный SVM для четырёх классов."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC

# Первые два средних и ковариация исходных распределений взяты из ЛР № 2.
means = np.array([[2, -1], [-1, 1], [2, 1], [-1, -1]])
cov = np.array([[3, -1], [-1, 3]])
center = np.array([0.5, 0.0])  # пересечение прямых x₁ = 0,5 и x₂ = 0
classes = np.arange(1, 5)
rng = np.random.default_rng(42)
out = Path(__file__).resolve().parent


def sample(n):
    """По n объектов каждого класса. У каждого класса своя четверть плоскости."""
    groups = []
    for m in means:
        x = rng.multivariate_normal(m, cov, n)
        while True:
            # Перегенерируем точки, оказавшиеся за границей своего класса.
            wrong = np.any((x - center) * (m - center) <= 0, axis=1)
            if not wrong.any():
                break
            x[wrong] = rng.multivariate_normal(m, cov, wrong.sum())
        groups.append(x)
    return np.vstack(groups), np.repeat(classes, n)


# Обучение и проверка на разных выборках.
X_train, y_train = sample(250)
X_test, y_test = sample(10000)
svm = SVC(kernel='linear', C=1000)
svm.fit(X_train, y_train)
pred = svm.predict(X_test)

# Строка — истинный класс, столбец — решение SVM.
counts = confusion_matrix(y_test, pred, labels=classes)
P = counts / counts.sum(axis=1, keepdims=True)
errors = 1 - np.diag(P)
total_error = np.mean(pred != y_test)

print('Опорных векторов по классам:', svm.n_support_)
print(f'Ошибка на обучении: {np.mean(svm.predict(X_train) != y_train):.3%}')
print('Матрица количества решений:\n', counts)
np.set_printoptions(precision=4, suppress=True)
print('Матрица условных вероятностей:\n', P)
for k, error in zip(classes, errors):
    print(f'Класс {k}: вероятность ошибки {error:.2%}')
print(f'Общая ошибка: {np.sum(pred != y_test)} из {len(y_test)} ({total_error:.4%})')

# График 1. Цвет фона показывает решение классификатора на сетке.
colors = ['#2465ae', '#dc650e', '#068473', '#8352ae']
grid = np.linspace(-7, 7, 701)
xx, yy = np.meshgrid(grid, grid)
points = np.column_stack((xx.ravel(), yy.ravel()))
region = svm.predict(points).reshape(xx.shape)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
for ax in (ax1, ax2):
    ax.contourf(xx, yy, region, levels=np.arange(0.5, 5), colors=colors, alpha=0.12)
    for k in classes:
        ax.contour(xx, yy, region == k, levels=[0.5], colors='#263645', linewidths=1.2)
    ax.set(xlabel='x₁', aspect='equal')

for k, color in zip(classes, colors):
    train = X_train[y_train == k]
    missed = X_test[(y_test == k) & (pred != k)]
    ax1.scatter(*train.T, s=12, color=color, alpha=0.75, label=f'Класс {k}')
    ax2.scatter(*missed.T, s=27, color=color, marker='x', linewidths=1.3)

ax1.scatter(*svm.support_vectors_.T, s=85, facecolors='none', edgecolors='black',
            label='Опорные векторы')
ax1.set(title='Обучающая выборка и опорные векторы', ylabel='x₂')
ax2.set_title(f'Крестиками отмечены ошибки на тесте ({np.sum(pred != y_test)})')
fig.legend(*ax1.get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False)
fig.suptitle('Линейный SVM для четырёх классов', fontsize=16)
fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.875, wspace=0.11)
fig.savefig(out / 'lab7_classes.png', dpi=160)

# График 2. В каждой строке матрицы сумма вероятностей равна 100 %.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
ax1.imshow(P, cmap='Blues', vmin=0, vmax=1)
ax1.set(xticks=range(4), xticklabels=classes, yticks=range(4), yticklabels=classes,
        xlabel='Решение SVM', ylabel='Истинный класс', title='Матрица условных вероятностей')
for i in range(4):
    for j in range(4):
        ax1.text(j, i, f'{P[i, j]:.2%}', ha='center', va='center',
                 color='white' if P[i, j] > 0.5 else '#152c42', fontsize=12)

bars = ax2.bar(classes, 100 * errors, color=colors, width=0.62)
ax2.bar_label(bars, labels=[f'{p:.2%}' for p in errors], padding=4)
ax2.axhline(100 * total_error, ls='--', color='#263645', label=f'Общая ошибка {total_error:.4%}')
ax2.set(xticks=classes, xlabel='Истинный класс', ylabel='Вероятность ошибки, %',
        title='Ошибки на тестовой выборке', ylim=(0, max(1, 1.15 * max(100 * errors))))
ax2.legend(loc='upper left', frameon=False)
fig.savefig(out / 'lab7_errors.png', dpi=160)
plt.show()
