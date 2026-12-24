"""Лабораторная № 8, вариант 1. Проверочный расчёт без MATLAB.
Установка: py -3.14 -m pip install numpy scipy matplotlib
Запуск: py -3.14 lab8_var1.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, f

a = np.array([2, -3, 17, 300, 250, -1100])
sizes = [50, 100, 1000]
sigma2 = 1
alpha = 0.01
# Как и в MATLAB, используем MT19937 и обратную функцию распределения.
rng = np.random.RandomState(42)
out = Path(__file__).resolve().parent


def design(x):
    return np.column_stack([np.ones_like(x), x, x**2, x**3, x**4, x**5])


t = np.linspace(-1, 1, 1001)
T = design(t)
r2_values, deviations, rmse = [], [], []

for n in sizes:
    x = np.linspace(-1, 1, n)
    X = design(x)
    noise = norm.ppf(rng.rand(n), scale=np.sqrt(sigma2))
    y = X @ a + noise
    b = np.linalg.lstsq(X, y, rcond=None)[0]

    residuals = y - X @ b
    sse = np.sum(residuals**2)
    sst = np.sum((y - y.mean())**2)
    r2 = 1 - sse / sst
    variance = sse / (n - 6)
    F = ((sst - sse) / 5) / variance
    Fcrit = f.ppf(1 - alpha, 5, n - 6)
    p = f.sf(F, 5, n - 6)

    # Сравниваем прогноз с точным полиномом на общей сетке без шума.
    delta = T @ b - T @ a
    r2_values.append(r2)
    deviations.append(delta)
    rmse.append(np.sqrt(np.mean(delta**2)))
    if n == 50:
        x50, y50, fit50 = x, y, T @ b

    print(f'\nN = {n}, коэффициенты от 1 до x^5:')
    print(' '.join(f'{v:12.6f}' for v in b))
    print(f'R² = {r2:.9f}, F = {F:.3f}, Fкр = {Fcrit:.6f}')
    print(f'Оценка дисперсии = {variance:.6f}, RMSE = {rmse[-1]:.6f}')
    print('p < 1e-12' if p < 1e-12 else f'p = {p:.6g}')
    print('H0 отвергается, регрессия значима.' if F > Fcrit
          else 'Нет оснований отвергнуть H0.')


# График 1. Из-за масштаба полинома разность кривых показана отдельно.
blue, orange, teal = '#215d89', '#bc5118', '#007661'
plt.rcParams.update({'font.family': ['Times New Roman', 'DejaVu Serif'],
                     'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#82919e', 'axes.axisbelow': True})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5, 3.65), layout='constrained')
ax.plot(t, T @ a, color='#202c37', lw=2.3, label='Исходная функция')
ax.plot(t, fit50, '--', color=orange, lw=1.6, label='Регрессия')
ax.scatter(x50, y50, facecolors='none', edgecolors=blue, s=17, label='Измерения')
ax.set(title='Полином и модель при N = 50', xlabel='x', ylabel='y')
ax.legend(frameon=False, fontsize=9.6, loc='upper right')
bx.axhline(0, color='#81909b', lw=0.8)
for n, delta, color, ls in zip(sizes, deviations, [blue, orange, teal], ['--', '-', '-.']):
    bx.plot(t, delta, color=color, ls=ls, lw=1.65, label=f'N = {n}')
bx.set(title='Отклонение модели от функции', xlabel='x', ylabel='Прогноз минус f(x)')
bx.legend(frameon=False, fontsize=9.6, loc='upper right')
for axis in (ax, bx):
    axis.grid(alpha=0.24)
    axis.set_xticks([-1, -0.5, 0, 0.5, 1])
    axis.xaxis.set_major_formatter(lambda v, _: f'{v:g}'.replace('.', ','))
    axis.yaxis.set_major_formatter(lambda v, _: f'{v:g}'.replace('.', ','))
fig.savefig(out / 'lab8_fit.png', dpi=220)

# График 2. Показываем 1 - R² в миллионных долях, чтобы различия были видны.
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.22), layout='constrained')
for ax, values, title, label, digits in [
        (axes[0], (1 - np.array(r2_values))*1e6, 'Необъяснённая доля вариации',
         '(1 − R²) × 10⁶', 3),
        (axes[1], rmse, 'Ошибка восстановления функции', 'RMSE', 4)]:
    bars = ax.bar([str(n) for n in sizes], values, color=[blue, orange, teal], width=0.58)
    ax.set(title=title, ylabel=label, xlabel='Объём выборки N', ylim=(0, max(values)*1.22))
    ax.grid(axis='y', alpha=0.22)
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}'.replace('.', ','))
    ax.bar_label(bars, labels=[f'{v:.{digits}f}'.replace('.', ',') for v in values], padding=3)
fig.savefig(out / 'lab8_quality.png', dpi=220)
plt.show()
