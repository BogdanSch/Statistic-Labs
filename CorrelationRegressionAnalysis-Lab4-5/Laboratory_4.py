import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms


def draw_confidence_ellipse(ax, x, y, n_std=2.0, facecolor='none', **kwargs):
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)

    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, **kwargs)
    
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)

def analyze_correlation_detailed(file_path):

    try:
        df = pd.read_csv(file_path)
        X = df.iloc[:, 0].values
        Y = df.iloc[:, 1].values
    except FileNotFoundError:
        print("Файл не знайдено.")
        return



    n = len(df)
    std_x = np.std(X, ddof=1)
    std_y = np.std(Y, ddof=1)
    sum_x = np.sum(X)
    sum_y = np.sum(Y)
    sum_xy = np.sum(X * Y)
    sum_x2 = np.sum(X**2)
    sum_y2 = np.sum(Y**2)
    mean_x = np.mean(X)
    mean_y = np.mean(Y)
    numerator = n * sum_xy - (sum_x * sum_y)
    denom_x = n * sum_x2 - sum_x**2
    denom_y = n * sum_y2 - sum_y**2
    denominator = np.sqrt(denom_x * denom_y)
    r = numerator / denominator
    df_degrees = n - 2
    t_observed = r * np.sqrt(df_degrees) / np.sqrt(1 - r**2)
    t_critical = stats.t.ppf(1 - 0.05/2, df_degrees)

    print(f"Кількість спостережень (n): {n}")
    print("-" * 40)
    print("ОСНОВНІ СТАТИСТИЧНІ ПОКАЗНИКИ:")
    print(f"Середнє значення X (Температура): {mean_x:.2f}")
    print(f"Середнє значення Y (Прибуток):    {mean_y:.2f}")
    print(f"Стандартне відхилення Sx:         {std_x:.4f}")
    print(f"Стандартне відхилення Sy:         {std_y:.4f}")
    print("-" * 40)
    print("ПРОМІЖНІ СУМИ (для формули розрахунку):")
    print(f"Сума X   = {sum_x:.2f}")
    print(f"Сума Y   = {sum_y:.2f}")
    print(f"Сума XY  = {sum_xy:.2f}")
    print(f"Сума X²  = {sum_x2:.2f}")
    print(f"Сума Y²  = {sum_y2:.2f}")
    print("-" * 40)
    print("РОЗРАХУНОК КОЕФІЦІЄНТА:")
    print(f"Чисельник   = {numerator:.2f}")
    print(f"Знаменник   = {denominator:.2f}")
    print(f"Коефіцієнт кореляції r = {r:.4f}")
    print("-" * 40)
    print("ПЕРЕВІРКА ГІПОТЕЗИ (t-критерій):")
    print(f"t-розрахункове = {t_observed:.4f}")
    print(f"t-табличне     = {t_critical:.4f}")
    result = "ЗНАЧУЩИЙ (Зв'язок не випадковий)" if abs(t_observed) > t_critical else "НЕ ЗНАЧУЩИЙ (Зв'язок випадковий)"
    print(f"Висновок: {result}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X, Y, color='blue', alpha=0.5, s=20, label='Дані спостережень')
    draw_confidence_ellipse(ax, X, Y, n_std=2.0, edgecolor='green', linestyle='--', linewidth=2, label='Еліпс розсіювання (95%)')
    ax.set_title(f'Кореляційне поле з еліпсом розсіювання\nr = {r:.4f}', fontsize=14)
    ax.set_xlabel('Температура (°F) (X)', fontsize=12)
    ax.set_ylabel('Продажі морозива (прибуток) (Y)', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.show()



if __name__ == "__main__":

    analyze_correlation_detailed('Ice Cream Sales - temperatures.csv')