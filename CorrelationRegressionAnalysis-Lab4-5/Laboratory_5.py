import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

def analyze_regression_detailed(file_path):
    try:
        df = pd.read_csv(file_path)
        X = df.iloc[:, 0].values 
        Y = df.iloc[:, 1].values
        
        x_label = df.columns[0]
        y_label = df.columns[1]
    except FileNotFoundError:
        print("Файл не знайдено.")
        return
    except Exception as e:
        print(f"Помилка при зчитуванні даних: {e}")
        return

    n = len(df)

    mean_x = np.mean(X)
    mean_y = np.mean(Y)
    std_x = np.std(X, ddof=1)
    std_y = np.std(Y, ddof=1)

    numerator = np.sum((X - mean_x) * (Y - mean_y))
    denom_x = np.sum((X - mean_x)**2)
    denom_y = np.sum((Y - mean_y)**2)
    
    r = numerator / np.sqrt(denom_x * denom_y)

    df_degrees = n - 2
    t_observed = r * np.sqrt(df_degrees) / np.sqrt(1 - r**2)
    t_critical = stats.t.ppf(1 - 0.05/2, df_degrees)
    is_significant_corr = abs(t_observed) > t_critical

    b1 = r * (std_y / std_x)
    b0 = mean_y - b1 * mean_x
    regression_eq = f"Y = {b0:.4f} + {b1:.4f} * X"
    
    Y_pred = b0 + b1 * X
    residuals = Y - Y_pred
    r_squared = r**2
    se = np.sqrt(np.sum(residuals**2) / (n - 2))

    k = 1
    f_observed = (r_squared / k) / ((1 - r_squared) / (n - k - 1))
    f_critical = stats.f.ppf(1 - 0.05, k, n - k - 1)
    is_adequate = f_observed > f_critical

    print("1. СТАТИСТИЧНІ ПОКАЗНИКИ:")
    print(f"Середнє X ({x_label}): {mean_x:.4f}")
    print(f"Середнє Y ({y_label}): {mean_y:.4f}")
    print(f"Std X: {std_x:.4f}, Std Y: {std_y:.4f}")
    print("-" * 60)
    
    print("2. КОРЕЛЯЦІЙНИЙ АНАЛІЗ:")
    print(f"Коефіцієнт кореляції r: {r:.4f}")
    print(f"t-розрахункове: {t_observed:.4f}")
    print(f"t-табличне (alpha=0.05): {t_critical:.4f}")
    print(f"Висновок: Зв'язок {'ЗНАЧУЩИЙ' if is_significant_corr else 'НЕ ЗНАЧУЩИЙ'}")
    print("-" * 60)
    
    print("3. РЕГРЕСІЙНИЙ АНАЛІЗ:")
    print(f"Коефіцієнт b1 (нахил): {b1:.4f}")
    print(f"Коефіцієнт b0 (інтерсепт): {b0:.4f}")
    print(f"РІВНЯННЯ: {regression_eq}")
    print("-" * 60)
    
    print("4. ОЦІНКА ТОЧНОСТІ МОДЕЛІ:")
    print(f"Коефіцієнт детермінації R²: {r_squared:.4f}")
    print(f"Інтерпретація: {r_squared*100:.2f}% варіації Y пояснюється змінною X.")
    print(f"Перевірка зв'язку R² і r: {r:.4f}² = {r**2:.4f} -> {'Співпадає' if abs(r**2 - r_squared) < 1e-9 else 'Не співпадає'}")
    print(f"Стандартна похибка оцінки (Se): {se:.4f}")
    print("-" * 60)
    
    print("5. АНАЛІЗ АДЕКВАТНОСТІ МОДЕЛІ (F-критерій Фішера):")
    print(f"F-розрахункове: {f_observed:.4f}")
    print(f"F-критичне (alpha=0.05, k={k}, df={n-k-1}): {f_critical:.4f}")
    print(f"Висновок: Модель {'АДЕКВАТНА' if is_adequate else 'НЕ АДЕКВАТНА'} експериментальним даним.")
    print("-" * 60)

    print("6. АНАЛІЗ ЗАЛИШКІВ (перші 5 значень):")
    res_df = pd.DataFrame({'X': X[:5], 'Y': Y[:5], 'Y_pred': Y_pred[:5], 'Residual': residuals[:5]})
    print(res_df.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.scatter(X, Y, color='blue', alpha=0.6, label='Фактичні дані')
    ax1.plot(X, Y_pred, color='red', linewidth=2, label='Лінія регресії')
    ax1.set_title(f'Лінійна регресія\n{regression_eq}', fontsize=12)
    ax1.set_xlabel(x_label, fontsize=10)
    ax1.set_ylabel(y_label, fontsize=10)
    
    info_text = f'$R^2 = {r_squared:.4f}$\n$F_{{obs}} = {f_observed:.2f}$'
    ax1.text(0.05, 0.95, info_text, transform=ax1.transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax1.legend()
    ax1.grid(True, linestyle=':', alpha=0.6)

    ax2.scatter(X, residuals, color='purple', alpha=0.6)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1)
    ax2.set_title('Графік залишків', fontsize=12)
    ax2.set_xlabel(x_label, fontsize=10)
    ax2.set_ylabel('Залишки (Residuals)', fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig('regression_result.png')
    plt.show()

if __name__ == "__main__":
    analyze_regression_detailed('Ice Cream Sales - temperatures.csv')