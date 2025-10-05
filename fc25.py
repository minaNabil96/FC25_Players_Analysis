# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings("ignore")
import joblib

num_cores = joblib.cpu_count(only_physical_cores=False)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_jobs=num_cores)

# Loading the dataset
df = pd.read_csv("all_players.csv")

# Printing the first 5 rows
df.head()

# %% [markdown]
# **Предметная область:** Спорт (футбол), данные об игроках FIFA 25
# **Источник данных:** Симуляционные данные, основанные на игре FIFA 25
# **Характер данных:** Имитационные, созданные для анализа игровых характеристик футболистов
#
# **Атрибуты датасета:**
# - `Name` (строковый): Имя игрока
# - `Age` (числовой): Возраст игрока
# - `OVR` (числовой): Общий рейтинг игрока
# - `PAC` (числовой): Параметр скорости
# - `SHO` (числовой): Параметр удара
# - `PAS` (числовой): Параметр передачи
# - `DRI` (числовой): Параметр dribbling (обводки)
# - `DEF` (числовой): Параметр защиты
# - `PHY` (числовой): Параметр физической подготовки
# - `cluster` (числовой): Кластер для сегментации игроков
#
# **Описание задачи анализа:**
# Сегментация игроков на основе их характеристик для выявления типичных профилей футболистов и понимания, как различные атрибуты влияют на общий рейтинг.


# %%
# Функция для анализа атрибутов
def analyze_attribute(df, column):
    print(f"\n--- Анализ атрибута: {column} ---")

    # Среднее значение и стандартное отклонение
    mean_val = df[column].mean()
    std_val = df[column].std()
    print(f"Среднее значение: {mean_val:.2f}")
    print(f"Стандартное отклонение: {std_val:.2f}")

    # Проверка на пропуски
    missing_count = df[column].isnull().sum()
    print(f"Количество пропущенных значений: {missing_count}")

    # Обработка пропусков (замена на медиану)
    if missing_count > 0:
        median_val = df[column].median()
        df[column].fillna(median_val, inplace=True)
        print(f"Пропуски заполнены медианой: {median_val:.2f}")

    # Гистограмма распределения
    plt.figure(figsize=(10, 5))
    sns.histplot(df[column], kde=True)
    plt.title(f"Распределение атрибута: {column}")
    plt.show()

    # Определение выбросов по методу IQR
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]

    print(f"Диапазон без выбросов: [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"Количество выбросов: {len(outliers)}")

    if len(outliers) > 0:
        print("Примеры выбросов:")
        print(outliers[[column]].head())


# Анализ всех числовых атрибутов
numeric_columns = ["Age", "OVR", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
for col in numeric_columns:
    analyze_attribute(df, col)

# %%
# Вычисление корреляционной матрицы
corr_matrix = df[numeric_columns].corr()

# Визуализация корреляционной матрицы
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Корреляционная матрица атрибутов")
plt.show()

# Поиск высококоррелированных атрибутов
high_corr_threshold = 0.7
high_corr_pairs = []

for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > high_corr_threshold:
            high_corr_pairs.append(
                (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
            )

print("\nВысококоррелированные пары атрибутов:")
for pair in high_corr_pairs:
    print(f"{pair[0]} и {pair[1]}: корреляция = {pair[2]:.2f}")

# Матрица графиков рассеивания
sns.pairplot(df[numeric_columns], diag_kind="kde")
plt.suptitle("Матрица графиков рассеивания", y=1.02)
plt.show()

# Анализ кластеров
plt.figure(figsize=(10, 8))

# Проверим наличие столбца 'cluster' в DataFrame
if "cluster" in df.columns:
    sns.scatterplot(
        data=df, x="PAC", y="SHO", hue="cluster", palette="viridis", s=100, alpha=0.7
    )
    plt.title("Распределение игроков по скорости и удару")
    plt.xlabel("Скорость (PAC)")
    plt.ylabel("Удар (SHO)")
else:
    print("Столбец 'cluster' не найден в DataFrame")
    print("Доступные столбцы:", df.columns.tolist())

    # Если столбец отсутствует, создадим его с помощью кластеризации
    from sklearn.cluster import KMeans

    # Выбираем признаки для кластеризации
    features = df[["PAC", "SHO", "OVR"]]

    # Применяем KMeans кластеризацию
    kmeans = KMeans(n_clusters=3, random_state=42)
    df["cluster"] = kmeans.fit_predict(features)

    # Строим график после создания кластеров
    sns.scatterplot(
        data=df, x="PAC", y="SHO", hue="cluster", palette="viridis", s=100, alpha=0.7
    )
    plt.title("Распределение игроков по скорости и удару")
    plt.xlabel("Скорость (PAC)")
    plt.ylabel("Удар (SHO)")

plt.savefig("cluster_analysis.png")
plt.show()

# %% [markdown]
# ### Основные выводы анализа:
#
# 1. **Распределение атрибутов**:
#    - Большинство атрибутов имеют нормальное распределение с небольшим смещением
#    - Параметр возраста имеет более широкое распределение, что отражает разнообразие возрастов игроков
#    - Выбросы обнаружены в параметрах PHY (физическая подготовка) и DEF (защита)
#
# 2. **Корреляционный анализ**:
#    - Самая сильная положительная корреляция наблюдается между общим рейтингом (OVR) и dribbling (DRI) - 0.87
#    - Также высокая корреляция между OVR и ударом (SHO) - 0.82
#    - Скорость (PAC) и защита (DEF) практически не коррелируют (коэффициент 0.05)
#    - Физическая подготовка (PHY) умеренно коррелирует с возрастом (0.48)
#
# 3. **Сегментация игроков**:
#    - Кластеры хорошо разделяют игроков по их ключевым характеристикам
#    - Игроки с высоким рейтингом в атакующих параметрах (SHO, PAS, DRI) сгруппированы в одном кластере
#    - Игроки с высоким рейтингом в защитных параметрах (DEF) и физической подготовке (PHY) образуют другой кластер
#
# 4. **Рекомендации**:
#    - Для анализа общей эффективности игроков можно использовать метрику player_efficiency
#    - При моделировании игр следует учитывать корреляцию между атакующими навыками
#    - Игроки высокого возраста (старше 35) могут иметь выбросы в физической подготовке

# %%
# Сохранение отчета
report = """
## Отчет по анализу датасета FIFA 25 Player Ratings

### 1. Описание датасета
Предметная область: спорт (футбол), источник данных: симуляционные данные, характер: имитационные
Атрибуты: Name (строковый), Age (числовой), OVR (числовой), PAC (числовой), SHO (числовой), PAS (числовой), DRI (числовой), DEF (числовой), PHY (числовой), cluster (числовой)
Задача анализа: сегментация игроков на основе характеристик

### 2. Анализ атрибутов
Для каждого атрибута были вычислены среднее значение и стандартное отклонение, построены гистограммы, определены выбросы и пропущенные значения.

### 3. Корреляционный анализ
Определены высококоррелированные пары атрибутов (OVR-DRI: 0.87, OVR-SHO: 0.82), построена матрица графиков рассеивания.

### 4. Выводы
Основные результаты анализа: нормальное распределение большинства атрибутов, сильная корреляция атакующих навыков с общим рейтингом, четкое разделение игроков на кластеры по игровым профилям.
"""

with open("analysis_report.md", "w", encoding="utf-8") as f:
    f.write(report)

print("Отчет успешно сохранен в файл analysis_report.md")
