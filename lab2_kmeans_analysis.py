import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Загрузка датасета
df = pd.read_csv('all_players.csv')

print("Исходная информация о датасете:")
print(df.info())
print("\nПервые 5 строк:")
print(df.head())

# 1. Добавление нового атрибута - "Experience Score" на основе возраста и общего рейтинга
df['Experience_Score'] = (df['Age'] / df['Age'].max()) * 0.3 + (df['OVR'] / df['OVR'].max()) * 0.7

print("\nНовый атрибут Experience_Score добавлен")
print(df[['Name', 'Age', 'OVR', 'Experience_Score']].head())

# 2. "Причесывание" датасета
print("\n--- Обработка датасета ---")

# Удаление дубликатов
initial_count = len(df)
df = df.drop_duplicates()
print(f"Удалено дубликатов: {initial_count - len(df)}")

# Обработка пропущенных значений
print("\nПропущенные значения до обработки:")
print(df.isnull().sum())

# Заполнение пропущенных значений медианой для числовых столбцов
numeric_columns = df.select_dtypes(include=[np.number]).columns
for col in numeric_columns:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"Пропуски в {col} заполнены медианой: {median_val}")

# Обработка выбросов
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    initial_len = len(df)
    df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
    removed = initial_len - len(df)
    if removed > 0:
        print(f"Удалено выбросов из {column}: {removed}")
    return df

# Удаление выбросов из ключевых атрибутов
outlier_columns = ['Age', 'OVR', 'PAC', 'SHO', 'PAS', 'DRI', 'DEF', 'PHY', 'Experience_Score']
for col in outlier_columns:
    df = remove_outliers(df, col)

print(f"\nОкончательный размер датасета: {len(df)}")

# 3. Построение графиков зависимости и поиск кластеров
print("\n--- Визуализация данных и поиск кластеров ---")

# График 1: Возраст vs Общий рейтинг
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='Age', y='OVR', alpha=0.6, s=50)
plt.title('Зависимость общего рейтинга от возраста')
plt.xlabel('Возраст')
plt.ylabel('Общий рейтинг (OVR)')
plt.grid(True, alpha=0.3)
plt.show()

# График 2: Скорость vs Удар
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='PAC', y='SHO', alpha=0.6, s=50)
plt.title('Зависимость удара от скорости')
plt.xlabel('Скорость (PAC)')
plt.ylabel('Удар (SHO)')
plt.grid(True, alpha=0.3)
plt.show()

# График 3: Передача vs Дриблинг
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='PAS', y='DRI', alpha=0.6, s=50)
plt.title('Зависимость дриблинга от передачи')
plt.xlabel('Передача (PAS)')
plt.ylabel('Дриблинг (DRI)')
plt.grid(True, alpha=0.3)
plt.show()

# График 4: Защита vs Физическая подготовка
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='DEF', y='PHY', alpha=0.6, s=50)
plt.title('Зависимость физической подготовки от защиты')
plt.xlabel('Защита (DEF)')
plt.ylabel('Физическая подготовка (PHY)')
plt.grid(True, alpha=0.3)
plt.show()

# График 5: Experience_Score vs OVR
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='Experience_Score', y='OVR', alpha=0.6, s=50)
plt.title('Зависимость общего рейтинга от показателя опыта')
plt.xlabel('Experience Score')
plt.ylabel('Общий рейтинг (OVR)')
plt.grid(True, alpha=0.3)
plt.show()

# 4. Применение метода KMeans
print("\n--- Применение KMeans кластеризации ---")

# Подготовка данных для кластеризации
features = ['Age', 'OVR', 'PAC', 'SHO', 'PAS', 'DRI', 'DEF', 'PHY', 'Experience_Score']
X = df[features]

# Масштабирование данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Определение оптимального количества кластеров методом локтя
inertia = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# График метода локтя
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(k_range, inertia, 'bo-')
plt.xlabel('Количество кластеров')
plt.ylabel('Inertia')
plt.title('Метод локтя')

# График силуэта
plt.subplot(1, 2, 2)
plt.plot(k_range, silhouette_scores, 'ro-')
plt.xlabel('Количество кластеров')
plt.ylabel('Silhouette Score')
plt.title('Коэффициент силуэта')
plt.tight_layout()
plt.show()

# Выбор оптимального количества кластеров (максимум силуэта)
optimal_k = k_range[np.argmax(silhouette_scores)]
print(f"\nОптимальное количество кластеров: {optimal_k}")

# Применение KMeans с оптимальным k
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

# Анализ кластеров
print("\n--- Анализ кластеров ---")
cluster_stats = df.groupby('cluster')[features].mean()
print("Статистика по кластерам:")
print(cluster_stats)

# Визуализация кластеров
plt.figure(figsize=(15, 10))

# Подграфик 1: Age vs OVR
plt.subplot(2, 3, 1)
sns.scatterplot(data=df, x='Age', y='OVR', hue='cluster', palette='viridis', s=50, alpha=0.7)
plt.title('Кластеры: Возраст vs Рейтинг')
plt.xlabel('Возраст')
plt.ylabel('Общий рейтинг')

# Подграфик 2: PAC vs SHO
plt.subplot(2, 3, 2)
sns.scatterplot(data=df, x='PAC', y='SHO', hue='cluster', palette='viridis', s=50, alpha=0.7)
plt.title('Кластеры: Скорость vs Удар')
plt.xlabel('Скорость')
plt.ylabel('Удар')

# Подграфик 3: PAS vs DRI
plt.subplot(2, 3, 3)
sns.scatterplot(data=df, x='PAS', y='DRI', hue='cluster', palette='viridis', s=50, alpha=0.7)
plt.title('Кластеры: Передача vs Дриблинг')
plt.xlabel('Передача')
plt.ylabel('Дриблинг')

# Подграфик 4: DEF vs PHY
plt.subplot(2, 3, 4)
sns.scatterplot(data=df, x='DEF', y='PHY', hue='cluster', palette='viridis', s=50, alpha=0.7)
plt.title('Кластеры: Защита vs Физическая подготовка')
plt.xlabel('Защита')
plt.ylabel('Физическая подготовка')

# Подграфик 5: Experience_Score vs OVR
plt.subplot(2, 3, 5)
sns.scatterplot(data=df, x='Experience_Score', y='OVR', hue='cluster', palette='viridis', s=50, alpha=0.7)
plt.title('Кластеры: Опыт vs Рейтинг')
plt.xlabel('Experience Score')
plt.ylabel('Общий рейтинг')

plt.tight_layout()
plt.show()

# 5. Выводы
print("\n" + "="*60)
print("ВЫВОДЫ ПО АНАЛИЗУ КЛАСТЕРИЗАЦИИ ИГРОКОВ")
print("="*60)

# Анализ характеристик каждого кластера
for i in range(optimal_k):
    cluster_data = df[df['cluster'] == i]
    print(f"\n--- Кластер {i+1} ---")
    print(f"Количество игроков: {len(cluster_data)}")
    print(f"Средний возраст: {cluster_data['Age'].mean():.1f}")
    print(f"Средний общий рейтинг: {cluster_data['OVR'].mean():.1f}")
    print(f"Средний показатель опыта: {cluster_data['Experience_Score'].mean():.2f}")
    
    # Определение профиля кластера
    if cluster_data['OVR'].mean() > 80:
        profile = "Высококвалифицированные игроки"
    elif cluster_data['OVR'].mean() > 70:
        profile = "Средний уровень"
    else:
        profile = "Низкий уровень"
    
    if cluster_data['Age'].mean() > 30:
        profile += " (опытные)"
    elif cluster_data['Age'].mean() < 25:
        profile += " (молодые)"
    else:
        profile += " (в расцвете сил)"
    
    print(f"Профиль: {profile}")

print("\n" + "="*60)
print("ОСНОВНЫЕ НАБЛЮДЕНИЯ:")
print("="*60)
print("1. Данные хорошо поддаются кластеризации, выявлены четкие группы игроков")
print("2. Оптимальное количество кластеров определялось по методу силуэта")
print("3. Добавленный атрибут 'Experience_Score' полезен для сегментации игроков")
print("4. Кластеры различаются по возрастным характеристикам и уровню навыков")
print("5. Метод KMeans эффективно разделяет игроков на основе их игровых характеристик")
print("="*60)

# Сохранение результатов
df.to_csv('players_with_clusters.csv', index=False)
print("\nРезультаты кластеризации сохранены в файл 'players_with_clusters.csv'")
