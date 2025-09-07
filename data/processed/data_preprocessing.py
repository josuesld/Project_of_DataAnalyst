# Importar bibliotecas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans

# Cargar DataFrame
df = pd.read_csv("data/raw/ventas_electronica.csv")

# Producto más vendido
producto_mas_vendido = df['producto'].value_counts().idxmax()
print("El producto más vendido es:", producto_mas_vendido)

# Estadísticas de ganancia y precio
ganancia_media = np.mean(df['ganancia'])
ganancia_desviacion = np.std(df['ganancia'])
precio_media = np.mean(df['precio'])
precio_desviacion = np.std(df['precio'])

# Gráficos
fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# Gráfico de ganancia
sns.histplot(df['ganancia'], ax=axs[0], bins=10, kde=True, color='#87CEEB')
axs[0].axvline(ganancia_media, color='red', label='Media')
axs[0].axvline(ganancia_media + ganancia_desviacion, color='orange', linestyle='--', label='Media + 1 Desviación')
axs[0].axvline(ganancia_media - ganancia_desviacion, color='orange', linestyle='--', label='Media - 1 Desviación')
axs[0].set_title('Distribución de Ganancia')
axs[0].set_xlabel('Ganancia')
axs[0].set_ylabel('Frecuencia')
axs[0].legend()

# Gráfico de precio
sns.histplot(df['precio'], ax=axs[1], bins=10, kde=True, color='#3CB371')
axs[1].axvline(precio_media, color='red', label='Media')
axs[1].axvline(precio_media + precio_desviacion, color='blue', linestyle='--', label='Media + 1 Desviación')
axs[1].axvline(precio_media - precio_desviacion, color='blue', linestyle='--', label='Media - 1 Desviación')
axs[1].set_title('Distribución de Precio')
axs[1].set_xlabel('Precio')
axs[1].set_ylabel('Frecuencia')
axs[1].legend()

# Gráfico de tendencia de ventas
sns.lineplot(x=df.index, y=df['ganancia'], ax=axs[2], color='#6495ED')
axs[2].set_title('Tendencia de Ventas')
axs[2].set_xlabel('Índice')
axs[2].set_ylabel('Ganancia')

plt.tight_layout()
plt.show()

# Modelado predictivo
X = df[['precio', 'cantidad']]
y = df['ganancia']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Análisis de segmentación de productos
kmeans = KMeans(n_clusters=3)
kmeans.fit(df[['precio', 'ganancia']])
df['segmento'] = kmeans.labels_

# Recomendaciones
print("Recomendaciones:")
print("Los productos con mayor ganancia son aquellos con precios entre", np.min(df['precio'][df['ganancia'] > np.mean(df['ganancia'])]), "y", np.max(df['precio'][df['ganancia'] > np.mean(df['ganancia'])]))
print("Se recomienda aumentar la producción y promoción de estos productos.")

# Presentación de resultados
print("Resumen de resultados:")
print("El producto más vendido es:", producto_mas_vendido)
print("La ganancia media es:", ganancia_media)
print("La desviación estándar de la ganancia es:", ganancia_desviacion)