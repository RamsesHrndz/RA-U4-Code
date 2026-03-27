import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# -----------------------------
# 1. Crear datos simulados
# (clientes: compras vs gasto)
# -----------------------------
np.random.seed(1)

clientes1 = np.random.randn(50, 2) + [2, 2]   # bajo gasto
clientes2 = np.random.randn(50, 2) + [7, 4]   # gasto medio
clientes3 = np.random.randn(50, 2) + [5, 8]   # alto gasto

datos = np.vstack((clientes1, clientes2, clientes3))

# -----------------------------
# 2. Crear modelo K-Means
# -----------------------------
modelo = KMeans(n_clusters=3, random_state=0)
modelo.fit(datos)

# Resultados
etiquetas = modelo.labels_
centroides = modelo.cluster_centers_

# -----------------------------
# 4. Graficar salida del modelo
# -----------------------------
plt.figure()

# puntos agrupados
plt.scatter(datos[:, 0], datos[:, 1], c=etiquetas)

# centroides
plt.scatter(centroides[:, 0], centroides[:, 1],
            marker='X', s=200)

plt.title("Agrupación de Clientes con K-Means")
plt.xlabel("Número de compras")
plt.ylabel("Gasto del cliente")

plt.show()
