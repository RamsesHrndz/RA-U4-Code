import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Crear datos simulados
# -----------------------------
np.random.seed(42)

# Transacciones normales
normal = np.random.normal(
    loc=[50, 12, 5, 3],
    scale=[10, 2, 1, 1],
    size=(200, 4)
)

# Transacciones fraudulentas
fraud = np.random.normal(
    loc=[200, 2, 20, 10],
    scale=[20, 1, 3, 2],
    size=(20, 4)
)

X = np.vstack((normal, fraud))
y = np.array([0]*200 + [1]*20)

print("\n=== DATOS ORIGINALES (primeras 5 filas) ===")
print(X[:5])

# -----------------------------
# 2. Escalar datos
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n=== DATOS ESCALADOS (primeras 5 filas) ===")
print(X_scaled[:5])

# -----------------------------
# 3. Aplicar PCA
# -----------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\n=== COMPONENTES PRINCIPALES ===")
print(pca.components_)

print("\n=== VARIANZA EXPLICADA ===")
print(pca.explained_variance_ratio_)

print("\n=== DATOS TRANSFORMADOS PCA (primeras 5 filas) ===")
print(X_pca[:5])

# -----------------------------
# 4. Graficar resultado
# -----------------------------
plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[y==0, 0],
    X_pca[y==0, 1],
    label="Transacciones normales"
)

plt.scatter(
    X_pca[y==1, 0],
    X_pca[y==1, 1],
    label="Fraudes"
)

plt.title("Detección de fraude usando PCA")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.legend()
plt.grid(True)

plt.show()