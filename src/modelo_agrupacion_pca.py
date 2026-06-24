# ============================================
# MODELO DE AGRUPACIÓN Y REDUCCIÓN DE DIMENSIONALIDAD
# Proyecto integrador: Reconocimiento facial y de voz
# Sistema: Acceso vehicular y peatonal para seguridad residencial u organizacional
# Herramienta: Python + pandas + scikit-learn + matplotlib
# ============================================

# 1. Importar librerías necesarias
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# 2. Cargar dataset
# Cada fila representa un intento de acceso capturado por el sistema biométrico.
df = pd.read_csv("data/accesos_biometricos.csv")

print("Vista previa del dataset:")
print(df.head())

# 3. Seleccionar variables para el modelo
# Se usan variables de rostro, voz y contexto del acceso.
variables_numericas = [
    "similitud_rostro",
    "confianza_voz",
    "calidad_imagen",
    "ruido_audio",
    "luminosidad",
    "distancia_rostro_m",
    "hora_acceso",
    "intentos_fallidos",
    "duracion_audio_seg"
]

variables_categoricas = ["tipo_acceso"]

X = df[variables_numericas + variables_categoricas]

# 4. Preprocesamiento
# - StandardScaler: normaliza variables numéricas para que ninguna domine por escala.
# - OneHotEncoder: convierte el tipo de acceso en columnas numéricas.
preprocesador = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), variables_numericas),
        ("cat", OneHotEncoder(drop="first"), variables_categoricas)
    ]
)

# 5. Modelo de agrupación K-Means
# Se eligen 3 grupos porque el sistema puede dividir los accesos en:
# 0) Acceso normal
# 1) Revisión por baja calidad
# 2) Posible riesgo o suplantación
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

pipeline = Pipeline(steps=[
    ("preprocesador", preprocesador),
    ("modelo_kmeans", kmeans)
])

# 6. Entrenar modelo
pipeline.fit(X)

# 7. Obtener clusters asignados
df["cluster"] = pipeline.named_steps["modelo_kmeans"].labels_

# 8. Reducción de dimensionalidad con PCA
# PCA reduce todas las variables procesadas a 2 componentes principales para graficar.
X_procesado = pipeline.named_steps["preprocesador"].transform(X)
pca = PCA(n_components=2, random_state=42)
componentes = pca.fit_transform(X_procesado)

df["PCA_1"] = componentes[:, 0]
df["PCA_2"] = componentes[:, 1]

# 9. Evaluación del clustering
silhouette = silhouette_score(X_procesado, df["cluster"])
davies = davies_bouldin_score(X_procesado, df["cluster"])
calinski = calinski_harabasz_score(X_procesado, df["cluster"])

metricas = pd.DataFrame({
    "Metrica": ["Silhouette Score", "Davies-Bouldin Index", "Calinski-Harabasz Index"],
    "Valor": [silhouette, davies, calinski]
})

print("\nMétricas de evaluación:")
print(metricas)

# 10. Interpretación automática de clusters
# Se calcula el promedio de las variables principales para describir cada grupo.
resumen_clusters = df.groupby("cluster")[variables_numericas].mean().round(2)
print("\nResumen por cluster:")
print(resumen_clusters)

# 11. Asignar interpretación humana a cada cluster
# Esta interpretación se basa en los promedios del grupo.
def interpretar_cluster(row):
    if row["similitud_rostro"] >= 0.80 and row["confianza_voz"] >= 0.80 and row["intentos_fallidos"] <= 1:
        return "Acceso normal"
    elif row["similitud_rostro"] >= 0.60 or row["confianza_voz"] >= 0.60:
        return "Revisión por baja calidad"
    else:
        return "Posible riesgo o suplantación"

interpretaciones = {}
for cluster_id, valores in resumen_clusters.iterrows():
    interpretaciones[cluster_id] = interpretar_cluster(valores)

df["interpretacion"] = df["cluster"].map(interpretaciones)

print("\nInterpretación de cada cluster:")
for cluster_id, texto in interpretaciones.items():
    print(f"Cluster {cluster_id}: {texto}")

# 12. Guardar resultados
df.to_csv("outputs/resultados_clusters.csv", index=False)
metricas.to_csv("outputs/metricas_clustering.csv", index=False)
resumen_clusters.to_csv("outputs/resumen_clusters.csv")

# 13. Visualización PCA
plt.figure(figsize=(8, 6))
for cluster_id in sorted(df["cluster"].unique()):
    datos_cluster = df[df["cluster"] == cluster_id]
    plt.scatter(
        datos_cluster["PCA_1"],
        datos_cluster["PCA_2"],
        label=f"Cluster {cluster_id}: {interpretaciones[cluster_id]}",
        s=80
    )

plt.title("Agrupación de accesos biométricos con K-Means y PCA")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/grafica_clusters_pca.png", dpi=300)
plt.show()

# 14. Gráfica de cantidad de accesos por cluster
conteo = df["interpretacion"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(conteo.index, conteo.values)
plt.title("Cantidad de registros por grupo detectado")
plt.xlabel("Grupo")
plt.ylabel("Cantidad de accesos")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("outputs/conteo_clusters.png", dpi=300)
plt.show()
