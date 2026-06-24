# Modelo de agrupación y reducción de dimensionalidad

Proyecto integrador: Reconocimiento facial y reconocimiento de voz para acceso vehicular y peatonal en un sistema de seguridad residencial u organizacional.

## Objetivo
Aplicar un modelo de aprendizaje no supervisado para agrupar intentos de acceso biométrico y reducir la dimensionalidad de los datos para visualizar los patrones encontrados.

## Herramientas utilizadas
- Python
- pandas
- scikit-learn
- matplotlib

## Modelo aplicado
- Agrupación: K-Means
- Reducción de dimensionalidad: PCA
- Métricas: Silhouette Score, Davies-Bouldin Index y Calinski-Harabasz Index

## Estructura
```text
modelo_agrupacion_pca_acceso_biometrico/
├── data/
│   └── accesos_biometricos.csv
├── src/
│   └── modelo_agrupacion_pca.py
├── docs/
│   └── reporte_modelo_agrupacion_pca.md
├── outputs/
├── requirements.txt
└── README.md
```

## Cómo ejecutar
1. Instalar dependencias:
```bash
pip install -r requirements.txt
```

2. Ejecutar el modelo desde la carpeta principal:
```bash
python src/modelo_agrupacion_pca.py
```

3. Revisar resultados en:
```text
outputs/resultados_clusters.csv
outputs/metricas_clustering.csv
outputs/resumen_clusters.csv
outputs/grafica_clusters_pca.png
outputs/conteo_clusters.png
```
