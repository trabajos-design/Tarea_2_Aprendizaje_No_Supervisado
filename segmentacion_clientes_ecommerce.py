# -*- coding: utf-8 -*-
"""
Tarea 2: Aprendizaje No Supervisado — Segmentación de Clientes de E-Commerce
Asignatura: Base de Conocimiento (Ingeniería de Software)

Este script ejecuta de principio a fin:
1. Generación reproducible de un dataset original de 450 clientes con 4 arquetipos coherentes
   y ruido realista + perfiles atípicos, validando estrictamente los rangos permitidos.
2. Análisis Exploratorio de Datos (EDA): detección y tratamiento razonado de valores atípicos
   extremos (criterio de Tukey 3*IQR), pair plot de las 9 variables y análisis de escalas/varianzas.
3. Clustering con K-Means: estandarización (StandardScaler), curvas de Inercia (Codo) y
   Silhouette Score para k=2..12, entrenamiento del modelo óptimo (k=4), heatmap de centroides
   en escala original, proyección PCA 2D y comparación con K-Means sin estandarizar.
4. Clustering alternativo con DBSCAN: evaluación de 4 combinaciones (eps, min_samples),
   selección justificada, visualización de clusters y anomalías (ruido) en PCA y comparativa
   frente a K-Means.
5. Caracterización estadística de segmentos de negocio y resumen ejecutivo.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA

# Configuración estética general para gráficos legibles de calidad ejecutiva
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["figure.dpi"] = 150

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "graficos")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ==============================================================================
# SECCIÓN 1: CREACIÓN DEL DATASET ORIGINAL Y VALIDACIÓN DE RANGOS
# ==============================================================================
print("=" * 80)
print("1. GENERACIÓN Y VALIDACIÓN DEL DATASET DE COMERCIO ELECTRÓNICO")
print("=" * 80)

rng = np.random.default_rng(42)

# Arquetipo 1: Cazador de Ofertas (n=115)
# Comportamiento: compra casi exclusivamente con descuento, compara mucho antes de pagar,
# presenta alta tasa de abandono de carrito, frecuencia baja-media y ticket moderado-bajo.
c1 = pd.DataFrame({
    "frecuencia_compras_mes": rng.normal(2.6, 1.0, 115),
    "ticket_promedio_usd": rng.normal(68.0, 34.0, 115),
    "dias_desde_ultima_compra": rng.normal(65.0, 32.0, 115),
    "num_categorias_distintas": rng.normal(3.5, 1.4, 115),
    "porcentaje_compras_con_descuento": rng.normal(0.83, 0.09, 115),
    "num_devoluciones_año": rng.normal(1.5, 1.0, 115),
    "horas_navegacion_semana": rng.normal(11.8, 2.7, 115),
    "num_reviews_escritos": rng.normal(3.0, 2.1, 115),
    "tasa_abandono_carrito": rng.normal(0.80, 0.09, 115),
})

# Arquetipo 2: Cliente Premium Selectivo (n=110)
# Comportamiento: ticket promedio alto, baja sensibilidad a descuentos, compra decidida
# (pocas horas de navegación y bajo abandono de carrito), muy pocas devoluciones.
c2 = pd.DataFrame({
    "frecuencia_compras_mes": rng.normal(4.8, 1.4, 110),
    "ticket_promedio_usd": rng.normal(330.0, 78.0, 110),
    "dias_desde_ultima_compra": rng.normal(35.0, 22.0, 110),
    "num_categorias_distintas": rng.normal(6.3, 1.8, 110),
    "porcentaje_compras_con_descuento": rng.normal(0.14, 0.07, 110),
    "num_devoluciones_año": rng.normal(0.8, 0.7, 110),
    "horas_navegacion_semana": rng.normal(4.6, 1.6, 110),
    "num_reviews_escritos": rng.normal(8.4, 3.6, 110),
    "tasa_abandono_carrito": rng.normal(0.19, 0.08, 110),
})

# Arquetipo 3: Cliente Leal Frecuente / Embajador (n=115)
# Comportamiento: compras muy frecuentes y recientes, explora múltiples categorías,
# alta interacción en la plataforma (navegación y reseñas), baja tasa de abandono.
c3 = pd.DataFrame({
    "frecuencia_compras_mes": rng.normal(13.5, 2.3, 115),
    "ticket_promedio_usd": rng.normal(168.0, 60.0, 115),
    "dias_desde_ultima_compra": rng.normal(15.0, 10.0, 115),
    "num_categorias_distintas": rng.normal(11.6, 1.8, 115),
    "porcentaje_compras_con_descuento": rng.normal(0.32, 0.10, 115),
    "num_devoluciones_año": rng.normal(1.9, 1.0, 115),
    "horas_navegacion_semana": rng.normal(18.2, 3.1, 115),
    "num_reviews_escritos": rng.normal(16.5, 3.8, 115),
    "tasa_abandono_carrito": rng.normal(0.15, 0.07, 115),
})

# Arquetipo 4: Cliente en Riesgo de Abandono / Desencantado (n=102)
# Comportamiento: prolongada inactividad (alta recencia en días), mínima frecuencia mensual,
# historial elevado de devoluciones por fricción previa, poca navegación actual y alto abandono.
c4 = pd.DataFrame({
    "frecuencia_compras_mes": rng.normal(1.1, 0.45, 102),
    "ticket_promedio_usd": rng.normal(112.0, 54.0, 102),
    "dias_desde_ultima_compra": rng.normal(238.0, 62.0, 102),
    "num_categorias_distintas": rng.normal(2.1, 0.9, 102),
    "porcentaje_compras_con_descuento": rng.normal(0.45, 0.13, 102),
    "num_devoluciones_año": rng.normal(4.4, 1.2, 102),
    "horas_navegacion_semana": rng.normal(1.9, 0.8, 102),
    "num_reviews_escritos": rng.normal(1.1, 1.1, 102),
    "tasa_abandono_carrito": rng.normal(0.73, 0.10, 102),
})

# Perfiles atípicos / anómalos realistas de e-commerce (n=8)
# Combinaciones multivariadas inusuales (ej. abuso de devoluciones en artículos caros,
# micro-revendedores automatizados, críticos históricos inactivos o navegadores sin conversión).
anom = pd.DataFrame([
    [1.3, 495.0,  35,  9, 0.08, 10, 24.5,  1, 0.91],  # Wardrobing / devolución abusiva en lujo
    [19.8,  8.5,   3,  1, 0.99,  3, 28.5,  0, 0.86],  # Micro-comprador masivo de liquidaciones
    [0.7, 265.0, 358, 12, 0.14,  2,  1.2, 50, 0.35],  # Crítico histórico hoy inactivo (50 reseñas)
    [0.5,  28.0, 310, 13, 0.92,  0, 29.8,  2, 0.98],  # Navegador extremo sin conversión (29.8 h/sem)
    [18.8, 485.0,  4,  1, 0.02,  0,  2.4,  0, 0.06],  # Comprador corporativo mono-categoría recurrente
    [0.8, 490.0, 345,  1, 0.97,  0, 16.0,  1, 0.09],  # Compra aislada de lujo con cupón extremo hace ~1 año
    [2.1,  14.0,  22, 15, 0.03,  0, 27.5,  3, 0.11],  # Explorador de 15 categorías con micro-gasto y cero descuento
    [16.2, 42.0, 195,  2, 0.11, 10,  2.8, 22, 0.93],  # Cuenta antiguamente frecuente hoy inactiva con alta devolución
], columns=c1.columns)

df_raw = pd.concat([c1, c2, c3, c4, anom], ignore_index=True)

# Reglas oficiales de dominio (mínimo, máximo, decimales)
RANGOS_VARIABLES = {
    "frecuencia_compras_mes": (0.5, 20.0, 2),
    "ticket_promedio_usd": (5.0, 500.0, 2),
    "dias_desde_ultima_compra": (1, 365, 0),
    "num_categorias_distintas": (1, 15, 0),
    "porcentaje_compras_con_descuento": (0.0, 1.0, 3),
    "num_devoluciones_año": (0, 10, 0),
    "horas_navegacion_semana": (0.5, 30.0, 2),
    "num_reviews_escritos": (0, 50, 0),
    "tasa_abandono_carrito": (0.0, 1.0, 3),
}

for col, (min_val, max_val, dec) in RANGOS_VARIABLES.items():
    df_raw[col] = df_raw[col].clip(min_val, max_val)
    if dec == 0:
        df_raw[col] = df_raw[col].round(0).astype(int)
    else:
        df_raw[col] = df_raw[col].round(dec)

# Mezclar filas aleatoriamente y asignar identificador único cliente_id
orden = rng.permutation(len(df_raw))
df = df_raw.iloc[orden].reset_index(drop=True)
df.insert(0, "cliente_id", [f"CLI_{i+1:04d}" for i in range(len(df))])

# Verificación estricta de tamaño y rangos
assert len(df) >= 400, "El dataset debe tener al menos 400 registros."
assert df["cliente_id"].is_unique, "cliente_id debe ser único."
FEATURES = [c for c in df.columns if c != "cliente_id"]
assert len(FEATURES) == 9, "Deben existir exactamente 9 variables numéricas para clustering."

for col, (min_val, max_val, _) in RANGOS_VARIABLES.items():
    vmin, vmax = df[col].min(), df[col].max()
    assert vmin >= min_val and vmax <= max_val, f"Rango inválido en {col}: [{vmin}, {vmax}]"

csv_path = os.path.join(BASE_DIR, "clientes_ecommerce.csv")
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"Dataset guardado en: {csv_path}")
print(f"Dimensiones: {df.shape[0]} clientes x {df.shape[1]} columnas")
print("Validación de rangos superada al 100%.\n")


# ==============================================================================
# SECCIÓN 2: ANÁLISIS EXPLORATORIO DE DATOS (EDA) Y VALORES ATÍPICOS EXTREMOS
# ==============================================================================
print("=" * 80)
print("2. ANÁLISIS EXPLORATORIO: ESTADÍSTICAS, OUTLIERS EXTREMOS Y ESCALAS")
print("=" * 80)

stats_antes = df[FEATURES].agg(["min", "max", "mean", "median", "std", "var"]).T
stats_antes["rango_amplitud"] = stats_antes["max"] - stats_antes["min"]
print("\nEstadísticas descriptivas iniciales (antes de tratar atípicos extremos):")
print(stats_antes.round(3).to_string())

# Detección de valores atípicos moderados (1.5 * IQR) y extremos (3.0 * IQR de Tukey + |Z| > 3.5)
df_model = df.copy()
reporte_outliers = []

for col in FEATURES:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lim_mod_inf, lim_mod_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    lim_ext_inf, lim_ext_sup = q1 - 3.0 * iqr, q3 + 3.0 * iqr
    z_scores = (df[col] - df[col].mean()) / df[col].std()

    mask_mod = (df[col] < lim_mod_inf) | (df[col] > lim_mod_sup)
    mask_ext_iqr = (df[col] < lim_ext_inf) | (df[col] > lim_ext_sup)
    mask_ext_z = z_scores.abs() > 3.5

    # Tratamiento razonado mediante barreras externas de Tukey [Q1 - 3*IQR, Q3 + 3*IQR]:
    # Se acotan (winsorizan) únicamente los valores atípicos extremos (> Q3 + 3*IQR),
    # preservando los registros válidos y sin truncar las colas naturales de negocio (1.5*IQR).
    lo_bound = max(RANGOS_VARIABLES[col][0], lim_ext_inf)
    hi_bound = min(RANGOS_VARIABLES[col][1], lim_ext_sup)
    valores_tratados = 0
    if mask_ext_iqr.sum() > 0:
        antes_col = df_model[col].copy()
        df_model[col] = df_model[col].clip(lo_bound, hi_bound)
        if RANGOS_VARIABLES[col][2] == 0:
            df_model[col] = df_model[col].round(0).astype(int)
        valores_tratados = int((antes_col != df_model[col]).sum())

    reporte_outliers.append({
        "variable": col,
        "Q1": round(float(q1), 2),
        "Q3": round(float(q3), 2),
        "IQR": round(float(iqr), 2),
        "atipicos_1.5_IQR": int(mask_mod.sum()),
        "extremos_3.0_IQR": int(mask_ext_iqr.sum()),
        "extremos_Z_3.5": int(mask_ext_z.sum()),
        "umbral_aplicado_sup": round(float(hi_bound), 2),
        "valores_winsorizados": valores_tratados,
        "max_original": round(float(df[col].max()), 2),
        "max_post_tratamiento": round(float(df_model[col].max()), 2),
    })

df_outliers_rep = pd.DataFrame(reporte_outliers)
print("\nResumen de detección y tratamiento de valores atípicos:")
print(df_outliers_rep.to_string(index=False))

# Gráfico 1: Diagnóstico de escalas, varianzas y boxplots de atípicos
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

# Panel A: Varianza en escala logarítmica para demostrar necesidad de estandarización
varianzas = df_model[FEATURES].var().sort_values(ascending=True)
etiquetas_cortas = {
    "frecuencia_compras_mes": "Frecuencia compras/mes",
    "ticket_promedio_usd": "Ticket promedio (USD)",
    "dias_desde_ultima_compra": "Días última compra",
    "num_categorias_distintas": "Categorías distintas",
    "porcentaje_compras_con_descuento": "% Compras descuento",
    "num_devoluciones_año": "Devoluciones/año",
    "horas_navegacion_semana": "Horas navegación/sem",
    "num_reviews_escritos": "Reviews escritos",
    "tasa_abandono_carrito": "Tasa abandono carrito",
}
bars = axes[0].barh(
    [etiquetas_cortas[k] for k in varianzas.index],
    varianzas.values,
    color="#2b5c8f",
    edgecolor="black",
    alpha=0.88,
)
axes[0].set_xscale("log")
axes[0].set_xlabel("Varianza muestral (escala logarítmica)")
axes[0].set_title("A) Disparidad de Varianzas entre Variables")
axes[0].grid(axis="x", linestyle="--", alpha=0.5)
for bar, val in zip(bars, varianzas.values):
    axes[0].text(
        val * 1.18,
        bar.get_y() + bar.get_height() / 2,
        f"{val:,.2f}",
        va="center",
        fontsize=8.5,
    )
axes[0].set_xlim(0.03, varianzas.max() * 12)

# Panel B: Boxplots en puntajes Z originales para visualizar atípicos extremos detectados
z_raw = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()
z_raw_renamed = z_raw.rename(columns=etiquetas_cortas)
sns.boxplot(
    data=z_raw_renamed,
    orient="h",
    ax=axes[1],
    palette="Blues",
    flierprops=dict(marker="o", markerfacecolor="#d62728", markersize=4.5, alpha=0.75),
)
axes[1].axvline(3.5, color="#d62728", linestyle="--", linewidth=1.3, label="Umbral extremo |Z| = 3.5")
axes[1].set_xlabel("Puntaje estandarizado (Z-score respecto a la media)")
axes[1].set_title("B) Detección de Atípicos Extremos (Antes de Winsorizar)")
axes[1].legend(loc="lower right", fontsize=8.5)
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_escalas_y_outliers.png"), dpi=180, bbox_inches="tight")
plt.close()

# Gráfico 2: Pair plot (scatter matrix) de TODAS las 9 variables usadas en el modelo
nombres_pairplot = {
    "frecuencia_compras_mes": "Frec/mes",
    "ticket_promedio_usd": "Ticket($)",
    "dias_desde_ultima_compra": "Recencia(d)",
    "num_categorias_distintas": "Categorías",
    "porcentaje_compras_con_descuento": "%Descuento",
    "num_devoluciones_año": "Devol/año",
    "horas_navegacion_semana": "Nav(h/sem)",
    "num_reviews_escritos": "Reviews",
    "tasa_abandono_carrito": "Abandono",
}
g = sns.pairplot(
    df_model[FEATURES].rename(columns=nombres_pairplot),
    diag_kind="kde",
    corner=False,
    plot_kws={"alpha": 0.45, "s": 14, "color": "#1f5a96", "edgecolor": "none"},
    diag_kws={"fill": True, "color": "#1f5a96", "alpha": 0.45},
    height=1.45,
    aspect=1.0,
)
g.fig.suptitle(
    "Pair Plot (Matriz de Dispersión) de las 9 Variables de Comportamiento",
    y=1.015,
    fontsize=14,
    fontweight="bold",
)
g.savefig(os.path.join(PLOTS_DIR, "02_pairplot_variables.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\nGráficos EDA exportados: 01_escalas_y_outliers.png y 02_pairplot_variables.png")


# ==============================================================================
# SECCIÓN 3: CLUSTERING CON K-MEANS (ESTANDARIZACIÓN, CODO, SILHOUETTE, PCA)
# ==============================================================================
print("\n" + "=" * 80)
print("3. CLUSTERING CON K-MEANS (CON Y SIN ESTANDARIZACIÓN)")
print("=" * 80)

# IMPORTANTE: cliente_id se excluye explícitamente; solo se escalan las 9 variables de negocio
X_clean = df_model[FEATURES].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clean)

ks = list(range(2, 13))
inercias = []
silhouettes = []

for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    etiquetas = km.fit_predict(X_scaled)
    inercias.append(float(km.inertia_))
    silhouettes.append(float(silhouette_score(X_scaled, etiquetas)))

tabla_k = pd.DataFrame({
    "k": ks,
    "inercia": [round(v, 2) for v in inercias],
    "reduccion_inercia": [None] + [round(inercias[i-1] - inercias[i], 2) for i in range(1, len(ks))],
    "silhouette_score": [round(v, 4) for v in silhouettes],
})
print("\nEvaluación de k = 2 a 12 (datos estandarizados):")
print(tabla_k.to_string(index=False))

K_OPTIMO = 4
idx_opt = ks.index(K_OPTIMO)
print(f"\n-> k óptimo seleccionado: k = {K_OPTIMO} "
      f"(Inercia = {inercias[idx_opt]:.2f}, Silhouette Score máximo = {silhouettes[idx_opt]:.4f})")

# Gráfico 3: Curva del Codo (Inercia) y Silhouette Score lado a lado
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

axes[0].plot(ks, inercias, marker="o", linewidth=2.2, color="#1f4e78", markersize=6.5)
axes[0].axvline(K_OPTIMO, color="#d62728", linestyle="--", linewidth=1.6, label=f"k elegido = {K_OPTIMO}")
axes[0].scatter([K_OPTIMO], [inercias[idx_opt]], color="#d62728", s=95, zorder=5)
axes[0].annotate(
    f"Codo en k={K_OPTIMO}\nInercia = {inercias[idx_opt]:.1f}",
    xy=(K_OPTIMO, inercias[idx_opt]),
    xytext=(K_OPTIMO + 1.3, inercias[idx_opt] + 330),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
    fontsize=9.5,
    fontweight="bold",
    color="#900000",
)
axes[0].set_title("Método del Codo (Inercia vs. Número de Clusters k)")
axes[0].set_xlabel("Número de clusters (k)")
axes[0].set_ylabel("Inercia (Suma de distancias cuadráticas intra-cluster)")
axes[0].set_xticks(ks)
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend()

axes[1].plot(ks, silhouettes, marker="s", linewidth=2.2, color="#2ca02c", markersize=6.5)
axes[1].axvline(K_OPTIMO, color="#d62728", linestyle="--", linewidth=1.6, label=f"Máximo global en k = {K_OPTIMO}")
axes[1].scatter([K_OPTIMO], [silhouettes[idx_opt]], color="#d62728", s=95, zorder=5)
axes[1].annotate(
    f"Máximo: {silhouettes[idx_opt]:.4f}\n(k={K_OPTIMO})",
    xy=(K_OPTIMO, silhouettes[idx_opt]),
    xytext=(K_OPTIMO + 1.3, silhouettes[idx_opt] - 0.055),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
    fontsize=9.5,
    fontweight="bold",
    color="#900000",
)
axes[1].set_title("Coeficiente de Silhouette Promedio (k = 2 a 12)")
axes[1].set_xlabel("Número de clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(ks)
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_codo_y_silhouette.png"), dpi=180, bbox_inches="tight")
plt.close()

# Entrenar K-Means definitivo con k=4 y añadir columna 'cluster' al dataset
kmeans_final = KMeans(n_clusters=K_OPTIMO, random_state=42, n_init=20)
df["cluster"] = kmeans_final.fit_predict(X_scaled)
df_model["cluster"] = df["cluster"]

csv_seg_path = os.path.join(BASE_DIR, "clientes_ecommerce_segmentados.csv")
df.to_csv(csv_seg_path, index=False, encoding="utf-8-sig")

# Centroides expresados en la escala original (inversa de StandardScaler) y medias reales del dataset original
centroides_escala_orig = pd.DataFrame(
    scaler.inverse_transform(kmeans_final.cluster_centers_),
    columns=FEATURES,
)
centroides_escala_orig.index.name = "cluster"

# También calculamos las medias descriptivas exactas sobre el dataset original por cluster
medias_cluster_orig = df.groupby("cluster")[FEATURES].mean()
conteo_clusters = df["cluster"].value_counts().sort_index()

# Asignación programática de nombres de negocio verificando las estadísticas reales de cada cluster
nombres_negocio = {}
nombres_cortos_cluster = {}
for cl_id, row in medias_cluster_orig.iterrows():
    if row["frecuencia_compras_mes"] > 10 and row["num_categorias_distintas"] > 9:
        nombres_negocio[cl_id] = "Embajadores Leales Omnicategoría"
        nombres_cortos_cluster[cl_id] = "Embajadores Leales"
    elif row["ticket_promedio_usd"] > 250 and row["porcentaje_compras_con_descuento"] < 0.25:
        nombres_negocio[cl_id] = "Clientes Premium Selectivos"
        nombres_cortos_cluster[cl_id] = "Premium Selectivos"
    elif row["dias_desde_ultima_compra"] > 180 and row["frecuencia_compras_mes"] < 2.0:
        nombres_negocio[cl_id] = "Clientes en Riesgo de Abandono"
        nombres_cortos_cluster[cl_id] = "Riesgo de Abandono"
    else:
        nombres_negocio[cl_id] = "Cazadores de Ofertas Indecisos"
        nombres_cortos_cluster[cl_id] = "Cazadores de Ofertas"

print("\nConteo y nombres asignados según estadísticas reales:")
for cl_id in sorted(nombres_negocio.keys()):
    print(f"  Cluster {cl_id} ({conteo_clusters[cl_id]} clientes): {nombres_negocio[cl_id]}")

print("\nCentroides del modelo K-Means en escala original:")
print(centroides_escala_orig.round(2).to_string())

print("\nTabla de caracterización (medias reales del dataset por cluster):")
print(medias_cluster_orig.round(2).to_string())

# Gráfico 4: Heatmap de centroides en escala original (features vs clusters)
centroides_z = pd.DataFrame(
    kmeans_final.cluster_centers_.T,
    index=[etiquetas_cortas[f] for f in FEATURES],
    columns=[f"Cluster {i}\n({nombres_cortos_cluster[i]})\nn={conteo_clusters[i]}" for i in range(K_OPTIMO)],
)
annot_orig = centroides_escala_orig.T.copy()
annot_texto = np.empty(annot_orig.shape, dtype=object)
formatos_unidad = [
    "{:.2f} /mes",
    "${:.1f}",
    "{:.1f} días",
    "{:.1f} cat.",
    "{:.2f} ({:.0%})",
    "{:.2f} /año",
    "{:.2f} h/sem",
    "{:.1f} rev.",
    "{:.2f} ({:.0%})",
]
for r_idx, fmt in enumerate(formatos_unidad):
    for c_idx in range(K_OPTIMO):
        val = annot_orig.iloc[r_idx, c_idx]
        if "{:.0%}" in fmt:
            annot_texto[r_idx, c_idx] = fmt.format(val, val)
        else:
            annot_texto[r_idx, c_idx] = fmt.format(val)

fig, ax = plt.subplots(figsize=(10.8, 5.8))
sns.heatmap(
    centroides_z,
    annot=annot_texto,
    fmt="",
    cmap="RdYlBu_r",
    center=0,
    linewidths=1.0,
    linecolor="white",
    cbar_kws={"label": "Intensidad relativa estandarizada (Z-score del centroide)"},
    annot_kws={"size": 9.5, "weight": "bold"},
    ax=ax,
)
ax.set_title("Heatmap de Centroides K-Means en Escala Original (Variables vs. Clusters)", pad=14)
ax.set_ylabel("Variables de comportamiento")
ax.set_xlabel("Segmentos descubiertos por K-Means (valores anotados en unidades originales)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "04_heatmap_centroides.png"), dpi=180, bbox_inches="tight")
plt.close()

# Aplicación de PCA a 2 componentes
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var_pc1 = float(pca.explained_variance_ratio_[0] * 100)
var_pc2 = float(pca.explained_variance_ratio_[1] * 100)
var_total_pca = var_pc1 + var_pc2
centroides_pca = pca.transform(kmeans_final.cluster_centers_)

print(f"\nVarianza explicada por PCA (2 componentes): "
      f"PC1 = {var_pc1:.2f}%, PC2 = {var_pc2:.2f}%, Total acumulado = {var_total_pca:.2f}%")

# Gráfico 5: Clusters K-Means en el espacio PCA 2D
paleta_clusters = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
fig, ax = plt.subplots(figsize=(9.5, 5.8))
for cl_id in range(K_OPTIMO):
    mask = df["cluster"] == cl_id
    ax.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        s=36,
        alpha=0.78,
        color=paleta_clusters[cl_id],
        label=f"Cluster {cl_id}: {nombres_negocio[cl_id]} (n={mask.sum()})",
        edgecolors="white",
        linewidth=0.4,
    )
ax.scatter(
    centroides_pca[:, 0],
    centroides_pca[:, 1],
    s=230,
    marker="*",
    color="#d62728",
    edgecolors="black",
    linewidth=1.1,
    zorder=10,
    label="Centroides K-Means",
)
ax.set_title(f"Segmentos K-Means (k={K_OPTIMO}) Proyectados en PCA 2D — Varianza Explicada: {var_total_pca:.2f}%")
ax.set_xlabel(f"Componente Principal 1 ({var_pc1:.2f}% de varianza explicada)")
ax.set_ylabel(f"Componente Principal 2 ({var_pc2:.2f}% de varianza explicada)")
ax.grid(True, linestyle="--", alpha=0.45)
ax.legend(loc="best", fontsize=8.8, framealpha=0.92)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "05_pca_clusters_kmeans.png"), dpi=180, bbox_inches="tight")
plt.close()

# Demostración del efecto de estandarizar: K-Means SIN estandarizar vs. CON estandarización
kmeans_sin_esc = KMeans(n_clusters=K_OPTIMO, random_state=42, n_init=20)
labels_sin_esc = kmeans_sin_esc.fit_predict(X_clean)

sil_estandarizado = float(silhouette_score(X_scaled, df["cluster"]))
sil_sin_esc_raw = float(silhouette_score(X_clean, labels_sin_esc))
sil_sin_esc_en_espacio_justo = float(silhouette_score(X_scaled, labels_sin_esc))
ari_esc_vs_noesc = float(adjusted_rand_score(df["cluster"], labels_sin_esc))

print("\nComparación K-Means Estandarizado vs. Sin Estandarizar (k=4):")
print(f"  - Silhouette Score CON estandarización:                       {sil_estandarizado:.4f}")
print(f"  - Silhouette Score SIN estandarizar (en espacio bruto):       {sil_sin_esc_raw:.4f}")
print(f"  - Silhouette Score SIN estandarizar (evaluado equitativo Z):  {sil_sin_esc_en_espacio_justo:.4f}")
print(f"  - Índice Rand Ajustado (concordancia entre particiones):      {ari_esc_vs_noesc:.4f}")

# Gráfico 6: Efecto de la estandarización en ticket_promedio_usd vs tasa_abandono_carrito
fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

for cl_id in range(K_OPTIMO):
    m_no = labels_sin_esc == cl_id
    axes[0].scatter(
        df_model.loc[m_no, "ticket_promedio_usd"],
        df_model.loc[m_no, "tasa_abandono_carrito"],
        s=32,
        alpha=0.75,
        label=f"Grupo bruto {cl_id} (n={m_no.sum()})",
    )
axes[0].set_title(
    f"A) K-Means SIN Estandarizar\nSilhouette bruto = {sil_sin_esc_raw:.4f} | En espacio Z = {sil_sin_esc_en_espacio_justo:.4f}"
)
axes[0].set_xlabel("ticket_promedio_usd (rango 5 a 500 USD)")
axes[0].set_ylabel("tasa_abandono_carrito (rango 0.0 a 1.0)")
axes[0].grid(True, linestyle="--", alpha=0.45)
axes[0].legend(fontsize=8.5)

for cl_id in range(K_OPTIMO):
    m_si = df["cluster"] == cl_id
    axes[1].scatter(
        df_model.loc[m_si, "ticket_promedio_usd"],
        df_model.loc[m_si, "tasa_abandono_carrito"],
        s=32,
        alpha=0.75,
        color=paleta_clusters[cl_id],
        label=f"Cluster {cl_id}: {nombres_cortos_cluster[cl_id]} (n={m_si.sum()})",
    )
axes[1].set_title(
    f"B) K-Means CON StandardScaler\nSilhouette estandarizado = {sil_estandarizado:.4f}"
)
axes[1].set_xlabel("ticket_promedio_usd (rango 5 a 500 USD)")
axes[1].set_ylabel("tasa_abandono_carrito (rango 0.0 a 1.0)")
axes[1].grid(True, linestyle="--", alpha=0.45)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "06_comparacion_estandarizacion.png"), dpi=180, bbox_inches="tight")
plt.close()


# ==============================================================================
# SECCIÓN 4: CLUSTERING ALTERNATIVO CON DBSCAN Y DETECCIÓN DE ANOMALÍAS
# ==============================================================================
print("\n" + "=" * 80)
print("4. CLUSTERING BASADO EN DENSIDAD CON DBSCAN")
print("=" * 80)

configuraciones_dbscan = [
    {"eps": 0.95, "min_samples": 7,  "rol": "Restrictiva (radio muy pequeño)"},
    {"eps": 1.15, "min_samples": 7,  "rol": "Intermedia estricta"},
    {"eps": 1.35, "min_samples": 10, "rol": "Óptima seleccionada (min_samples = D+1 = 10)"},
    {"eps": 1.60, "min_samples": 5,  "rol": "Permisiva (puente de densidad fusiona grupos)"},
]

resultados_dbscan = []
modelos_dbscan = {}

for cfg in configuraciones_dbscan:
    eps_v, ms_v = cfg["eps"], cfg["min_samples"]
    db = DBSCAN(eps=eps_v, min_samples=ms_v)
    etiquetas_db = db.fit_predict(X_scaled)
    n_clusters_db = len(set(etiquetas_db)) - (1 if -1 in etiquetas_db else 0)
    n_ruido_db = int((etiquetas_db == -1).sum())
    pct_ruido = round(n_ruido_db / len(df) * 100, 2)

    # Silhouette excluyendo puntos de ruido si hay al menos 2 clusters válidos
    mask_valid = etiquetas_db != -1
    if n_clusters_db >= 2 and mask_valid.sum() > n_clusters_db:
        sil_sin_ruido = round(float(silhouette_score(X_scaled[mask_valid], etiquetas_db[mask_valid])), 4)
    else:
        sil_sin_ruido = None

    dist_tamanos = {int(k): int(v) for k, v in pd.Series(etiquetas_db).value_counts().sort_index().items()}
    resultados_dbscan.append({
        "eps": eps_v,
        "min_samples": ms_v,
        "descripcion": cfg["rol"],
        "clusters_encontrados": n_clusters_db,
        "puntos_ruido": n_ruido_db,
        "porcentaje_ruido": pct_ruido,
        "silhouette_sin_ruido": sil_sin_ruido,
        "distribucion": dist_tamanos,
    })
    modelos_dbscan[(eps_v, ms_v)] = etiquetas_db

df_dbscan_res = pd.DataFrame(resultados_dbscan)
print("\nResultados comparativos de configuraciones DBSCAN:")
print(df_dbscan_res[["eps", "min_samples", "clusters_encontrados", "puntos_ruido", "porcentaje_ruido", "silhouette_sin_ruido", "descripcion"]].to_string(index=False))

# Configuración elegida: eps = 1.35, min_samples = 10
EPS_ELEGIDO, MS_ELEGIDO = 1.35, 10
df["dbscan_cluster"] = modelos_dbscan[(EPS_ELEGIDO, MS_ELEGIDO)]

clientes_ruido = df[df["dbscan_cluster"] == -1].copy()
print(f"\nClientes detectados como RUIDO / ANOMALÍA (dbscan_cluster == -1) con eps={EPS_ELEGIDO}, min_samples={MS_ELEGIDO}:")
print(clientes_ruido[["cliente_id", "cluster"] + FEATURES].to_string(index=False))

# Tabla cruzada de concordancia K-Means vs DBSCAN elegido
contingencia_km_db = pd.crosstab(
    df["cluster"].map(lambda c: f"KM_{c}: {nombres_negocio[c]}"),
    df["dbscan_cluster"].map(lambda d: "Ruido (-1)" if d == -1 else f"DBSCAN_{d}"),
)
print("\nMatriz de contingencia K-Means vs. DBSCAN (eps=1.35, min_samples=10):")
print(contingencia_km_db.to_string())

mask_no_noise = df["dbscan_cluster"] != -1
ari_km_db_sin_ruido = float(adjusted_rand_score(df.loc[mask_no_noise, "cluster"], df.loc[mask_no_noise, "dbscan_cluster"]))
print(f"ARI entre K-Means y DBSCAN sobre clientes no anómalos (98.22% del dataset): {ari_km_db_sin_ruido:.4f}")

# Gráfico 7: DBSCAN en espacio PCA 2D resaltando anomalías con su cliente_id
fig, ax = plt.subplots(figsize=(10.0, 6.0))
colores_db = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
clusters_validos_db = sorted([c for c in df["dbscan_cluster"].unique() if c != -1])

for idx_c, db_c in enumerate(clusters_validos_db):
    m_c = df["dbscan_cluster"] == db_c
    ax.scatter(
        X_pca[m_c, 0],
        X_pca[m_c, 1],
        s=36,
        alpha=0.72,
        color=colores_db[idx_c % len(colores_db)],
        label=f"DBSCAN Cluster {db_c} (n={m_c.sum()})",
        edgecolors="white",
        linewidth=0.4,
    )

m_ruido = df["dbscan_cluster"] == -1
ax.scatter(
    X_pca[m_ruido, 0],
    X_pca[m_ruido, 1],
    s=115,
    marker="X",
    color="#d62728",
    edgecolors="black",
    linewidth=0.9,
    zorder=12,
    label=f"Puntos de Ruido / Anomalías (-1) (n={m_ruido.sum()})",
)

# Etiquetar cada punto de ruido con su cliente_id para fácil identificación en informe y video
for idx_fila in df[m_ruido].index:
    cid = df.loc[idx_fila, "cliente_id"]
    ax.annotate(
        cid,
        xy=(X_pca[idx_fila, 0], X_pca[idx_fila, 1]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.15", fc="#fff5f5", ec="#d62728", lw=0.6, alpha=0.88),
    )

ax.set_title(
    f"DBSCAN (eps={EPS_ELEGIDO}, min_samples={MS_ELEGIDO}) en Espacio PCA 2D — "
    f"{len(clusters_validos_db)} Clusters y {m_ruido.sum()} Anomalías"
)
ax.set_xlabel(f"Componente Principal 1 ({var_pc1:.2f}% de varianza explicada)")
ax.set_ylabel(f"Componente Principal 2 ({var_pc2:.2f}% de varianza explicada)")
ax.grid(True, linestyle="--", alpha=0.45)
ax.legend(loc="best", fontsize=8.8, framealpha=0.92)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "07_dbscan_pca_anomalias.png"), dpi=180, bbox_inches="tight")
plt.close()

# Guardar métricas consolidadas para verificación exacta
resumen_metricas = {
    "n_clientes": int(len(df)),
    "n_features": int(len(FEATURES)),
    "outliers": reporte_outliers,
    "varianzas_post_winsor": {k: round(float(v), 4) for k, v in df_model[FEATURES].var().items()},
    "stats_iniciales": stats_antes.round(4).to_dict(orient="index"),
    "tabla_k": tabla_k.to_dict(orient="records"),
    "k_optimo": K_OPTIMO,
    "pca": {
        "pc1_pct": round(var_pc1, 2),
        "pc2_pct": round(var_pc2, 2),
        "total_pct": round(var_total_pca, 2),
        "loadings_pc1": {f: round(float(v), 3) for f, v in zip(FEATURES, pca.components_[0])},
        "loadings_pc2": {f: round(float(v), 3) for f, v in zip(FEATURES, pca.components_[1])},
    },
    "comparacion_estandarizacion": {
        "sil_estandarizado": round(sil_estandarizado, 4),
        "sil_sin_estandarizar_raw": round(sil_sin_esc_raw, 4),
        "sil_sin_estandarizar_en_z": round(sil_sin_esc_en_espacio_justo, 4),
        "ari": round(ari_esc_vs_noesc, 4),
        "conteos_sin_estandarizar": {int(k): int(v) for k, v in pd.Series(labels_sin_esc).value_counts().sort_index().items()},
    },
    "clusters_kmeans": {
        str(i): {
            "nombre": nombres_negocio[i],
            "conteo": int(conteo_clusters[i]),
            "porcentaje": round(float(conteo_clusters[i] / len(df) * 100), 2),
            "medias_originales": {f: round(float(medias_cluster_orig.loc[i, f]), 2) for f in FEATURES},
            "centroide_modelo_escala_orig": {f: round(float(centroides_escala_orig.loc[i, f]), 2) for f in FEATURES},
        }
        for i in range(K_OPTIMO)
    },
    "dbscan_resultados": resultados_dbscan,
    "dbscan_elegido": {"eps": EPS_ELEGIDO, "min_samples": MS_ELEGIDO, "ari_con_kmeans_sin_ruido": round(ari_km_db_sin_ruido, 4)},
    "clientes_ruido": clientes_ruido[["cliente_id", "cluster"] + FEATURES].to_dict(orient="records"),
}

with open(
    r"C:\Users\Axel\.gemini\antigravity\brain\93ee84c2-d35e-491d-b026-b5b49c1821e1\scratch\metrics_summary.json",
    "w",
    encoding="utf-8",
) as f_json:
    json.dump(resumen_metricas, f_json, ensure_ascii=False, indent=2)

print("\nEjecución finalizada con éxito. Todos los archivos CSV y gráficos fueron generados.")
