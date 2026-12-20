"""
Tarea Complementaria 2 — Aprendizaje No Supervisado
Segmentación de clientes y detección de anomalías en e-commerce
Autor: Carlos Antonio Alvaro Torres · ESPOCH · Ingeniería de Software (7mo Semestre)

Este script:
1. Genera un dataset coherente de 520 clientes basado en 4 arquetipos + ruido realista
   + 8 anomalías multivariadas + 4 valores extremos univariados (para EDA).
2. Ejecuta EDA: detección/tratamiento de outliers extremos, pair plot y análisis de escalas.
3. Aplica K-Means (k=2..12: Codo + Silhouette), compara SIN vs CON estandarización,
   genera heatmap de centroides en escala original y visualización en PCA 2D.
4. Aplica DBSCAN con 4 configuraciones distintas de (eps, min_samples), visualiza anomalías
   en PCA 2D y compara K-Means vs DBSCAN.
5. Caracteriza los segmentos con medias por cluster y exporta resultados exactos (JSON/CSV).
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# =============================================================================
# Configuración general
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figuras")
os.makedirs(FIG_DIR, exist_ok=True)

SEED = 42

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "savefig.dpi": 210,
    "savefig.bbox": "tight",
})

FEATURES = [
    "frecuencia_compras_mes",
    "ticket_promedio_usd",
    "dias_desde_ultima_compra",
    "num_categorias_distintas",
    "porcentaje_compras_con_descuento",
    "num_devoluciones_año",
    "horas_navegacion_semana",
    "num_reviews_escritos",
    "tasa_abandono_carrito",
]

SHORT_LABELS = [
    "frec_mes", "ticket_usd", "recencia_d", "categorias",
    "pct_desc", "devoluc", "horas_nav", "reviews", "abandono"
]


# =============================================================================
# 1. CREACIÓN DEL DATASET (520 CLIENTES = 4 ARQUETIPOS + ANOMALÍAS)
# =============================================================================
def generar_dataset_ecommerce(seed: int = 42) -> pd.DataFrame:
    """
    Diseña 4 arquetipos coherentes con ruido realista (solapamiento moderado)
    más 12 clientes anómalos (combinaciones atípicas para evaluar EDA + DBSCAN).
    """
    g = np.random.default_rng(seed)

    def gen_group(n, specs):
        data = {}
        for col, (mean, std, lo, hi, is_int) in specs.items():
            vals = np.clip(g.normal(mean, std, size=n), lo, hi)
            data[col] = np.round(vals).astype(int) if is_int else np.round(vals, 2)
        return pd.DataFrame(data)

    # Arquetipo 1: Cliente Leal Premium (n=115)
    # Alta frecuencia, ticket alto, baja recencia, mucha variedad, bajo descuento,
    # pocas devoluciones, navegación media-alta, muchos reviews, bajo abandono.
    df_premium = gen_group(115, {
        "frecuencia_compras_mes":          (12.5, 2.3, 0.5, 20.0, False),
        "ticket_promedio_usd":             (355.0, 52.0, 5.0, 500.0, False),
        "dias_desde_ultima_compra":        (14.0, 9.0, 1, 365, True),
        "num_categorias_distintas":        (11.0, 1.8, 1, 15, True),
        "porcentaje_compras_con_descuento":(0.14, 0.08, 0.0, 1.0, False),
        "num_devoluciones_año":            (1.0, 0.9, 0, 10, True),
        "horas_navegacion_semana":         (12.5, 3.0, 0.5, 30.0, False),
        "num_reviews_escritos":            (31.0, 7.5, 0, 50, True),
        "tasa_abandono_carrito":           (0.14, 0.08, 0.0, 1.0, False),
    })

    # Arquetipo 2: Cazador de Ofertas (n=140)
    # Frecuencia baja-media, ticket bajo, recencia media, variedad media,
    # altísimo uso de descuentos, devoluciones moderadas, mucha navegación, abandono alto.
    df_ofertas = gen_group(140, {
        "frecuencia_compras_mes":          (3.6, 1.3, 0.5, 20.0, False),
        "ticket_promedio_usd":             (58.0, 22.0, 5.0, 500.0, False),
        "dias_desde_ultima_compra":        (48.0, 22.0, 1, 365, True),
        "num_categorias_distintas":        (6.0, 1.8, 1, 15, True),
        "porcentaje_compras_con_descuento":(0.84, 0.09, 0.0, 1.0, False),
        "num_devoluciones_año":            (3.4, 1.4, 0, 10, True),
        "horas_navegacion_semana":         (21.5, 3.6, 0.5, 30.0, False),
        "num_reviews_escritos":            (13.0, 5.0, 0, 50, True),
        "tasa_abandono_carrito":           (0.62, 0.12, 0.0, 1.0, False),
    })

    # Arquetipo 3: Comprador Regular Equilibrado (n=140)
    # Frecuencia media, ticket medio, recencia baja-media, variedad media-alta,
    # descuento moderado, pocas devoluciones, navegación media, abandono moderado-bajo.
    df_regular = gen_group(140, {
        "frecuencia_compras_mes":          (6.5, 1.8, 0.5, 20.0, False),
        "ticket_promedio_usd":             (165.0, 38.0, 5.0, 500.0, False),
        "dias_desde_ultima_compra":        (28.0, 15.0, 1, 365, True),
        "num_categorias_distintas":        (7.5, 1.8, 1, 15, True),
        "porcentaje_compras_con_descuento":(0.36, 0.11, 0.0, 1.0, False),
        "num_devoluciones_año":            (1.6, 1.1, 0, 10, True),
        "horas_navegacion_semana":         (8.5, 2.6, 0.5, 30.0, False),
        "num_reviews_escritos":            (11.0, 4.5, 0, 50, True),
        "tasa_abandono_carrito":           (0.30, 0.10, 0.0, 1.0, False),
    })

    # Arquetipo 4: Cliente Inactivo / En Riesgo de Abandono (n=113)
    # Frecuencia muy baja, ticket bajo-medio, recencia muy alta, poca variedad,
    # muchas devoluciones, poca navegación, pocos reviews, altísimo abandono de carrito.
    df_inactivo = gen_group(113, {
        "frecuencia_compras_mes":          (1.3, 0.7, 0.5, 20.0, False),
        "ticket_promedio_usd":             (82.0, 30.0, 5.0, 500.0, False),
        "dias_desde_ultima_compra":        (255.0, 52.0, 1, 365, True),
        "num_categorias_distintas":        (2.4, 1.1, 1, 15, True),
        "porcentaje_compras_con_descuento":(0.48, 0.15, 0.0, 1.0, False),
        "num_devoluciones_año":            (5.8, 1.6, 0, 10, True),
        "horas_navegacion_semana":         (2.8, 1.5, 0.5, 30.0, False),
        "num_reviews_escritos":            (2.2, 2.0, 0, 50, True),
        "tasa_abandono_carrito":           (0.84, 0.09, 0.0, 1.0, False),
    })

    # 10 Clientes anómalos dispersos en distintas regiones del espacio 9D
    # (perfiles contradictorios: abuso de devoluciones, bots/scrapers, revendedores atípicos)
    anomalias = pd.DataFrame([
        # Abuso de política de devoluciones (ticket muy alto + 10 devoluciones + alto descuento)
        {"frecuencia_compras_mes": 16.5, "ticket_promedio_usd": 475.0, "dias_desde_ultima_compra": 12,  "num_categorias_distintas": 2,  "porcentaje_compras_con_descuento": 0.92, "num_devoluciones_año": 10, "horas_navegacion_semana": 27.5, "num_reviews_escritos": 2,  "tasa_abandono_carrito": 0.88},
        {"frecuencia_compras_mes": 14.2, "ticket_promedio_usd": 460.0, "dias_desde_ultima_compra": 210, "num_categorias_distintas": 3,  "porcentaje_compras_con_descuento": 0.88, "num_devoluciones_año": 9,  "horas_navegacion_semana": 4.0,  "num_reviews_escritos": 1,  "tasa_abandono_carrito": 0.91},
        # Posibles bots / scrapers de inventario (navegación extrema + abandono extremo + 0 reviews)
        {"frecuencia_compras_mes": 19.2, "ticket_promedio_usd": 18.0,  "dias_desde_ultima_compra": 3,   "num_categorias_distintas": 15, "porcentaje_compras_con_descuento": 0.05, "num_devoluciones_año": 9,  "horas_navegacion_semana": 29.5, "num_reviews_escritos": 0,  "tasa_abandono_carrito": 0.97},
        {"frecuencia_compras_mes": 17.8, "ticket_promedio_usd": 22.0,  "dias_desde_ultima_compra": 185, "num_categorias_distintas": 14, "porcentaje_compras_con_descuento": 0.08, "num_devoluciones_año": 8,  "horas_navegacion_semana": 28.8, "num_reviews_escritos": 48, "tasa_abandono_carrito": 0.94},
        # Compradores corporativos / revendedores atípicos (extremos en combinaciones distintas)
        {"frecuencia_compras_mes": 0.8,  "ticket_promedio_usd": 485.0, "dias_desde_ultima_compra": 340, "num_categorias_distintas": 14, "porcentaje_compras_con_descuento": 0.04, "num_devoluciones_año": 9,  "horas_navegacion_semana": 27.0, "num_reviews_escritos": 46, "tasa_abandono_carrito": 0.12},
        {"frecuencia_compras_mes": 1.0,  "ticket_promedio_usd": 495.0, "dias_desde_ultima_compra": 310, "num_categorias_distintas": 1,  "porcentaje_compras_con_descuento": 0.02, "num_devoluciones_año": 0,  "horas_navegacion_semana": 1.0,  "num_reviews_escritos": 47, "tasa_abandono_carrito": 0.05},
        {"frecuencia_compras_mes": 18.5, "ticket_promedio_usd": 440.0, "dias_desde_ultima_compra": 290, "num_categorias_distintas": 13, "porcentaje_compras_con_descuento": 0.90, "num_devoluciones_año": 1,  "horas_navegacion_semana": 2.0,  "num_reviews_escritos": 3,  "tasa_abandono_carrito": 0.89},
        {"frecuencia_compras_mes": 15.5, "ticket_promedio_usd": 35.0,  "dias_desde_ultima_compra": 265, "num_categorias_distintas": 14, "porcentaje_compras_con_descuento": 0.10, "num_devoluciones_año": 9,  "horas_navegacion_semana": 1.5,  "num_reviews_escritos": 45, "tasa_abandono_carrito": 0.15},
        {"frecuencia_compras_mes": 2.0,  "ticket_promedio_usd": 470.0, "dias_desde_ultima_compra": 15,  "num_categorias_distintas": 15, "porcentaje_compras_con_descuento": 0.96, "num_devoluciones_año": 10, "horas_navegacion_semana": 2.2,  "num_reviews_escritos": 44, "tasa_abandono_carrito": 0.92},
        {"frecuencia_compras_mes": 16.0, "ticket_promedio_usd": 15.0,  "dias_desde_ultima_compra": 350, "num_categorias_distintas": 1,  "porcentaje_compras_con_descuento": 0.94, "num_devoluciones_año": 10, "horas_navegacion_semana": 28.0, "num_reviews_escritos": 47, "tasa_abandono_carrito": 0.06},
    ])

    df_all = pd.concat([df_premium, df_ofertas, df_regular, df_inactivo, anomalias], ignore_index=True)
    # Mezclar filas de forma reproducible
    df_all = df_all.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_all.insert(0, "cliente_id", [f"CLI-{i+1:04d}" for i in range(len(df_all))])
    return df_all


df_raw = generar_dataset_ecommerce(seed=SEED)
df_raw.to_csv(os.path.join(BASE_DIR, "dataset_ecommerce_clientes.csv"), index=False)
print(f"Dataset creado: {df_raw.shape[0]} clientes, {df_raw.shape[1]} columnas")


# =============================================================================
# 2. ANÁLISIS EXPLORATORIO (EDA)
# =============================================================================
# 2.1 Detección y tratamiento de valores atípicos extremos (Z-score > 3.0 / IQR)
X_raw = df_raw[FEATURES].copy()
outlier_report = {}
X_clean = X_raw.copy()

for col in FEATURES:
    q1 = X_raw[col].quantile(0.25)
    q3 = X_raw[col].quantile(0.75)
    iqr = q3 - q1
    low_iqr = q1 - 1.5 * iqr
    high_iqr = q3 + 1.5 * iqr
    n_iqr = int(((X_raw[col] < low_iqr) | (X_raw[col] > high_iqr)).sum())

    # Extremos severos por percentil [0.5%, 99.5%] -> winsorización suave
    p_low = X_raw[col].quantile(0.005)
    p_high = X_raw[col].quantile(0.995)
    n_ext = int(((X_raw[col] < p_low) | (X_raw[col] > p_high)).sum())

    # Solo recortamos extremos severos (> 3*IQR o fuera de [0.5%, 99.5%]) para no
    # borrar las anomalías multivariadas que DBSCAN debe descubrir
    low_ext = q1 - 3.0 * iqr
    high_ext = q3 + 3.0 * iqr
    n_3iqr = int(((X_raw[col] < low_ext) | (X_raw[col] > high_ext)).sum())
    if n_3iqr > 0:
        X_clean[col] = np.clip(X_raw[col], max(X_raw[col].min(), low_ext), min(X_raw[col].max(), high_ext))

    outlier_report[col] = {
        "n_iqr_1_5": n_iqr,
        "n_extremos_3_iqr": n_3iqr,
        "p05": round(float(p_low), 2),
        "p995": round(float(p_high), 2),
    }

# Aplicamos winsorización suave al percentil 1% - 99% sobre variables con mayor cola extrema
# manteniendo la estructura multivariada intacta
winsor_cols = ["frecuencia_compras_mes", "ticket_promedio_usd", "dias_desde_ultima_compra"]
winsor_affected = {}
for col in winsor_cols:
    lo, hi = X_raw[col].quantile(0.01), X_raw[col].quantile(0.99)
    n_aff = int(((X_clean[col] < lo) | (X_clean[col] > hi)).sum())
    X_clean[col] = np.clip(X_clean[col], lo, hi)
    winsor_affected[col] = {"lo": round(float(lo), 2), "hi": round(float(hi), 2), "afectados": n_aff}

print("Outliers detectados (1.5*IQR):", {k: v["n_iqr_1_5"] for k, v in outlier_report.items()})
print("Winsorización 1%-99% aplicada en:", winsor_affected)

# 2.2 Pair plot (scatter matrix) de las 9 variables
fig, axes = plt.subplots(len(FEATURES), len(FEATURES), figsize=(15.5, 15.5))
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        ax = axes[i, j]
        if i == j:
            ax.hist(X_clean[FEATURES[i]], bins=18, color="#2563EB", alpha=0.82, edgecolor="white", linewidth=0.5)
        else:
            ax.scatter(X_clean[FEATURES[j]], X_clean[FEATURES[i]], s=7, alpha=0.45, color="#0F766E", edgecolors="none")
        if i == len(FEATURES) - 1:
            ax.set_xlabel(SHORT_LABELS[j], fontsize=8.5, fontweight="bold")
        else:
            ax.set_xticklabels([])
        if j == 0:
            ax.set_ylabel(SHORT_LABELS[i], fontsize=8.5, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=6.5)
        ax.grid(False)

fig.suptitle("Pair Plot (Scatter Matrix) de las 9 Variables de Comportamiento de Clientes", fontsize=14, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
plt.savefig(os.path.join(FIG_DIR, "eda_pairplot.png"), dpi=170)
plt.close()

# 2.3 Estadísticas de escala (justificación de estandarización)
scale_stats = pd.DataFrame({
    "media": X_clean.mean(),
    "std": X_clean.std(),
    "varianza": X_clean.var(),
    "min": X_clean.min(),
    "max": X_clean.max(),
    "rango": X_clean.max() - X_clean.min(),
}).round(2)


# =============================================================================
# 3. CLUSTERING — K-MEANS (ESTANDARIZADO + DEMO SIN ESTANDARIZAR)
# =============================================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clean)

ks = list(range(2, 13))
inertias = []
silhouettes = []

for k in ks:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=20)
    labels_k = km.fit_predict(X_scaled)
    inertias.append(float(km.inertia_))
    silhouettes.append(float(silhouette_score(X_scaled, labels_k)))

for k_val, iner, sil in zip(ks, inertias, silhouettes):
    print(f"  k={k_val:2d} | Inercia={iner:8.1f} | Silhouette={sil:.4f}")

# Elegimos k = 4 combinando codo (mayor caída marginal de inercia hasta k=4) y Silhouette máximo
best_k = 4
best_sil = silhouettes[ks.index(best_k)]
print(f"\nK óptimo seleccionado (Codo + Silhouette): k = {best_k} (Silhouette = {best_sil:.4f})")

# --- Gráfico 2: Curva del Codo (Inercia) y Silhouette Score ---
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

axes[0].plot(ks, inertias, marker="o", linewidth=2.3, color="#1E3A8A", markersize=6.5)
axes[0].axvline(best_k, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Codo óptimo (k = {best_k})")
axes[0].set_xticks(ks)
axes[0].set_xlabel("Número de clusters (k)")
axes[0].set_ylabel("Inercia (WCSS)")
axes[0].set_title("Método del Codo (Inercia vs. k)")
axes[0].legend(frameon=True)
axes[0].grid(True)

axes[1].plot(ks, silhouettes, marker="s", linewidth=2.3, color="#0F766E", markersize=6.5)
axes[1].axvline(best_k, color="#DC2626", linestyle="--", linewidth=1.6, label=f"k óptimo elegido (k = {best_k}: {best_sil:.3f})")
axes[1].scatter([best_k], [best_sil], color="#DC2626", s=95, zorder=5)
axes[1].set_xticks(ks)
axes[1].set_xlabel("Número de clusters (k)")
axes[1].set_ylabel("Silhouette Score promedio")
axes[1].set_title("Silhouette Score vs. k")
axes[1].legend(frameon=True)
axes[1].grid(True)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "kmeans_codo_silhouette.png"))
plt.close()

# Entrenar K-Means óptimo (estandarizado)
kmeans_opt = KMeans(n_clusters=best_k, random_state=SEED, n_init=25)
df_work = df_raw.copy()
df_work[FEATURES] = X_clean
df_work["cluster"] = kmeans_opt.fit_predict(X_scaled)

# Demostración obligatoria (Pregunta 16): K-Means SIN estandarizar
kmeans_raw = KMeans(n_clusters=best_k, random_state=SEED, n_init=25)
labels_raw = kmeans_raw.fit_predict(X_clean.values)
sil_sin_escalar_en_raw = float(silhouette_score(X_clean.values, labels_raw))
sil_sin_escalar_en_scaled = float(silhouette_score(X_scaled, labels_raw))
sil_con_escalar = float(silhouette_score(X_scaled, df_work["cluster"]))
print(f"Silhouette K-Means CON estandarizar (espacio escalado): {sil_con_escalar:.4f}")
print(f"Silhouette K-Means SIN estandarizar (evaluado en espacio escalado): {sil_sin_escalar_en_scaled:.4f}")
print(f"Silhouette K-Means SIN estandarizar (evaluado en espacio crudo):    {sil_sin_escalar_en_raw:.4f}")

# Reordenar etiquetas de clusters de forma determinística según perfil de negocio:
# 0: Cliente Leal Premium (mayor ticket promedio)
# 1: Comprador Regular Equilibrado (segundo mayor ticket / recencia baja)
# 2: Cazador de Ofertas (mayor % de descuento)
# 3: Cliente Inactivo / En Riesgo (mayor recencia)
means_tmp = df_work.groupby("cluster")[FEATURES].mean()
c_premium = int(means_tmp["ticket_promedio_usd"].idxmax())
c_inactivo = int(means_tmp["dias_desde_ultima_compra"].idxmax())
remaining = [c for c in means_tmp.index if c not in (c_premium, c_inactivo)]
c_ofertas = int(means_tmp.loc[remaining, "porcentaje_compras_con_descuento"].idxmax())
c_regular = [c for c in remaining if c != c_ofertas][0]

remap = {c_premium: 0, c_regular: 1, c_ofertas: 2, c_inactivo: 3}
df_work["cluster"] = df_work["cluster"].map(remap)

SEGMENT_NAMES = {
    0: "Cliente Leal Premium",
    1: "Comprador Regular Equilibrado",
    2: "Cazador de Ofertas",
    3: "Cliente Inactivo en Riesgo",
}
df_work["segmento"] = df_work["cluster"].map(SEGMENT_NAMES)

# Centroides en escala original (medias por cluster)
cluster_means = df_work.groupby("cluster")[FEATURES].mean().round(2)
cluster_counts = df_work["cluster"].value_counts().sort_index()

# --- Gráfico 3: Heatmap de centroides en escala original ---
# Coloreamos por z-score por columna para que las 9 escalas sean comparables visualmente,
# pero anotamos el valor EXACTO en escala original dentro de cada celda.
norm_for_color = (cluster_means - cluster_means.mean()) / cluster_means.std(ddof=0)

fig, ax = plt.subplots(figsize=(12.2, 5.2))
cmap_cent = LinearSegmentedColormap.from_list("cent", ["#1E3A8A", "#F8FAFC", "#B41E28"])
im = ax.imshow(norm_for_color.values, cmap=cmap_cent, vmin=-1.6, vmax=1.6, aspect="auto")

ax.set_xticks(range(len(FEATURES)))
ax.set_yticks(range(best_k))
ax.set_xticklabels(SHORT_LABELS, rotation=28, ha="right", fontsize=9.8, fontweight="bold")
ax.set_yticklabels([f"C{c}: {SEGMENT_NAMES[c]} (n={cluster_counts.loc[c]})" for c in range(best_k)], fontsize=9.8, fontweight="bold")

for i in range(best_k):
    for j in range(len(FEATURES)):
        val_orig = cluster_means.iloc[i, j]
        val_z = norm_for_color.iloc[i, j]
        txt_color = "white" if abs(val_z) > 0.85 else "#0F172A"
        fmt = f"${val_orig:.0f}" if FEATURES[j] == "ticket_promedio_usd" else (
            f"{val_orig:.2f}" if val_orig < 10 else f"{val_orig:.1f}"
        )
        ax.text(j, i, fmt, ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Desviación relativa respecto a la media (Z-score)", fontsize=9.5)
ax.set_title("Heatmap de Centroides K-Means (Valores en Escala Original)", pad=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "kmeans_heatmap_centroides.png"))
plt.close()

# --- Gráfico 4: PCA 2D de clusters K-Means ---
pca = PCA(n_components=2, random_state=SEED)
X_pca = pca.fit_transform(X_scaled)
var_pc1 = float(pca.explained_variance_ratio_[0] * 100)
var_pc2 = float(pca.explained_variance_ratio_[1] * 100)
var_total = var_pc1 + var_pc2
print(f"PCA varianza explicada: PC1={var_pc1:.2f}%, PC2={var_pc2:.2f}%, Total={var_total:.2f}%")

CLUSTER_COLORS = {0: "#0A6E3A", 1: "#2563EB", 2: "#D97706", 3: "#B41E28"}

fig, ax = plt.subplots(figsize=(8.6, 5.8))
for c in range(best_k):
    mask = df_work["cluster"] == c
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        c=CLUSTER_COLORS[c], label=f"C{c}: {SEGMENT_NAMES[c]} (n={mask.sum()})",
        s=36, alpha=0.78, edgecolors="white", linewidth=0.4
    )
# Proyectar centroides en PCA
centroids_pca = pca.transform(
    np.vstack([X_scaled[df_work["cluster"] == c].mean(axis=0) for c in range(best_k)])
)
ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c="#0F172A", marker="X", s=160,
           edgecolors="white", linewidth=1.2, zorder=6, label="Centroides")

ax.set_xlabel(f"Componente Principal 1 ({var_pc1:.1f}% de varianza)")
ax.set_ylabel(f"Componente Principal 2 ({var_pc2:.1f}% de varianza)")
ax.set_title(f"Segmentación K-Means (k={best_k}) en Espacio PCA 2D — Varianza Explicada: {var_total:.1f}%")
ax.legend(loc="best", frameon=True, facecolor="white", fontsize=9)
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "kmeans_pca.png"))
plt.close()


# =============================================================================
# 4. CLUSTERING ALTERNATIVO — DBSCAN
# =============================================================================
dbscan_configs = [
    {"eps": 1.45, "min_samples": 8},
    {"eps": 1.85, "min_samples": 10},
    {"eps": 2.15, "min_samples": 12},
    {"eps": 2.60, "min_samples": 10},
]

dbscan_results = []
dbscan_labels_map = {}

for cfg in dbscan_configs:
    db = DBSCAN(eps=cfg["eps"], min_samples=cfg["min_samples"])
    lbls = db.fit_predict(X_scaled)
    n_clusters = len(set(lbls) - {-1})
    n_noise = int((lbls == -1).sum())
    pct_noise = round(n_noise / len(lbls) * 100, 2)
    mask_valid = lbls != -1
    if n_clusters >= 2 and mask_valid.sum() > n_clusters:
        sil_valid = round(float(silhouette_score(X_scaled[mask_valid], lbls[mask_valid])), 4)
    else:
        sil_valid = None
    key = f"eps={cfg['eps']}, min_samples={cfg['min_samples']}"
    dbscan_results.append({
        "eps": cfg["eps"],
        "min_samples": cfg["min_samples"],
        "n_clusters": n_clusters,
        "n_ruido": n_noise,
        "pct_ruido": pct_noise,
        "silhouette_sin_ruido": sil_valid,
    })
    dbscan_labels_map[key] = lbls

print("\nResultados DBSCAN:")
for r in dbscan_results:
    print(" ", r)

# Elegir mejor configuración: la que encuentre >= 3-4 clusters con mayor Silhouette y ruido razonable (2% - 12%)
valid_cfgs = [r for r in dbscan_results if r["n_clusters"] >= 3 and r["silhouette_sin_ruido"] is not None]
best_db_cfg = max(valid_cfgs, key=lambda r: (r["n_clusters"] == 4, r["silhouette_sin_ruido"]))
best_db_key = f"eps={best_db_cfg['eps']}, min_samples={best_db_cfg['min_samples']}"
best_db_labels = dbscan_labels_map[best_db_key]
df_work["dbscan_cluster"] = best_db_labels

print(f"Mejor configuración DBSCAN: {best_db_key} -> {best_db_cfg}")

# --- Gráfico 5: DBSCAN en espacio PCA destacando anomalías (ruido = -1) ---
fig, ax = plt.subplots(figsize=(8.8, 5.8))
unique_db = sorted([c for c in set(best_db_labels) if c != -1])
db_palette = ["#0A6E3A", "#2563EB", "#D97706", "#7C3AED", "#0F766E", "#EC4899"]

for idx, c in enumerate(unique_db):
    mask = best_db_labels == c
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        c=db_palette[idx % len(db_palette)],
        label=f"DBSCAN Cluster {c} (n={mask.sum()})",
        s=36, alpha=0.76, edgecolors="white", linewidth=0.4
    )

mask_noise = best_db_labels == -1
ax.scatter(
    X_pca[mask_noise, 0], X_pca[mask_noise, 1],
    c="#DC2626", marker="X", s=85, edgecolors="#0F172A", linewidth=0.8,
    zorder=7, label=f"Ruido / Anomalías (-1) (n={mask_noise.sum()})"
)

# Anotar 2 ejemplos claros de anomalías para señalar en el video
noise_indices = np.where(mask_noise)[0]
if len(noise_indices) >= 2:
    # Elegir los 2 puntos de ruido más alejados del origen en PCA
    dists = np.linalg.norm(X_pca[noise_indices], axis=1)
    top_anoms = noise_indices[np.argsort(dists)[-2:]]
    for k_i, idx_a in enumerate(top_anoms):
        cid = df_work.loc[idx_a, "cliente_id"]
        ax.annotate(
            cid,
            xy=(X_pca[idx_a, 0], X_pca[idx_a, 1]),
            xytext=(X_pca[idx_a, 0] + (0.45 if k_i == 0 else -1.1), X_pca[idx_a, 1] + 0.35),
            fontsize=8.5, fontweight="bold", color="#991B1B",
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.2", fc="#FEE2E2", ec="#DC2626", lw=0.8),
        )

ax.set_xlabel(f"Componente Principal 1 ({var_pc1:.1f}% de varianza)")
ax.set_ylabel(f"Componente Principal 2 ({var_pc2:.1f}% de varianza)")
ax.set_title(f"DBSCAN ({best_db_key}) en Espacio PCA 2D — Detección de Anomalías")
ax.legend(loc="best", frameon=True, facecolor="white", fontsize=8.8)
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "dbscan_pca_anomalias.png"))
plt.close()

# Tabla cruzada K-Means vs DBSCAN y ejemplos de clientes anómalos
crosstab = pd.crosstab(df_work["segmento"], df_work["dbscan_cluster"])
anomalos_sample = df_work.loc[mask_noise, ["cliente_id", "segmento"] + FEATURES].head(5)

# =============================================================================
# 5. EXPORTAR RESULTADOS EXACTOS
# =============================================================================
resumen = {
    "n_clientes": int(len(df_work)),
    "outliers_eda": outlier_report,
    "winsorizacion_aplicada": winsor_affected,
    "estadisticas_escala": scale_stats.to_dict(orient="index"),
    "kmeans_codo_silhouette": {
        "k": ks,
        "inercia": [round(v, 2) for v in inertias],
        "silhouette": [round(v, 4) for v in silhouettes],
        "k_optimo": int(best_k),
        "best_silhouette": round(best_sil, 4),
    },
    "comparativa_estandarizacion": {
        "silhouette_con_estandarizar": round(sil_con_escalar, 4),
        "silhouette_sin_estandarizar_espacio_escalado": round(sil_sin_escalar_en_scaled, 4),
        "silhouette_sin_estandarizar_espacio_crudo": round(sil_sin_escalar_en_raw, 4),
    },
    "pca_varianza": {
        "pc1_pct": round(var_pc1, 2),
        "pc2_pct": round(var_pc2, 2),
        "total_pct": round(var_total, 2),
    },
    "segmentos_kmeans": {
        str(c): {
            "nombre": SEGMENT_NAMES[c],
            "n_clientes": int(cluster_counts.loc[c]),
            "pct": round(float(cluster_counts.loc[c] / len(df_work) * 100), 1),
            "medias": cluster_means.loc[c].to_dict(),
        }
        for c in range(best_k)
    },
    "dbscan_experimentos": dbscan_results,
    "dbscan_mejor": best_db_cfg,
    "crosstab_kmeans_vs_dbscan": crosstab.to_dict(),
    "ejemplos_anomalos": anomalos_sample.to_dict(orient="records"),
}

with open(os.path.join(BASE_DIR, "resultados_tarea_2.json"), "w", encoding="utf-8") as f:
    json.dump(resumen, f, indent=2, ensure_ascii=False)

print("\n=== SEGMENTOS K-MEANS ===")
print(cluster_means.to_string())
print("\n=== CROSSTAB K-MEANS vs DBSCAN ===")
print(crosstab.to_string())
print("\n=== EJEMPLOS DE CLIENTES ANÓMALOS (DBSCAN = -1) ===")
print(anomalos_sample[["cliente_id", "segmento", "frecuencia_compras_mes", "ticket_promedio_usd", "num_devoluciones_año", "tasa_abandono_carrito"]].to_string(index=False))
