"""
Tarea Complementaria 1 — Aprendizaje Supervisado
Predicción de rotación de empleados (renuncia en los próximos 6 meses)
Autor: Carlos · Ingeniería de Software (7mo Semestre)

Este script:
1. Genera un dataset sintético coherente de 500 empleados con lógica de negocio realista.
2. Ejecuta el Análisis Exploratorio de Datos (EDA) y guarda gráficos de alta resolución.
3. Entrena y evalúa 3 algoritmos: Regresión Logística, Random Forest y Gradient Boosting.
4. Aplica Stratified K-Fold CV (k=5) y GridSearchCV al mejor modelo.
5. Exporta resultados numéricos exactos (JSON) y el dataset (CSV) para trazabilidad total.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# =============================================================================
# Configuración general y estilo visual
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figuras")
os.makedirs(FIG_DIR, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})

COLORS = {
    "primary": "#1E3A8A",     # Azul profundo
    "secondary": "#0F766E",   # Teal
    "accent": "#D97706",      # Ámbar
    "danger": "#DC2626",      # Rojo renuncia
    "safe": "#2563EB",        # Azul permanencia
    "purple": "#7C3AED",
    "slate": "#475569",
}


# =============================================================================
# 1. CREACIÓN DEL DATASET COHERENTE (500 REGISTROS)
# =============================================================================
def generar_dataset_rrhh(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Genera un dataset realista de RRHH con relaciones causales documentadas:
      - Coherencia demográfica: años_en_empresa <= edad - 21 (acotado en [0, 20]).
      - Coherencia salarial: depende de antigüedad, desempeño, ascenso y nivel de puesto.
      - Satisfacción laboral: influida por carga de horas extra, salario relativo,
        distancia casa-trabajo y reconocimiento (ascenso/capacitaciones).
      - Renuncia (target): función logística no lineal con interacciones
        (burnout = baja satisfacción * altas horas extra; fuga de talento =
        alto desempeño sin ascenso ni salario acorde; sobrecarga de proyectos)
        + ruido estocástico realista.
    """
    g = np.random.default_rng(seed)

    # 1. Edad (22 a 60) con distribución realista concentrada entre 25 y 48
    edad = np.clip(np.round(g.normal(35.5, 8.5, size=n)), 22, 60).astype(int)

    # 2. Años en la empresa (0 a 20), coherente con la edad laboral (inicio >= 21)
    max_antiguedad = np.minimum(20, np.maximum(0, edad - 21))
    prop_antiguedad = g.beta(1.8, 3.2, size=n)
    años_en_empresa = np.round(prop_antiguedad * max_antiguedad).astype(int)

    # 3. Evaluación de desempeño (0.0 a 1.0), media ~0.72
    ultima_evaluacion_desempeño = np.round(
        np.clip(g.beta(5.2, 2.1, size=n), 0.15, 1.0), 2
    )

    # 4. Capacitaciones recibidas al año (0 a 5)
    capacitaciones_recibidas = np.clip(g.poisson(2.1, size=n), 0, 5).astype(int)

    # 5. Ascenso en los últimos 2 años (más probable con mayor desempeño y antigüedad >= 2)
    logit_ascenso = (
        -2.7
        + 2.4 * ultima_evaluacion_desempeño
        + 0.08 * años_en_empresa
        + 0.18 * capacitaciones_recibidas
    )
    prob_ascenso = 1.0 / (1.0 + np.exp(-logit_ascenso))
    prob_ascenso = np.where(años_en_empresa < 1, prob_ascenso * 0.15, prob_ascenso)
    tiene_ascenso_ultimos_2_años = (g.random(n) < prob_ascenso).astype(int)

    # 6. Horas extra semanales (0 a 20) y número de proyectos al año (1 a 10)
    num_proyectos_año = np.clip(
        np.round(g.normal(4.8, 2.1, size=n)), 1, 10
    ).astype(int)
    horas_extra_base = 1.2 * num_proyectos_año + g.normal(1.5, 3.8, size=n)
    horas_extra_semana = np.clip(np.round(horas_extra_base), 0, 20).astype(int)

    # 7. Distancia casa-trabajo en km (1 a 80), sesgada hacia distancias cortas/medias
    distancia_casa_trabajo_km = np.clip(
        np.round(g.gamma(shape=2.2, scale=11.0, size=n)), 1, 80
    ).astype(int)

    # 8. Salario mensual (USD), coherente con experiencia, desempeño, ascenso y banda salarial
    # Bandas implícitas: Junior (~1200-2200), Semi-Senior (~2200-3800), Senior/Líder (~3800-7200)
    salario_base = (
        1350
        + 165 * años_en_empresa
        + 35 * np.maximum(0, edad - 22)
        + 950 * ultima_evaluacion_desempeño
        + 680 * tiene_ascenso_ultimos_2_años
        + 90 * num_proyectos_año
        + g.normal(0, 480, size=n)
    )
    salario_mensual = np.round(np.clip(salario_base, 950, 8500), 2)

    # Salario esperado según antigüedad y desempeño (para detectar brecha salarial)
    salario_esperado = 1400 + 170 * años_en_empresa + 950 * ultima_evaluacion_desempeño
    brecha_salarial = (salario_esperado - salario_mensual) / 1000.0  # positivo = mal pagado

    # 9. Satisfacción laboral (1 a 5): afectada por burnout, brecha salarial, distancia y ascenso
    sat_continua = (
        3.65
        - 0.085 * horas_extra_semana
        - 0.012 * distancia_casa_trabajo_km
        - 0.45 * brecha_salarial
        + 0.55 * tiene_ascenso_ultimos_2_años
        + 0.12 * capacitaciones_recibidas
        - 0.12 * np.maximum(0, num_proyectos_año - 6)
        + g.normal(0, 0.72, size=n)
    )
    satisfaccion_laboral = np.clip(np.round(sat_continua), 1, 5).astype(int)

    # 10. Variable objetivo: renuncia (0 o 1) con interacciones NO LINEALES realistas
    # Reglas clave de negocio:
    #   R1 (Burnout severo): satisfaccion_laboral <= 2 Y horas_extra >= 10 -> riesgo muy alto
    #   R2 (Fuga de talento): alto desempeño (>= 0.75), sin ascenso y salario < 3800
    #   R3 (Curva en U de carga): subutilización (1-2 proyectos) O sobrecarga (>= 8 proyectos)
    #   R4 (Brecha salarial): salario mensual bajo (< 2800) o desalineado con antigüedad
    #   R5 (Desgaste logístico): distancia > 40 km combinada con horas extra
    #   R6 (Factores protectores): ascenso reciente, capacitaciones y alta satisfacción (>= 4)
    burnout = ((satisfaccion_laboral <= 2) & (horas_extra_semana >= 9)).astype(float)
    fuga_talento = (
        (ultima_evaluacion_desempeño >= 0.75)
        & (tiene_ascenso_ultimos_2_años == 0)
        & (salario_mensual < 3900)
    ).astype(float)
    carga_extrema = ((num_proyectos_año <= 2) | (num_proyectos_año >= 8)).astype(float)
    desgaste_commute = ((distancia_casa_trabajo_km >= 35) & (horas_extra_semana >= 8)).astype(float)
    estabilidad_alta = ((satisfaccion_laboral >= 4) & (salario_mensual >= 3800)).astype(float)

    logit_renuncia = (
        -1.35
        - 0.85 * (satisfaccion_laboral - 3.0)
        + 0.12 * (horas_extra_semana - 7.0)
        - 0.00055 * (salario_mensual - 3500.0)
        + 0.014 * (distancia_casa_trabajo_km - 25.0)
        - 0.07 * (años_en_empresa - 4.0)
        - 0.20 * (capacitaciones_recibidas - 2.0)
        - 0.85 * tiene_ascenso_ultimos_2_años
        + 2.35 * burnout
        + 1.85 * fuga_talento
        + 1.55 * carga_extrema
        + 1.15 * desgaste_commute
        - 1.25 * estabilidad_alta
        + g.normal(0, 0.45, size=n)  # Ruido realista (factores no observables)
    )
    prob_renuncia = 1.0 / (1.0 + np.exp(-logit_renuncia))
    renuncia = (g.random(n) < prob_renuncia).astype(int)

    df = pd.DataFrame({
        "edad": edad,
        "años_en_empresa": años_en_empresa,
        "salario_mensual": salario_mensual,
        "horas_extra_semana": horas_extra_semana,
        "satisfaccion_laboral": satisfaccion_laboral,
        "num_proyectos_año": num_proyectos_año,
        "distancia_casa_trabajo_km": distancia_casa_trabajo_km,
        "ultima_evaluacion_desempeño": ultima_evaluacion_desempeño,
        "capacitaciones_recibidas": capacitaciones_recibidas,
        "tiene_ascenso_ultimos_2_años": tiene_ascenso_ultimos_2_años,
        "renuncia": renuncia,
    })
    return df


df = generar_dataset_rrhh(n=600, seed=SEED)
csv_path = os.path.join(BASE_DIR, "dataset_rrhh_rotacion.csv")
df.to_csv(csv_path, index=False)

print(f"Dataset creado: {df.shape[0]} filas, {df.shape[1]} columnas")
print("Distribución de renuncia:")
print(df["renuncia"].value_counts(normalize=True).round(4))


# =============================================================================
# 2. ANÁLISIS EXPLORATORIO (EDA)
# =============================================================================
desc_stats = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)

# Correlaciones con la variable objetivo
corr_matrix = df.corr(numeric_only=True)
corr_target = corr_matrix["renuncia"].drop("renuncia").sort_values(key=abs, ascending=False)
top3_corr = corr_target.head(3)

# --- Gráfico 1: Heatmap de correlación ---
fig, ax = plt.subplots(figsize=(10.5, 8.2))
cmap = LinearSegmentedColormap.from_list("diverging_hr", ["#1E3A8A", "#F8FAFC", "#DC2626"])
im = ax.imshow(corr_matrix.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

labels_short = [
    "edad", "años_emp", "salario", "horas_extra", "satisfaccion",
    "proyectos", "distancia_km", "eval_desemp", "capacitaciones",
    "ascenso_2a", "renuncia"
]
ax.set_xticks(range(len(labels_short)))
ax.set_yticks(range(len(labels_short)))
ax.set_xticklabels(labels_short, rotation=40, ha="right", fontsize=9.5)
ax.set_yticklabels(labels_short, fontsize=9.5)

for i in range(len(labels_short)):
    for j in range(len(labels_short)):
        val = corr_matrix.values[i, j]
        txt_color = "white" if abs(val) > 0.52 else "#0F172A"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold" if i == 10 or j == 10 else "normal")

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("Coeficiente de correlación de Pearson (r)", fontsize=10)
ax.set_title("Matriz de Correlación entre Variables de RRHH y Renuncia", pad=14)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "eda_correlacion.png"))
plt.close()

# --- Gráfico 2: Distribución de la variable objetivo (renuncia) ---
counts = df["renuncia"].value_counts().sort_index()
pcts = (counts / len(df) * 100).round(1)

fig, ax = plt.subplots(figsize=(6.8, 4.6))
bars = ax.bar(
    ["Se quedó (0)", "Renunció (1)"],
    counts.values,
    color=[COLORS["safe"], COLORS["danger"]],
    width=0.52,
    edgecolor="#0F172A",
    linewidth=0.8,
)
for bar, c, p in zip(bars, counts.values, pcts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 8,
        f"{c} empleados\n({p:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
    )
ax.set_ylim(0, counts.max() * 1.22)
ax.set_ylabel("Número de empleados")
ax.set_title("Distribución de la Variable Objetivo: Renuncia en 6 Meses")
ax.grid(axis="y")
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "eda_distribucion_renuncia.png"))
plt.close()

# --- Gráfico 3: Boxplots de salario_mensual y satisfaccion_laboral por renuncia ---
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

for ax, col, title, ylabel in [
    (axes[0], "salario_mensual", "Salario Mensual por Estado de Renuncia", "Salario mensual (USD)"),
    (axes[1], "satisfaccion_laboral", "Satisfacción Laboral por Estado de Renuncia", "Nivel de satisfacción (1–5)"),
]:
    data_0 = df.loc[df["renuncia"] == 0, col].values
    data_1 = df.loc[df["renuncia"] == 1, col].values
    bp = ax.boxplot(
        [data_0, data_1],
        tick_labels=["Se quedó (0)", "Renunció (1)"],
        patch_artist=True,
        widths=0.48,
        medianprops=dict(color="#0F172A", linewidth=2),
        whiskerprops=dict(color="#475569", linewidth=1.2),
        capprops=dict(color="#475569", linewidth=1.2),
        flierprops=dict(marker="o", markersize=4.5, markerfacecolor="#94A3B8", alpha=0.7),
    )
    bp["boxes"][0].set_facecolor("#BFDBFE")
    bp["boxes"][1].set_facecolor("#FECACA")
    bp["boxes"][0].set_edgecolor(COLORS["safe"])
    bp["boxes"][1].set_edgecolor(COLORS["danger"])

    # Marcar medias
    ax.scatter([1, 2], [data_0.mean(), data_1.mean()], color="#0F172A", marker="D", s=45, zorder=5, label="Media")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "eda_boxplots.png"))
plt.close()


# =============================================================================
# 3. MODELADO — 3 ALGORITMOS DE CLASIFICACIÓN SUPERVISADA
# =============================================================================
X = df.drop(columns=["renuncia"])
y = df["renuncia"]

# División 80% entrenamiento, 20% prueba, random_state=42 (estratificada por desbalanceo)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

# Estandarización ajustada SOLO sobre train para evitar data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Regresión Logística": LogisticRegression(random_state=SEED, max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced"),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}

metrics_base = {}
roc_data = {}
conf_matrices = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    metrics_base[name] = {
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred)), 4),
        "Recall": round(float(recall_score(y_test, y_pred)), 4),
        "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
        "AUC-ROC": round(float(roc_auc_score(y_test, y_proba)), 4),
    }
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, metrics_base[name]["AUC-ROC"])
    conf_matrices[name] = confusion_matrix(y_test, y_pred)
    trained_models[name] = model

# --- Gráfico 4: Curva ROC comparativa de los 3 modelos en una sola figura ---
fig, ax = plt.subplots(figsize=(7.6, 5.6))
palette_roc = {
    "Regresión Logística": COLORS["safe"],
    "Random Forest": COLORS["secondary"],
    "Gradient Boosting": COLORS["danger"],
}
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, linewidth=2.4, color=palette_roc[name], label=f"{name} (AUC = {auc_val:.3f})")

ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.3, label="Clasificador aleatorio (AUC = 0.500)")
ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
ax.set_ylabel("Tasa de Verdaderos Positivos (TPR / Recall)")
ax.set_title("Comparación de Curvas ROC — Modelos Base (Conjunto de Prueba)")
ax.legend(loc="lower right", frameon=True, facecolor="white")
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "curva_roc_modelos.png"))
plt.close()

# --- Gráfico 5: Matrices de confusión de los 3 modelos ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
quad_labels = [["VN", "FP"], ["FN", "VP"]]
for ax, (name, cm) in zip(axes, conf_matrices.items()):
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(m.max() for m in conf_matrices.values()))
    ax.set_title(name, pad=10)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Se quedó (0)", "Renunció (1)"])
    ax.set_yticklabels(["Se quedó (0)", "Renunció (1)"])
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor Real")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color_txt = "white" if val > cm.max() * 0.55 else "#0F172A"
            ax.text(j, i, f"{quad_labels[i][j]}\n{val}", ha="center", va="center",
                    color=color_txt, fontsize=11.5, fontweight="bold")
fig.suptitle(f"Matrices de Confusión en el Conjunto de Prueba (n = {len(y_test)})", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "matrices_confusion.png"))
plt.close()

# --- Gráfico 6: Feature Importance (Random Forest y Gradient Boosting) ---
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
feature_names = X.columns.tolist()

fi_dict = {}
for ax, name, color in [
    (axes[0], "Random Forest", COLORS["secondary"]),
    (axes[1], "Gradient Boosting", COLORS["primary"]),
]:
    importances = trained_models[name].feature_importances_
    fi_dict[name] = {f: round(float(v), 4) for f, v in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)}
    idx = np.argsort(importances)
    ax.barh([feature_names[i] for i in idx], importances[idx], color=color, edgecolor="#0F172A", linewidth=0.6)
    for k, i in enumerate(idx):
        ax.text(importances[i] + 0.006, k, f"{importances[i]:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, max(importances) * 1.2)
    ax.set_xlabel("Importancia relativa (reducción de impureza)")
    ax.set_title(f"Feature Importance — {name}")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"))
plt.close()


# =============================================================================
# 4. OPTIMIZACIÓN CON CROSS-VALIDATION Y GRIDSEARCHCV
# =============================================================================
# Seleccionamos el mejor modelo base según F1-Score (y AUC-ROC en empate)
best_model_name = max(metrics_base.keys(), key=lambda m: (metrics_base[m]["F1-Score"], metrics_base[m]["AUC-ROC"]))
print(f"\nMejor modelo base: {best_model_name} -> {metrics_base[best_model_name]}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

if best_model_name == "Random Forest":
    base_estimator_cv = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced")),
    ])
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [4, 7, 12],
        "clf__min_samples_split": [2, 6, 12],
        "clf__min_samples_leaf": [1, 3],
    }
    search_estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=SEED, class_weight="balanced")),
    ])
elif best_model_name == "Gradient Boosting":
    base_estimator_cv = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(random_state=SEED)),
    ])
    param_grid = {
        "clf__n_estimators": [80, 150, 220],
        "clf__learning_rate": [0.03, 0.06, 0.10],
        "clf__max_depth": [2, 3, 4],
        "clf__min_samples_leaf": [3, 8, 15],
    }
    search_estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(random_state=SEED)),
    ])
else:
    base_estimator_cv = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=SEED, max_iter=1000, class_weight="balanced")),
    ])
    param_grid = {
        "clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__solver": ["lbfgs", "liblinear"],
        "clf__class_weight": ["balanced", None],
    }
    search_estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=SEED, max_iter=1000)),
    ])

# 12. k-fold CV (k=5) sobre todo el conjunto de entrenamiento (y también reportamos sobre X completo)
cv_f1_train = cross_val_score(base_estimator_cv, X_train, y_train, cv=skf, scoring="f1")
cv_f1_full = cross_val_score(base_estimator_cv, X, y, cv=skf, scoring="f1")

# 13. GridSearchCV sobre X_train con k=5
grid = GridSearchCV(
    estimator=search_estimator,
    param_grid=param_grid,
    cv=skf,
    scoring="f1",
    n_jobs=-1,
    refit=True,
)
grid.fit(X_train, y_train)

best_pipe = grid.best_estimator_
y_pred_opt = best_pipe.predict(X_test)
y_proba_opt = best_pipe.predict_proba(X_test)[:, 1]
cm_opt = confusion_matrix(y_test, y_pred_opt)

metrics_opt = {
    "Accuracy": round(float(accuracy_score(y_test, y_pred_opt)), 4),
    "Precision": round(float(precision_score(y_test, y_pred_opt)), 4),
    "Recall": round(float(recall_score(y_test, y_pred_opt)), 4),
    "F1-Score": round(float(f1_score(y_test, y_pred_opt)), 4),
    "AUC-ROC": round(float(roc_auc_score(y_test, y_proba_opt)), 4),
}

# Analizar impacto de cada hiperparámetro en los resultados de GridSearchCV
cv_res = pd.DataFrame(grid.cv_results_)
param_impact = {}
for p in param_grid.keys():
    col = f"param_{p}"
    grp = cv_res.groupby(col, dropna=False)["mean_test_score"].mean()
    param_impact[p.replace("clf__", "")] = {
        "rango_f1": round(float(grp.max() - grp.min()), 4),
        "detalle": {str(k): round(float(v), 4) for k, v in grp.items()},
    }

# --- Gráfico 7: Comparativa Base vs Optimizado (métricas + matriz de confusión del mejor) ---
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
base_vals = [metrics_base[best_model_name][m] for m in metric_names]
opt_vals = [metrics_opt[m] for m in metric_names]
x_pos = np.arange(len(metric_names))
width = 0.37

b1 = axes[0].bar(x_pos - width/2 - 0.015, base_vals, width, label=f"{best_model_name} (Base)", color="#93C5FD", edgecolor="#1E3A8A")
b2 = axes[0].bar(x_pos + width/2 + 0.015, opt_vals, width, label=f"{best_model_name} (Optimizado)", color=COLORS["primary"], edgecolor="#0F172A")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
axes[0].set_ylim(0, 1.08)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(metric_names)
axes[0].set_ylabel("Puntuación")
axes[0].set_title(f"Base vs Optimizado — {best_model_name}")
axes[0].legend(loc="lower right", frameon=True)
axes[0].grid(axis="y")
axes[0].set_axisbelow(True)

im2 = axes[1].imshow(cm_opt, cmap="Blues")
axes[1].set_title(f"Matriz de Confusión — {best_model_name} Optimizado")
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(["Se quedó (0)", "Renunció (1)"])
axes[1].set_yticklabels(["Se quedó (0)", "Renunció (1)"])
axes[1].set_xlabel("Predicción")
axes[1].set_ylabel("Valor Real")
for i in range(2):
    for j in range(2):
        val = cm_opt[i, j]
        color_txt = "white" if val > cm_opt.max() * 0.55 else "#0F172A"
        axes[1].text(j, i, f"{quad_labels[i][j]}\n{val}", ha="center", va="center",
                     color=color_txt, fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "comparativa_optimizacion.png"))
plt.close()


# =============================================================================
# 5. EXPORTAR RESUMEN DE RESULTADOS EXACTOS
# =============================================================================
resumen = {
    "n_registros": int(len(df)),
    "distribucion_clases": {
        "se_quedo_0": int(counts.loc[0]),
        "renuncio_1": int(counts.loc[1]),
        "pct_0": float(pcts.loc[0]),
        "pct_1": float(pcts.loc[1]),
    },
    "estadisticas_descriptivas": desc_stats.to_dict(orient="index"),
    "top3_correlaciones_renuncia": {k: round(float(v), 4) for k, v in top3_corr.items()},
    "todas_correlaciones_renuncia": {k: round(float(v), 4) for k, v in corr_target.items()},
    "boxplots_medias": {
        "salario_se_quedo": round(float(df.loc[df["renuncia"] == 0, "salario_mensual"].mean()), 2),
        "salario_renuncio": round(float(df.loc[df["renuncia"] == 1, "salario_mensual"].mean()), 2),
        "salario_mediana_0": round(float(df.loc[df["renuncia"] == 0, "salario_mensual"].median()), 2),
        "salario_mediana_1": round(float(df.loc[df["renuncia"] == 1, "salario_mensual"].median()), 2),
        "satisfaccion_se_quedo": round(float(df.loc[df["renuncia"] == 0, "satisfaccion_laboral"].mean()), 2),
        "satisfaccion_renuncio": round(float(df.loc[df["renuncia"] == 1, "satisfaccion_laboral"].mean()), 2),
    },
    "metricas_modelos_base": metrics_base,
    "matrices_confusion_base": {k: v.tolist() for k, v in conf_matrices.items()},
    "feature_importance": fi_dict,
    "mejor_modelo_base": best_model_name,
    "cv_5fold_train_f1": {
        "scores": [round(float(s), 4) for s in cv_f1_train],
        "mean": round(float(cv_f1_train.mean()), 4),
        "std": round(float(cv_f1_train.std()), 4),
    },
    "cv_5fold_full_f1": {
        "scores": [round(float(s), 4) for s in cv_f1_full],
        "mean": round(float(cv_f1_full.mean()), 4),
        "std": round(float(cv_f1_full.std()), 4),
    },
    "grid_search": {
        "param_grid": {k.replace("clf__", ""): v for k, v in param_grid.items()},
        "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
        "best_cv_f1": round(float(grid.best_score_), 4),
        "param_impact": param_impact,
    },
    "metricas_modelo_optimizado": metrics_opt,
    "matriz_confusion_optimizado": cm_opt.tolist(),
}

json_path = os.path.join(BASE_DIR, "resultados_tarea_1.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(resumen, f, indent=2, ensure_ascii=False)

print("\n=== RESUMEN FINAL ===")
print("Top 3 correlaciones con renuncia:", resumen["top3_correlaciones_renuncia"])
print("Métricas base:")
for m, vals in metrics_base.items():
    print(f"  {m:22s}: {vals}")
print(f"CV 5-fold (train) F1: {resumen['cv_5fold_train_f1']['mean']:.4f} ± {resumen['cv_5fold_train_f1']['std']:.4f}")
print(f"CV 5-fold (full)  F1: {resumen['cv_5fold_full_f1']['mean']:.4f} ± {resumen['cv_5fold_full_f1']['std']:.4f}")
print("Mejores hiperparámetros:", resumen["grid_search"]["best_params"])
print("Mejor CV F1 (GridSearch):", resumen["grid_search"]["best_cv_f1"])
print("Métricas optimizado:", metrics_opt)
print("Impacto hiperparámetros:", {k: v["rango_f1"] for k, v in param_impact.items()})
