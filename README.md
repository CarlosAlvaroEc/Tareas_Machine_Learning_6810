# Tareas Complementarias — Modelos de Aprendizaje (Base de Conocimiento)

- **Institución:** Escuela Superior Politécnica de Chimborazo (ESPOCH)
- **Facultad:** Informática y Electrónica — Escuela de Software (7mo Semestre)
- **Estudiante:** Carlos Antonio Alvaro Torres
- **Docente:** Ing. Isaac Torres

---

## Estructura del Repositorio

| Carpeta | Paradigma | Notebook | Resultados clave |
|---|---|---|---|
| [`Actividad_1_Aprendizaje_Supervisado/`](./Actividad_1_Aprendizaje_Supervisado/) | Aprendizaje Supervisado | [`Tarea_1_Aprendizaje_Supervisado.ipynb`](./Actividad_1_Aprendizaje_Supervisado/Tarea_1_Aprendizaje_Supervisado.ipynb) | Dataset RRHH (600 empleados) · Random Forest Optimizado: **Recall 85.3%**, **F1 0.725**, **AUC-ROC 0.909** |
| [`Actividad_2_Aprendizaje_No_Supervisado/`](./Actividad_2_Aprendizaje_No_Supervisado/) | Aprendizaje No Supervisado | [`Tarea_2_Aprendizaje_No_Supervisado.ipynb`](./Actividad_2_Aprendizaje_No_Supervisado/Tarea_2_Aprendizaje_No_Supervisado.ipynb) | Dataset E-commerce (518 clientes) · K-Means (`k=4`, Silhouette `0.511`, PCA `77.9%`) + DBSCAN (`11` anomalías) |
| [`Actividad_3_Aprendizaje_por_Refuerzo/`](./Actividad_3_Aprendizaje_por_Refuerzo/) | Aprendizaje por Refuerzo | [`Tarea_3_Aprendizaje_por_Refuerzo.ipynb`](./Actividad_3_Aprendizaje_por_Refuerzo/Tarea_3_Aprendizaje_por_Refuerzo.ipynb) | `CartPole-v1` (`9.4 → 184.6`), `MountainCar-v0` (`98%` éxito final), `InventarioEnv` (`14.5 → 593.1`) |

## Ejecución local

```bash
pip install -r requirements.txt
```

Cada carpeta incluye su notebook autocontenido (`.ipynb`), el script de generación de análisis y gráficos (`.py`), el dataset propio (`.csv` cuando aplica) y las figuras generadas (`figuras/`).
