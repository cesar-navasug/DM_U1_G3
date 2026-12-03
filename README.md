# Predicción de Riesgo de Quiebre de Stock y Valoración Económica de Inventarios con Apache Spark MLlib

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-MLlib-E25A1C?logo=apachespark&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Estado-Completado-success)

**Universidad de Guayaquil** · Facultad de Ingeniería Industrial · Carrera de Ingeniería en Sistemas de Información  
**Asignatura:** Analítica de Datos Masivos (`SIN-S-MA-10-6` · 2026-C2)  
**Docente:** Ing. Juan Carlos García Plua  
**Grupo G3:** Alejandro Ulloa Alejandro · Edwin Castillo · Cesar Navas  
**Semilla Aleatoria Global:** `SEED = 33`

---

## Descripción del Proyecto

Este repositorio contiene el desarrollo integral del proyecto de Analítica de Datos Masivos enfocado en la **gestión preventiva de inventarios en una cadena minorista y de distribución multisede**. El proyecto se divide en dos grandes etapas ejecutadas en **Apache Spark MLlib**:

1. **Bloque 1 — Protocolo Formal de Simulación de Datos Sintéticos:** Diseño y generación de un dataset reproducible y libre de fuga de información (*data leakage*) basado en políticas de revisión continua $(s, Q)$, demanda compuesta Bernoulli–Binomial Negativa, tiempos de reposición Gamma e inexactitud en registros de inventario (*Inventory Record Inaccuracy* — IRI).
2. **Bloque 2 — Analítica No Supervisada y Supervisada Distribuida:**
   * **Segmentación (Clustering):** Agrupamiento con `K-Means` y reducción de dimensionalidad mediante `PCA` para identificar perfiles operativos del catálogo.
   * **Clasificación Supervisada:** Predicción binaria de desabastecimiento físico (`quiebre_stock` $\in \{0, 1\}$) en un horizonte operativo futuro de $H = 7$ días ($[t+1, t+7]$).
   * **Regresión Supervisada:** Estimación del valor económico inmovilizado por SKU y sede (`valor_inventario_usd`).
   * **Optimización de Hiperparámetros:** Búsqueda en grilla (*Grid Search*) con validación cruzada de 3 pliegues (`3-Fold CV`).

---

## 📂 Estructura del Repositorio

```text
├── Analítica supervisada-no supervisada con Spark (Grupo G3).ipynb  # Cuaderno principal (Bloque 1 y Bloque 2)
├── dataset_riesgo_quiebre_g3.csv                                    # Dataset sintético generado (12,144 filas × 58 cols)
├── dataset_riesgo_quiebre_g3.xlsx                                   # Dataset sintético en formato Excel
├── Analítica supervisada-no supervisada con Spark (Grupo G3).pdf                         # Documentación técnica y auditoría completa
├── Articulo_Corto_G3_Riesgo_Quiebre_Stock_Spark.pdf                 # Artículo científico corto (formato académico)
├── DM_U1_GrupoG3_Transcripcion.pdf                                  #Transcripción de la sustentación - Video link
└── README.md                                                        # Documentación principal del repositorio
```

---

## Arquitectura del Dataset Sintético (`SEED = 33`)

Para evitar cualquier circularidad o fuga temporal de datos, todas las variables explicativas se simulan estrictamente en la ventana observable $[t-28, t]$, mientras que la etiqueta objetivo `quiebre_stock` se obtiene simulando el balance físico diario neto en el horizonte futuro $[t+1, t+7]$.

### Dimensiones y Calidad Controlada
* **Registros:** `12,144` filas brutas (`12,000` observaciones únicas tras deduplicación + `144` duplicados exactos controlados del `1.20%`).
* **Columnas:** `58` variables (`1` clave primaria + `56` características organizadas en 7 bloques conceptuales + `1` variable objetivo).
* **Entidades Simuladas:** `1,500` SKUs en `8` categorías comerciales, `8` sedes/bodegas (Costa, Sierra y Amazonía) y `80` proveedores (nacionales, importados regionales e importados de ultramar).
* **Valores Faltantes:** `4.5041%` global (`31,725 / 704,352` celdas bajo mecanismo MCAR en 25 variables numéricas).
* **Outliers Operativos:** `2.00%` de registros base (`240` filas con anomalías extremas en demanda, variabilidad y *lead time*).
* **Balance de Clases (`quiebre_stock`):** `82.66%` Sin Quiebre (`9,919`) vs. `17.34%` Con Quiebre a 7 días (`2,081`).

### Bloques Conceptuales de Variables

| Bloque Conceptual | Cant. | Variables Principales |
| :--- | :---: | :--- |
| **1. Relacional / ID** | 6 | `id_observacion` (PK), `id_entidad`, `id_sede`, `id_sector`, `id_proveedor`, `id_lote` |
| **2. Temporales** | 4 | `fecha_evento`, `mes`, `dia_semana`, `trimestre` |
| **3. Perfil de Entidad** | 11 | `categoria`, `proveedor`, `bodega`, `tipo_producto`, `temporada`, `canal`, `zona`, `criticidad`, `clase_abc`, `clase_xyz`, `regimen_demanda` |
| **4. Comportamiento Histórico** | 10 | `demanda_diaria`, `ventas_7d`, `ventas_28d`, `demanda_media_28d`, `variabilidad_demanda`, `adi_historico`, `cv2_historico`, `pronostico_demanda_7d`, `devoluciones_30d`, `quiebres_previos_90d` |
| **5. Variables Operativas** | 13 | `stock_actual`, `punto_reorden`, `stock_seguridad`, `tamano_lote_pedido`, `cantidad_en_transito`, `pedidos_pendientes`, `dias_hasta_proxima_llegada`, `lead_time_dias`, `desviacion_lead_time_dias`, `retraso_promedio_proveedor_dias`, `vida_util_dias`, `dias_desde_ultimo_conteo`, `ocupacion_bodega_pct` |
| **6. Económicas / Desempeño** | 3 | `precio_unitario_usd`, `descuentos_pct`, `tasa_cumplimiento_proveedor` |
| **7. Variables Derivadas** | 10 | `posicion_inventario`, `dias_cobertura`, `ratio_cobertura_lead_time`, `brecha_reorden_rel`, `demanda_esperada_lead_time`, `cv_demanda_28d`, `sesgo_pronostico_rel`, `rotacion_anual`, `tasa_devolucion`, `valor_inventario_usd` |
| **8. Variable Objetivo** | 1 | `quiebre_stock` $\in \{0, 1\}$ |

---

## Resultados Principales en Apache Spark MLlib

### 1. Segmentación No Supervisada (`K-Means` + `PCA`)
Evaluado para $k \in \{2, 3, 4, 5, 6\}$ mediante el coeficiente de silueta (*Squared Euclidean*), obteniendo el óptimo en **$k = 2$ (`Silhouette = 0.7286`)**:

| Perfil Operativo | Clúster 0: Surtido Crítico / Tipo A | Clúster 1: Surtido Estándar / Cola Larga (B–C) |
| :--- | :---: | :---: |
| **Proporción del Catálogo** | `576` registros (`~8.4%`) | `6,281` registros (`~91.6%`) |
| **Demanda Media (28d)** | `39.70 u/día` | `5.93 u/día` |
| **Variabilidad de Demanda** | `32.52 u/día` | `4.41 u/día` |
| **Stock Actual Medio** | `702.43 u` | `135.53 u` |
| **Precio Unitario Medio** | `$3.22 USD` | `$7.34 USD` |
| **Días de Cobertura** | `23.24 días` | `34.18 días` |

---

### 2. Clasificación Supervisada (`quiebre_stock`)
Evaluación sobre conjunto de prueba independiente (`2,466` registros únicos, split `80/20` con `SEED = 33`):

| Modelo | Accuracy | Precision | Recall | F1-Score | AUC-ROC | Matriz (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regresión Logística** | `92.17%` | `92.01%` | `92.17%` | `91.65%` | `0.9700` | `1988 / 34 / 159 / 285` |
| **Árbol de Decisión** | `93.92%` | `93.76%` | `93.92%` | `93.77%` | `0.9004` | `1972 / 50 / 100 / 344` |
| **Random Forest Classifier** 🏆 | **`94.85%`** | **`94.78%`** | **`94.85%`** | **`94.66%`** | **`0.9818`** | **`1996 / 26 / 101 / 343`** |

* **Configuración óptima (3-Fold CV):** `numTrees = 150`, `maxDepth = 10`, `featureSubsetStrategy = 'auto'`.
* **Top 5 Variables más influyentes (Gini Importance):** `dias_cobertura` (`26.29%`), `valor_inventario_usd` (`18.00%`), `ratio_cobertura_lead_time` (`16.10%`), `stock_actual` (`9.43%`) y `pedidos_pendientes` (`6.05%`).

---

### 3. Regresión Supervisada (`valor_inventario_usd`)
Predicción del capital económico almacenado por combinación $(\text{SKU}, \text{Sede})$:

| Modelo | RMSE (USD) | MAE (USD) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **Regresión Lineal** | `$568.64` | `$322.07` | `58.01%` |
| **Árbol de Decisión Regressor** | `$453.32` | `$215.99` | `73.32%` |
| **Random Forest Regressor** 🏆 | **`$428.26`** | **`$210.13`** | **`76.18%`** |

* **Configuración óptima (3-Fold CV):** `numTrees = 150`, `maxDepth = 9`.

---

## Cómo Ejecutar el Proyecto

### Opción 1: Google Colab (Recomendado)
1. Abre el cuaderno `.ipynb` en [Google Colab](https://colab.research.google.com/).
2. Ejecuta las celdas en orden secuencial. El notebook instala automáticamente `pyspark`, genera el dataset sintético con `SEED = 33` y ejecuta los pipelines de Spark MLlib.

### Opción 2: Entorno Local
1. Clona este repositorio:
   ```bash
   git clone https://github.com/tu-usuario/tu-repositorio.git
   cd tu-repositorio
   ```
2. Instala las dependencias necesarias (requiere Java 8/11/17 instalado para Spark):
   ```bash
   pip install pyspark pandas numpy scipy matplotlib seaborn openpyxl jupyter
   ```
3. Inicia Jupyter Notebook o JupyterLab y ejecuta el cuaderno:
   ```bash
   jupyter notebook
   ```

---

## Referencias Principales

* Apache Spark. (2024). *MLlib: Main Guide*. https://spark.apache.org/docs/latest/ml-guide.html
* Destro, I. R., Staudt, F. H., Somensi, K., & Taboada Rodriguez, C. M. (2023). *The impacts of inventory record inaccuracy and cycle counting on distribution center performance*. Production, 33, e20220077. https://doi.org/10.1590/0103-6513.20220077
* Hernández Landa, L. G., et al. (2026). *Decoupling safety stock and replenishment decisions: A data-driven hybrid risk-value framework for resilient industrial inventories*. Logistics, 10(7), 163. https://doi.org/10.3390/logistics10070163
* Islam, S., & Amin, S. H. (2020). *Prediction of probable backorder scenarios in the supply chain using Distributed Random Forest and Gradient Boosting Machine learning techniques*. Journal of Big Data, 7(1), 65. https://doi.org/10.1186/s40537-020-00345-2
* Kapoor, S., & Narayanan, A. (2023). *Leakage and the reproducibility crisis in machine-learning-based science*. Patterns, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
* Sfiris, D. S., & Koulouriotis, D. E. (2025). *A new approach to forecast intermittent demand and stock-keeping-unit level optimization for spare parts management*. Applied Sciences, 15(22), 12030. https://doi.org/10.3390/app152212030
* Stević, Ž., & Merima, B. (2021). *ABC/XYZ inventory management model in a construction material warehouse*. Alphanumeric Journal, 9(2), 325–334. https://doi.org/10.17093/alphanumeric.1052034
* Tyworth, J. E. (2025). *The gamma distribution and inventory control: Disruptive lead times under conventional and nonclassical conditions*. Logistics, 9(2), 67. https://doi.org/10.3390/logistics9020067
