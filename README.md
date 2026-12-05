# Superconductivity · Multivariate Analysis

¿Hasta qué punto se puede comprimir la descripción química de un material sin perder la información necesaria para estimar su temperatura crítica (Tc)? Esta exploración compara tres representaciones: discriminantes supervisados, componentes principales y factores comunes. La regresión lineal sirve para medir el costo predictivo de esa compresión.

![PCA: varianza acumulada](outputs/figures/07_pca_cumulative.png)

## Datos y diseño

El conjunto [Superconductors](https://www.kaggle.com/anlgrbz/super-conductors) contiene 21,263 mediciones de superconductores, 81 descriptores numéricos y una temperatura crítica en kelvin. Se eliminan 66 repeticiones exactas y quedan **21,197 mediciones**. Los descriptores resumen ocho propiedades elementales; no se dispone de presión, estructura cristalina ni condiciones experimentales completas.

En vez de dividir filas al azar, se agrupan composiciones relativas o descriptores idénticos: 15,164 grupos, de los cuales 12,131 se destinan a entrenamiento (17,010 filas) y 3,033 a prueba (4,187 filas). Así se evita compartir esas coincidencias entre conjuntos. La separación no garantiza extrapolación a familias químicas completamente nuevas. Las transformaciones se ajustan exclusivamente en entrenamiento.

## Resultados

| Representación | Dimensiones | Resultado |
|---|---:|---|
| LDA | 81 → 2 | Accuracy 78.22 %, balanced accuracy 76.03 % (prueba) |
| PCA | 81 → 12 | 91.04 % de varianza conservada (train) |
| Factores comunes | 81 → 59 → 11 | KMO 0.841 tras filtro; ajuste convergente |

LDA utiliza tres intervalos de Tc (<10, 10–<77, ≥77 K). La primera dirección aporta 86.32 % de información discriminante. El recall de la clase alta es 65.86 %; hay solapamiento entre clases, por lo que la proyección no sustituye una medición física.

![Proyección LDA de prueba](outputs/figures/04_lda_projection.png)

En el PCA, 12 componentes reducen 85.19 % del número de columnas. El análisis factorial usa 59 descriptores después de eliminar 22 redundantes; el número de factores se selecciona por análisis paralelo, con extracción de máxima verosimilitud y rotación Varimax. KMO global antes del filtro: 0.851; el filtro mejora el condicionamiento, no el KMO. La convergencia se alcanza en 366 iteraciones (tolerancia absoluta de log-verosimilitud 0.1; máximo 3000). RMS de residuos fuera de diagonal: 0.0298. Los factores resumen asociaciones estadísticas, no mecanismos físicos demostrados.

### Predicción de temperatura crítica

| Modelo | R² prueba | MAE (K) | RMSE (K) |
|---|---:|---:|---:|
| Media de entrenamiento | -0.002 | 28.84 | 33.41 |
| OLS con 81 descriptores | 0.709 | 13.66 | 18.02 |
| OLS con PCA al 90 % | 0.564 | 17.49 | 22.04 |
| OLS con 11 factores | 0.551 | 17.84 | 22.36 |
| OLS con PCA seleccionado por CV (99 %, 31 componentes) | 0.669 | 14.77 | 19.21 |

![Comparación de errores](outputs/figures/18_regression_comparison.png)

El modelo factorial es compacto, pero no supera el modelo con variables originales. Su R² ajustado de entrenamiento es 0.578. Los diagnósticos muestran heterocedasticidad y desviación de la normalidad; hay 551 predicciones negativas de 4,187, físicamente imposibles. Se dejan visibles para medir el error sin ocultarlo. La inferencia se apoya en errores estándar robustos por grupos y no tiene interpretación causal. El modelo lineal completo también presenta fuerte colinealidad, por lo que su precisión no demuestra estabilidad de coeficientes individuales.

### Cinco extensiones del PCA

- Umbrales automáticos de varianza (70–99 %).
- Contribución ponderada de descriptores a los componentes retenidos.
- Comparación de escalado estándar y robusto (12 frente a 11 componentes para 90 %).
- Bootstrap de grupos para evaluar estabilidad (coseno cuadrado promedio del subespacio: 0.9979 en 20 réplicas).
- Selección predictiva por CV agrupada: 99 % obtuvo el menor RMSE promedio entre los cinco umbrales, 19.15 K. El resultado de prueba se informa por separado.

![Selección de PCA mediante CV](outputs/figures/22_pca_cv.png)

## Estructura

```text
superconductivity-multivariate-analysis/
├── .vscode/                 # Extensiones y configuración
├── data/raw/                # train.csv y unique_m.csv (ZIP local)
├── docs/                    # Metodología y diccionario de 82 columnas
├── notebooks/               # Recorrido interactivo ejecutado
├── outputs/figures/          # Gráficas PNG
├── outputs/tables/           # CSV, resumen OLS y JSON
├── src/                     # Carga, métodos y visualización
├── tests/                   # Pruebas reproducibles
├── run_analysis.py
├── requirements.txt
└── README.md
```

## Reproducir en VS Code

Abrir la carpeta raíz. Python 3.13.5 fue la versión de prueba. Desde PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_analysis.py
.\.venv\Scripts\python.exe -m pytest -q
```

En Linux/macOS, usar `.venv/bin/python` en lugar de `.\.venv\Scripts\python.exe`. Seleccionar el intérprete `.venv` en VS Code y el mismo kernel en el notebook. Los datos se incluyen en el ZIP local; al clonar desde Git, extraer ambos CSV en `data/raw/` siguiendo [data/README.md](data/README.md). `run_analysis.py` genera nuevamente todas las figuras y tablas.

## Lectura de resultados

- [Notebook completo](notebooks/01_multivariate_workflow.ipynb): recorrido reproducible con cálculos y resultados.
- [Metodología](docs/methodology.md): decisiones, fórmulas y limitaciones.
- [Diccionario de variables](docs/variable_dictionary.md): significado de cada columna.
- [Resumen numérico](outputs/tables/run_summary.json): métricas y coeficientes en formato estructurado.
- [Resumen OLS](outputs/tables/regression_summary.txt): coeficientes, intervalos y diagnósticos.

## Publicación y datos

El código y los resultados forman un repositorio independiente. Los CSV originales están excluidos por `.gitignore` para evitar redistribuir inadvertidamente la copia de Kaggle. La fuente de UCI tiene licencia CC BY 4.0; revisar [la atribución y procedencia](data/README.md) antes de publicar datos. Este proyecto no incluye credenciales, claves ni archivos de entorno.

Referencia: Hamidieh, K. (2018). *A data-driven statistical model for predicting the critical temperature of a superconductor*. Computational Materials Science, 154, 346–354. [DOI](https://doi.org/10.1016/j.commatsci.2018.07.052). [UCI dataset DOI](https://doi.org/10.24432/C53P47).
