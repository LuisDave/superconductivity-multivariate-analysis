# Decisiones del análisis

## Separación de materiales

Se verifica la igualdad fila a fila de `critical_temp` entre los dos CSV, conforme al orden documentado por UCI. Es una comprobación de consistencia, no una prueba independiente de identidad de cada fila. Se calculan fracciones de composición normalizadas y redondeadas a 10 decimales. Se unen transitivamente filas con la misma composición relativa o exactamente los mismos descriptores; esto bloquea esas coincidencias entre entrenamiento y prueba. No se garantiza separación por familias químicas completas ni por composiciones casi idénticas. Se quitan solo repeticiones exactas de predictores, Tc y grupo. Mediciones diferentes del mismo material se conservan juntas. La unidad de error sigue siendo la medición, no la fórmula única.

Se reserva aproximadamente el 20 % de grupos mediante `GroupShuffleSplit`, semilla 42. Toda transformación, selección y estimación se hace en entrenamiento. Las particiones de validación cruzada son `GroupKFold(5)` sobre entrenamiento; la prueba se utiliza para comparar resultados, no para elegir los umbrales del PCA. Los gráficos de proyección muestran la prueba; el histograma general es descriptivo.

## LDA: proyección supervisada

Se transforma Tc en tres clases solo para LDA: <10 K, 10 a menos de 77 K y ≥77 K. 10 K es un límite operativo; 77 K se aproxima al punto de ebullición del nitrógeno a presión atmosférica. No son una taxonomía universal de superconductores. La Tc continua se mantiene para regresión. Se estandarizan las 81 columnas (media y escala de train). LDA busca direcciones que maximizan dispersión entre clases frente a la dispersión dentro de clases; con tres clases hay como máximo dos direcciones. Se usa SVD para manejar la fuerte colinealidad. Los porcentajes de LD1/LD2 son proporciones discriminantes, no varianza total. Se examinan coeficientes de proyección, matriz de confusión, precisión balanceada, macro-F1 y CV por grupos; las hipótesis de normalidad y covarianza común no se dan por demostradas.

## PCA: varianza y compresión

Se utiliza `StandardScaler` y PCA con SVD completa sobre las 81 columnas. Los autovalores son varianzas muestrales de los scores; la razón de cada autovalor respecto a la suma cuantifica varianza explicada. Se selecciona el primer k cuya suma alcanza 90 %. Las cargas son pesos por raíz del autovalor, y se interpretan aproximadamente como correlaciones (el escalado usa ddof=0 y PCA ddof=1). La orientación de los ejes es arbitraria. El PCA no utiliza Tc y no garantiza capacidad predictiva.

## Factorización exploratoria

Los descriptores derivados presentan redundancia. En orden de columnas, se conserva el primero de cada conjunto correlacionado (|r| ≥ .95) y se descartan dependencias residuales hasta que el menor autovalor de correlación supere 1e-6. Se guardan todas las exclusiones, la matriz de cargas y las medidas de adecuación. KMO compara correlaciones simples frente a parciales; Bartlett contrasta una matriz identidad bajo hipótesis clásicas de independencia y normalidad. En caso de dependencia numérica extrema, no se interpreta KMO/Bartlett de la matriz completa; se evalúa la reducida. El p de Bartlett es descriptivo por mediciones repetidas y tamaño muestral. El análisis paralelo compara autovalores observados contra el percentil 95 de 40 permutaciones independientes por columna (criterio sobre espectro PCA como heurística del número de factores). Se toma la secuencia inicial de autovalores que supera ese umbral. La permutación por fila no modela la dependencia de grupos; no es una prueba inferencial formal.

Se ajusta un modelo de factores comunes por máxima verosimilitud gaussiana: z = Λf + ε, Cov(f)=I y Cov(ε)=Ψ diagonal. Rotación ortogonal Varimax para facilitar lectura. Las comunalidades son suma de cargas cuadradas; unicidades son varianzas residuales. Se registran convergencia y RMS de residuos fuera de la diagonal. Los scores son esperanzas condicionales estimadas por `FactorAnalysis.transform`, no las variables físicas originales. Un factor no demuestra una causa física; los scores estimados pueden estar correlacionados incluso con rotación ortogonal.

## Predicción continua

OLS: Tc = β0 + Σ βj Fj + ε. Ajuste solo con scores factoriales de train y aplicación a test, sin reajustar. La ecuación usa las puntuaciones factoriales en la escala del modelo, no los descriptores crudos. Se comparan un predictor constante, OLS con todas las columnas y OLS con PCA al 90 %. R², MAE y RMSE se calculan en los mismos grupos de prueba. R² ajustado, AIC/BIC, F y coeficientes corresponden al ajuste. Los errores estándar e intervalos se calculan con covarianza robusta por grupo, para reconocer dependencia dentro del material; no incorporan incertidumbre de la extracción factorial. Breusch–Pagan y Jarque–Bera clásicos se muestran como diagnósticos orientativos, no como pruebas plenamente válidas con grupos. Durbin–Watson se informa para el orden de filas, sin interpretación temporal. VIF, residuos frente a predicción y Q–Q completan la revisión. Se contabilizan predicciones negativas sin truncarlas (limitación física de OLS). No se infiere causalidad.

## Cinco extensiones PCA

1. Umbrales de varianza (70, 80, 90, 95, 99 %): comparar compactación y pérdida de información.
2. Aporte de variables: sumar pesos al cuadrado ponderados por autovalor entre componentes retenidos y normalizar por varianza retenida.
3. Escalado: comparar `StandardScaler` y `RobustScaler` en entrenamiento. La varianza de ambas representaciones no es directamente equivalente, pues la métrica cambia.
4. Estabilidad: 20 bootstraps por grupos, reajustando escalador/PCA; cosenos cuadrados de ángulos principales y ángulo máximo comparan el subespacio (sin depender de signo/orden de componentes).
5. Selección predictiva: CV de 5 grupos con pipeline escalador→PCA→OLS en cada fold. Elegir umbral por RMSE promedio de CV y evaluar en test una vez. No se afirma que el umbral de varianza óptimo sea universal.
