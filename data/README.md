# Datos

Los archivos locales `raw/train.csv` y `raw/unique_m.csv` proceden del ZIP de [Superconductors en Kaggle](https://www.kaggle.com/anlgrbz/super-conductors). Fuente de referencia: Hamidieh, K. (2018), *Superconductivty Data*, UCI, [DOI 10.24432/C53P47](https://doi.org/10.24432/C53P47). Artículo original: [10.1016/j.commatsci.2018.07.052](https://doi.org/10.1016/j.commatsci.2018.07.052), [preprint](https://arxiv.org/abs/1803.10260).

- `train.csv`: 81 descriptores numéricos, más `critical_temp` en kelvin.
- `unique_m.csv`: cantidades elementales, temperatura crítica y fórmula química; solo se usa para agrupar materiales y comprobar alineación, no como predictor.

La copia original de UCI se distribuye bajo CC BY 4.0. Por precaución, el `.gitignore` excluye los CSV de Kaggle de la publicación automática: no se verificó que sus bytes sean idénticos a los de UCI ni las condiciones particulares de la copia. Para reproducir desde un clon, descarga el ZIP de Kaggle o UCI y extrae ambos CSV en `data/raw/`. Las tablas derivadas y gráficas del análisis sí están incluidas. No se incluyen archivos temporales ni modelos serializados.
