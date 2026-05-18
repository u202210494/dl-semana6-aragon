# PC2

### Descripción

Proyecto de comparación e implementación de arquitecturas CNN sobre el dataset de imágenes de células sanguíneas (4 clases: EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL). El objetivo es implementar LeNet-5 y una versión simplificada de VGG-11 (con y sin Batch Normalization), además de aplicar Transfer Learning con un modelo preentrenado.

### Estructura del repositorio

- `data/` — scripts y directorio de imágenes.
- `notebooks/` — notebooks con EDA, entrenamientos y análisis.
- `src/` — código fuente: `models.py`, `train.py`, `utils.py`.
- `results/` — modelos entrenados, curvas y figuras (`results/figures/`).

### Requisitos

Instalar dependencias:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Cómo reproducir los experimentos

1. Descargar los datos con `data/download_data.sh`.
2. Revisar y ejecutar los notebooks en orden: `01_eda.ipynb`, `02_lenet_vgg.ipynb`, `03_task2_bn_vgg.ipynb`, `04_task3_transfer.ipynb`.

### Resumen de resultados

Los artefactos principales se encuentran en `results/`:

- Modelos finales: `results/*.keras` y `results/figures/` con las curvas de entrenamiento.
- Resumen numérico: `results/task1_summary.csv`.
