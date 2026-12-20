# Tarea 2: Aprendizaje No Supervisado — Segmentación de Clientes de E-Commerce

Proyecto completo de segmentación de clientes y detección de anomalías para una plataforma de comercio electrónico utilizando **K-Means**, **PCA** y **DBSCAN**, desarrollado para la asignatura **Base de Conocimiento** (Ingeniería de Software).

---

## Estructura de Archivos Entregables

Dentro de esta carpeta (`Tarea_2_Aprendizaje_No_Supervisado`) se incluyen todos los artefactos requeridos:

- `Tarea_2_Aprendizaje_No_Supervisado.ipynb`: Notebook de Jupyter / Google Colab organizado por secciones, ampliamente comentado y con todas las celdas y gráficos pre-ejecutados sin errores.
- `segmentacion_clientes_ecommerce.py`: Script Python equivalente, ejecutable de principio a fin desde consola.
- `clientes_ecommerce.csv`: Dataset original generado (450 registros, 10 columnas: `cliente_id` + 9 variables numéricas verificadas al 100% dentro de los rangos oficiales).
- `clientes_ecommerce_segmentados.csv`: Dataset enriquecido tras el modelado con la columna `cluster` asignada por el modelo K-Means óptimo (`k = 4`).
- `Informe_Tarea_2_Aprendizaje_No_Supervisado.docx`: Informe ejecutivo editable en formato Microsoft Word (con carátula institucional en la página 1 y texto 100% negro en el cuerpo del informe, máximo 6 páginas).
- `Informe_Tarea_2_Aprendizaje_No_Supervisado.pdf`: Informe final exportado en PDF (6 páginas en total, incluida la carátula).
- `Guion_Video_Tarea_2_No_Supervisado.txt` y `Guion_Video_Tarea_2_No_Supervisado.docx`: Guion hablado en primera persona para el video demostrativo de 4 a 5 minutos, con marcas de tiempo, acciones de pantalla entre corchetes y referencia exacta a celdas y métricas reales.
- `graficos/`: Carpeta con las 7 visualizaciones exportadas en alta resolución (`.png`):
  1. `01_escalas_y_outliers.png` — Disparidad logarítmica de varianzas y boxplots Z de valores atípicos extremos.
  2. `02_pairplot_variables.png` — Pair plot (matriz de dispersión) de las 9 variables conductuales.
  3. `03_codo_y_silhouette.png` — Curvas de Inercia (Método del Codo) y Silhouette Score para `k = 2..12`.
  4. `04_heatmap_centroides.png` — Heatmap de centroides de K-Means expresados en escala original.
  5. `05_pca_clusters_kmeans.png` — Clusters de K-Means proyectados en espacio PCA 2D (`74.09%` de varianza explicada).
  6. `06_comparacion_estandarizacion.png` — Demostración empírica de K-Means sin estandarizar vs. con `StandardScaler`.
  7. `07_dbscan_pca_anomalias.png` — Clusters y puntos de ruido (`-1`) detectados por DBSCAN (`eps=1.35, min_samples=10`) en espacio PCA 2D.
- `requirements.txt`: Lista de dependencias de Python.

---

## Instalación de Dependencias y Ejecución Local

### 1. Requisitos previos
Se recomienda **Python 3.10 o superior**. Para instalar las librerías necesarias, abre una terminal en esta carpeta y ejecuta:

```bash
pip install -r requirements.txt
```

*(Librerías utilizadas: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`).*

### 2. Ejecutar el script `.py` completo
```bash
python segmentacion_clientes_ecommerce.py
```
El script generará y validará `clientes_ecommerce.csv`, ejecutará todo el EDA, K-Means (`k = 2..12`), PCA, comparativa con/sin estandarización, DBSCAN (4 configuraciones), exportará `clientes_ecommerce_segmentados.csv` y actualizará todos los gráficos en `graficos/`.

### 3. Ejecutar el Notebook `.ipynb` en Jupyter o VS Code
```bash
pip install jupyter
jupyter notebook Tarea_2_Aprendizaje_No_Supervisado.ipynb
```
Haz clic en **Kernel → Restart & Run All** (Reiniciar y ejecutar todo) para verificar la ejecución secuencial completa sin errores.

---

## Cómo Publicar el Código en Google Colab o GitHub para la Entrega

### Opción A: Publicar en Google Colab (rápido y ejecutable en el navegador)
1. Ingresa a https://colab.research.google.com con tu cuenta de Google.
2. Ve a **Archivo → Subir cuaderno (Upload notebook)** y selecciona `Tarea_2_Aprendizaje_No_Supervisado.ipynb`.
3. En el menú superior elige **Entorno de ejecución → Ejecutar todas (Runtime → Run all)**. El propio notebook genera automáticamente `clientes_ecommerce.csv` en la Celda 2, por lo que no requiere archivos externos para funcionar.
4. Haz clic en el botón **Compartir (Share)** arriba a la derecha, cambia el acceso general a **"Cualquier persona con el enlace (Lector)"**, copia el enlace y pégalo en la sección **8. Enlaces de Entrega** del informe (`.docx`) antes de re-exportar el PDF final.

### Opción B: Publicar en un Repositorio de GitHub
1. Crea un repositorio público nuevo en GitHub (por ejemplo, `tarea-2-aprendizaje-no-supervisado`).
2. Desde una terminal ubicada dentro de `Tarea_2_Aprendizaje_No_Supervisado`, ejecuta:
   ```bash
   git init
   git add Tarea_2_Aprendizaje_No_Supervisado.ipynb segmentacion_clientes_ecommerce.py clientes_ecommerce.csv clientes_ecommerce_segmentados.csv README.md requirements.txt graficos/
   git commit -m "Entrega Tarea 2: Aprendizaje No Supervisado (K-Means y DBSCAN)"
   git branch -M main
   git remote add origin https://github.com/trabajos-design/Tarea_2_Aprendizaje_No_Supervisado.git
   git push -u origin main
   ```
3. Repositorio oficial publicado de esta entrega: https://github.com/trabajos-design/Tarea_2_Aprendizaje_No_Supervisado
