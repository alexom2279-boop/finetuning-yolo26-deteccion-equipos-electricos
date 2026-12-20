# Detección de equipos de red eléctrica con YOLO26

**Autores:** Alexander Ortega Muñoz y Esteban Urueña

![Modelo detectando reconectadores y un transformador de potencia en imágenes de prueba](img/detecciones_ejemplo.jpg)

*El modelo detectando equipos en imágenes de prueba, con la clase y la confianza de cada detección.*

**El problema:** en una empresa de distribución de energía, miles de fotos de inspecciones y de atención de incidentes se archivan sin clasificar. Identificar a mano qué equipo aparece en cada foto es lento y propenso a errores.

**La solución:** un modelo de visión por computador que **detecta y clasifica tres equipos de la red** (reconectador, transformador de distribución y transformador de potencia) para apoyar la revisión de evidencia fotográfica y el inventario de equipos. Se entrenó con *fine-tuning* de modelos YOLO26 preentrenados (Ultralytics) sobre un dataset propio de 471 imágenes.

Proyecto en equipo · Noviembre 2026

## Resultados

Mejor modelo: **YOLO26n**, evaluado en el conjunto de prueba (47 imágenes que el modelo no vio durante el entrenamiento).

| Métrica (prueba) | YOLO26n | YOLO26l |
|---|---|---|
| Precisión | **0,955** | 0,918 |
| Recall | 0,876 | **0,904** |
| mAP50 | **0,934** | 0,931 |
| mAP50-95 | **0,656** | 0,608 |
| Parámetros | **2,5 M** | 26,2 M |
| Tamaño del modelo | **5,5 MB** | 53,0 MB |
| Inferencia (ms por imagen, T4) | **23,6** | 32,5 |

Resultados por clase de YOLO26n en prueba:

| Clase | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| reconectador | 0,999 | 0,824 | 0,900 | 0,547 |
| trafo_distribucion | 0,999 | 0,929 | 0,939 | 0,715 |
| trafo_potencia | 0,866 | 0,875 | 0,961 | 0,707 |
| **Global** | **0,955** | **0,876** | **0,934** | **0,656** |

En el conjunto de validación (93 imágenes) los dos modelos quedaron prácticamente empatados (mAP50 de 0,957 con YOLO26n y 0,961 con YOLO26l), por lo que las diferencias entre ellos son pequeñas. Se eligió YOLO26n porque rinde igual de bien con unas 10 veces menos parámetros, un archivo de 5,5 MB y menor tiempo de inferencia.

![Comparación YOLO26n vs YOLO26l en prueba](img/comparacion_n_vs_l.png)

### Matriz de confusión (prueba, normalizada)

![Matriz de confusión normalizada](img/matriz_confusion.png)

No hay confusión entre las tres clases de equipos. Los errores son de otro tipo: el 6 % de los reconectadores no se detectó, y hay detecciones sobre el fondo (falsos positivos).

### Curvas de entrenamiento (YOLO26n)

![Curvas de entrenamiento](img/curvas_entrenamiento.png)

Curva F1 por clase: [img/curva_f1.png](img/curva_f1.png).

## Clases

| Clase | Descripción |
|---|---|
| `reconectador` | Interruptor automático de la red de media tensión. Abre y vuelve a cerrar el circuito ante fallas temporales para evitar cortes largos. |
| `trafo_distribucion` | Baja la media tensión de la red a la baja tensión que usan hogares y negocios. Va en postes, pedestales o cámaras. |
| `trafo_potencia` | Equipo grande de subestación que sube o baja la tensión entre las redes de transmisión y distribución. |

## Dataset

- **471 imágenes propias**, etiquetadas en [Roboflow](https://roboflow.com) en formato YOLO.
- Por clase: 152 de reconectadores, 146 de transformadores de distribución, 140 de transformadores de potencia y 33 imágenes de fondo (sin equipos).
- División: 70 % entrenamiento (331 imágenes), 20 % validación (93) y 10 % prueba (47).

| Clase | Cajas en train | Cajas en valid | Cajas en test | Total |
|---|---|---|---|---|
| reconectador | 120 | 35 | 17 | 172 |
| trafo_distribucion | 107 | 31 | 14 | 152 |
| trafo_potencia | 101 | 32 | 16 | 149 |

![Distribución de cajas por clase y división](img/distribucion_dataset.png)

> El dataset **no se incluye** en este repositorio: son fotografías de infraestructura eléctrica. El cuaderno espera un archivo `Data_Yolo26.zip` con la exportación en formato YOLO (carpetas `train`, `valid`, `test` y `data.yaml`).

## Método

1. Se parte de pesos preentrenados (`yolo26n.pt` y `yolo26l.pt`) y se hace *fine-tuning* sobre las tres clases (se transfirieron 696 de 708 elementos del modelo pequeño y 1080 de 1092 del grande).
2. Configuración común: 100 épocas como máximo, imágenes de 640 px, lote de 16, parada anticipada con paciencia de 20 épocas y semilla 42, con precisión mixta (AMP).
3. Entrenamiento en una GPU Tesla T4 de Google Colab:
   - **YOLO26n:** se detuvo en la época 91 (mejor época: 71), unos 10 minutos.
   - **YOLO26l:** se detuvo en la época 99 (mejor época: 79), unos 37 minutos.
4. Evaluación con precisión, recall, mAP50, mAP50-95, matriz de confusión y curva F1 sobre validación y prueba, y comparación de los dos tamaños de modelo.

## Limitaciones

- **El conjunto de prueba es pequeño:** 47 imágenes (3 de ellas de fondo) con 47 equipos en total. Las métricas son una buena señal, pero no concluyentes, y las diferencias entre YOLO26n y YOLO26l están dentro de lo que ese tamaño permite distinguir.
- **El reconectador es la clase más difícil:** tiene el menor recall (0,824) y el menor mAP50-95 (0,547).
- **Falsos positivos sobre fondo:** la matriz de confusión muestra detecciones donde no hay equipos. Solo hay 33 imágenes de fondo en el dataset, por lo que añadir más ayudaría.
- **Una sola fuente de datos:** todas las fotos son propias, así que no se midió cómo generaliza con otras cámaras, regiones o condiciones.
- **Video en vivo:** el objetivo del proyecto lo contempla, pero este cuaderno solo evalúa imágenes.

## Cómo reproducirlo

1. Abre [`notebooks/deteccion_equipos_yolo26.ipynb`](notebooks/deteccion_equipos_yolo26.ipynb) en Google Colab con una GPU.
2. Ajusta la ruta `DRIVE` y sube tu `Data_Yolo26.zip` (exportación YOLO de Roboflow con las tres clases).
3. Ejecuta las celdas en orden.

Entrenar y evaluar con Ultralytics:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(data="data.yaml", epochs=100, imgsz=640, batch=16, patience=20, seed=42)

best = YOLO("runs/detect/train/weights/best.pt")
metrics = best.val(data="data.yaml", split="test", imgsz=640)
print(metrics.box.map50, metrics.box.map)
```

Inferencia sobre una imagen:

```python
from ultralytics import YOLO

model = YOLO("best.pt")  # pesos entrenados
resultado = model.predict("foto.jpg", conf=0.25)[0]
resultado.save("foto_detectada.jpg")
```

## Estructura

```
notebooks/   cuaderno con todo el flujo: datos, entrenamiento, evaluación y comparación
img/         gráficas y ejemplos de predicción usados en este README
requirements.txt
```

## Tecnologías

Python · Ultralytics (YOLO26) · PyTorch · Roboflow (etiquetado) · Google Colab (GPU Tesla T4) · Matplotlib · NumPy
