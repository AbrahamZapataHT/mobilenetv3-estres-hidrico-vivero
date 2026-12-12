# Sistema en cascada con MobileNetV3-Small para identificar especies y detectar estrés hídrico en plantas de vivero

> **Proyecto de Título**: clasificación jerárquica (en cascada) de imágenes RGB con redes ligeras pensadas para hardware embebido.
> Repositorio: https://github.com/AbrahamZapataHT/mobilenetv3-estres-hidrico-vivero

---

## 1. Descripción general

El sistema usa **dos modelos MobileNetV3-Small encadenados**, cada uno entrenado para una tarea distinta:

| Etapa | Rol | Clases | Modelo (`.pth`) | Entrada |
|---|---|---|---|---|
| **Etapa 1: Generalista** | Identifica la especie de la planta | **48 especies** (47 ornamentales/de interior + `Wheat`) | `models/modelo_identificador_especies.pth` | RGB 224×224 |
| **Etapa 2: Especialista** | Estima el **nivel de estrés hídrico** del trigo según su etapa fenológica | **15 clases** (3 etapas × 5 niveles) | `models/mejor_modelo_small_AdamW.pth` | RGB 224×224 |

La Etapa 2 **solo se activa** si la Etapa 1 predice `Wheat` con una confianza mayor o igual a un umbral configurable (por defecto `0.70` en `app_demo.py`). Si el umbral no se alcanza, la cascada se detiene "por seguridad" y no emite ningún diagnóstico hídrico.

```mermaid
flowchart LR
    A["Imagen RGB"] --> B["Preprocesamiento<br/>Resize 224x224 + Normalize ImageNet"]
    B --> C["Etapa 1<br/>MobileNetV3-Small<br/>48 especies"]
    C -->|"Especie != Wheat"| D["Salida: especie (Top-3)<br/>Etapa 2 no se activa"]
    C -->|"Wheat, confianza < umbral"| E["Salida: posible trigo<br/>Etapa 2 detenida"]
    C -->|"Wheat, confianza >= umbral"| F["Etapa 2<br/>MobileNetV3-Small<br/>15 clases"]
    F --> G["Salida: etapa fenológica<br/>+ nivel de estrés hídrico"]
```

### Alcance del sistema

> [!IMPORTANT]
> El sistema evalúa **solo dos cosas**: **(1) la identificación de la especie** y **(2) el nivel de estrés hídrico**. Para ello se basa en la apariencia de la **planta completa** (porte, color general y, sobre todo, la **curvatura y el enrollamiento foliar**).
> **No diagnostica enfermedades, plagas, deficiencias nutricionales ni ningún otro tipo de daño biótico.** Ninguna de las clases de entrenamiento representa esas condiciones.

### Clases de la Etapa 2 (trigo)

Cada etiqueta tiene el formato `ETAPA-NIVEL`:

| Código de etapa | Etapa fenológica* | | Código de nivel | Estado hídrico (según `app_demo.py`) | Orden de severidad (`src/buscar_errores.py`) |
|---|---|---|---|---|---|
| `RJ` | Rise–Jointing (encañado) | | `OM` | Humedad óptima (sin estrés) | 0 |
| `HF` | Heading–Flowering (espigado–floración) | | `LD` | Estrés hídrico leve | 1 |
| `FM` | Flowering–Maturity (floración–madurez) | | `MD` | Estrés hídrico moderado | 2 |
| | | | `SD` | Estrés hídrico severo | 3 |
| | | | `ED` | Estrés hídrico extremo | 4 |

\* *El código no define el significado de los prefijos `RJ/HF/FM`. Los nombres de la tabla son los de la literatura sobre este dataset. **[PENDIENTE: confirmar con la publicación original del dataset]**.*

---

## 2. Arquitectura y metodología

### 2.1 Backbone: MobileNetV3-Small

- Se usa `torchvision.models.mobilenet_v3_small` con pesos pre-entrenados en ImageNet (`MobileNet_V3_Small_Weights.DEFAULT`).
- Solo se reemplaza la última capa del clasificador: `modelo.classifier[3] = nn.Linear(in_features, num_clases)`, con `num_clases = 48` (Etapa 1) o `15` (Etapa 2).
- Cada modelo entrenado pesa **≈ 6 MB** en disco (`models/mejor_modelo_small_AdamW.pth`: **5.98 MB**), lo que lo hace viable en dispositivos embebidos.

### 2.2 Datos

| Conjunto | Ruta | Composición (contada en el repositorio local) |
|---|---|---|
| Especies (Etapa 1) | `./dataset_especies/<Especie>/` | **15.090 imágenes**, 48 carpetas. Desbalanceado: desde **66** (`Yucca`) hasta **547** (`Monstera Deliciosa`). `Wheat` tiene 300. |
| Estrés hídrico, entrenamiento (Etapa 2) | `./dataset/train/<ETAPA-NIVEL>/` | **300 imágenes**, 20 por clase × 15 clases (balanceado) |
| Estrés hídrico, test independiente (Etapa 2) | `./dataset/test/<ETAPA-NIVEL>/` | **150 imágenes**, 10 por clase × 15 clases (balanceado) |

> [!NOTE]
> Los nombres de archivo de `dataset_especies/Wheat` (p. ej. `FM-ED_FM-ED_1.jpg`) muestran que la clase `Wheat` de la Etapa 1 se construyó con las 300 imágenes de entrenamiento del dataset de estrés hídrico, es decir, con las 15 clases de la Etapa 2 juntas. Las 150 imágenes de `dataset/test` no forman parte de `dataset_especies`.

Las carpetas `dataset/` y `dataset_especies/` están excluidas del control de versiones (`.gitignore`).

### 2.3 Preprocesamiento y aumento de datos

| Transformación | Entrenamiento Etapa 1 (`src/entrenar_identificador.py`) | Entrenamiento Etapa 2 (`src/experimento_kfold.py`) | Validación / Test / Inferencia |
|---|---|---|---|
| `Resize` | (256, 256) | (256, 256) | **(224, 224)** |
| `RandomCrop` | (224, 224) | (224, 224) | no |
| `RandomHorizontalFlip` | sí | sí | no |
| `RandomRotation` | 15° | 30° | no |
| `ColorJitter` | brillo / contraste / saturación = 0.2 | brillo / contraste / saturación = 0.2 | no |
| `Normalize` | media/desv. de ImageNet `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` | igual | igual |

### 2.4 Control de calidad de los datos

| Script | Qué hace |
|---|---|
| `src/buscar_duplicados.py` | Revisa `./dataset` en busca de **duplicados exactos** (hash **SHA-256** byte a byte) y de **duplicados visuales o casi idénticos** (*average hash* perceptual de 8×8 en escala de grises con remuestreo LANCZOS, que resiste cambios de resolución y de compresión). Sirve para evitar **fugas de datos** entre `train` y `test`. El resultado se imprime por consola. |
| `src/buscar_errores.py` | Con el modelo de la Etapa 2, recorre las 150 imágenes de test y clasifica cada error según la **distancia ordinal de severidad** (`OM=0 … ED=4`): **`[CRÍTICO - ETAPA]`** (se equivocó de etapa fenológica), **`[Adyacente ±1]`** o **`[Salto estrés ±k]`**. Genera `results/reportes/reporte_errores_test.txt`. |

### 2.5 Validación cruzada y selección del modelo (Etapa 2): `src/experimento_kfold.py`

- **`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** sobre las 300 imágenes de `./dataset/train`.
- **Diseño experimental 2×2** (arquitectura × optimizador):

| Arquitectura | Optimizador | Warm-up (5 épocas, solo `classifier[3]`) | Fine-Tuning (hasta 35 épocas, toda la red) |
|---|---|---|---|
| MobileNetV3-Small | **AdamW** | lr = 1e-3, weight_decay = 1e-2 | lr = 2e-4, weight_decay = 1e-2 |
| MobileNetV3-Small | SGD (momentum 0.9) | lr = 1e-2, weight_decay = 1e-4 | lr = 2e-3, weight_decay = 1e-4 |
| MobileNetV3-Large | AdamW | lr = 1e-3, weight_decay = 1e-2 | lr = 2e-4, weight_decay = 1e-2 |
| MobileNetV3-Large | SGD (momentum 0.9) | lr = 1e-2, weight_decay = 1e-4 | lr = 2e-3, weight_decay = 1e-4 |

- Parámetros comunes: `batch_size = 16`, `CrossEntropyLoss` **sin ponderar** (el dataset está balanceado), `ReduceLROnPlateau(mode='min', factor=0.5, patience=3)` y *early stopping* con **paciencia 8** sobre `val_loss`. En cada pliegue se guardan los pesos de la época con menor `val_loss`.
- Por consola se muestra la media ± desviación estándar de la accuracy de los 5 pliegues, la `val_loss` media y el tiempo de cada combinación.
- **Criterio de guardado:** el script escribe `models/mejor_modelo_{arq}_{opt}.pth` cada vez que un pliegue supera la **mejor accuracy de validación global** de todos los experimentos. El único archivo que quedó en el repositorio es `models/mejor_modelo_small_AdamW.pth`, así que el mejor pliegue del experimento completo corresponde a **MobileNetV3-Small + AdamW**.

> [!NOTE]
> El script no guarda la tabla comparativa del K-Fold (medias ± desviación por combinación) en ningún archivo. **[PENDIENTE: copiar la salida de consola de `src/experimento_kfold.py` en el informe]**.

### 2.6 Entrenamiento en 2 fases (Warm-up + Fine-Tuning) con AdamW

Ambas etapas siguen la misma estrategia de *transfer learning* en dos fases:

1. **Fase 1: Warm-up.** Se congela el extractor de características (`features`) y solo se entrena el clasificador. Así la nueva capa lineal se ajusta sin dañar los filtros pre-entrenados en ImageNet.
2. **Fase 2: Fine-Tuning completo.** Se descongelan todos los parámetros y se re-entrena la red completa con un *learning rate* 5 veces menor, `ReduceLROnPlateau` y *early stopping* sobre `val_loss`. Al final se restauran los pesos de la mejor época.

#### Hiperparámetros de la Etapa 1 (`src/entrenar_identificador.py`)

| Parámetro | Valor |
|---|---|
| División de datos | `StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` → **80 % train / 20 % validación** (3.015 imágenes de validación) |
| Semillas | `torch.manual_seed(42)`, `np.random.seed(42)` |
| `batch_size` / `num_workers` | 32 / 2 |
| Warm-up | 5 épocas, `features` congelado, `AdamW(classifier, lr=1e-3, weight_decay=1e-4)` |
| Fine-Tuning | hasta 25 épocas, `AdamW(todos los parámetros, lr=2e-4, weight_decay=1e-4)` |
| Scheduler | `ReduceLROnPlateau(mode='min', factor=0.5, patience=3)` |
| Early stopping | paciencia **7** épocas sin mejora de `val_loss` (en la ejecución registrada se detuvo en la **época global 26**) |
| Función de pérdida | **Weighted Cross-Entropy** (ver abajo) |

#### Manejo del desbalance: Weighted Cross-Entropy

Para compensar el desbalance de la Etapa 1 (66 a 547 imágenes por clase) **sin descartar datos** (*undersampling*) **ni duplicar imágenes** (*oversampling*), se aplicó una **Cross-Entropy ponderada**:

```python
pesos_np = compute_class_weight(class_weight="balanced",
                                classes=np.unique(etiquetas[train_idx]),
                                y=etiquetas[train_idx])
criterio = nn.CrossEntropyLoss(weight=torch.tensor(pesos_np, dtype=torch.float32).to(device))
```

- Cada clase recibe un peso $w_c = \frac{N}{K \cdot n_c}$, donde $N$ es el total de muestras de entrenamiento, $K = 48$ el número de clases y $n_c$ las muestras de la clase $c$. Las especies con menos imágenes pesan más en la pérdida.
- Los pesos se calculan **solo con `train_idx`**, para que la partición de validación no influya en ellos (evita fuga de datos).
- Como la pérdida está ponderada, además de la accuracy global se reportan la **Balanced Accuracy** y el **Macro F1-Score**, que no favorecen a las clases mayoritarias.

---

## 3. Resultados y métricas

### 3.1 Etapa 1: identificador de 48 especies

Fuente: `results/reportes/reporte_identificador_especies.txt`, sobre la **partición de validación estratificada (20 %, n = 3.015)**.

| Métrica | Valor |
|---|---|
| Número de especies | **48** |
| Accuracy global (validación) | **89.12 %** |
| Balanced Accuracy | **88.75 %** |
| Macro F1-Score | **0.8879** |
| Macro Precision / Macro Recall | 0.8911 / 0.8875 |
| Weighted F1-Score | 0.8912 |

**Rendimiento de la clase `Wheat`, la que activa la Etapa 2:**

| Clase | Precision | Recall | F1-Score | Soporte |
|---|---|---|---|---|
| `Wheat` | **1.0000** | **1.0000** | **1.0000** | 60 |

**Especies con menor y mayor F1-Score (validación):**

| Menor F1 | F1 | | Mayor F1 | F1 |
|---|---|---|---|---|
| Yucca (n = 13) | 0.6667 | | **Wheat** | 1.0000 |
| Calathea | 0.7121 | | Poinsettia | 0.9836 |
| Pothos | 0.7500 | | Lily of the valley | 0.9820 |
| Elephant Ear | 0.7603 | | Iron Cross begonia | 0.9808 |
| Ctenanthe | 0.7826 | | African Violet | 0.9771 |

> [!WARNING]
> El F1 = 1.0 de `Wheat` hay que leerlo con cautela. Esas imágenes vienen de **una sola fuente** (fotos de campo de cultivo) muy distinta de las fotos de plantas de interior del resto de clases. Es posible que el modelo distinga en parte el *dominio fotográfico* y no solo la morfología. Además, la Etapa 1 se evaluó **solo con validación interna**, sin un conjunto de test externo.

### 3.2 Etapa 2: especialista en estrés hídrico del trigo (15 clases)

Fuente: `results/reportes/reporte_test_final.txt` y `results/reportes/reporte_roc_auc.txt`, sobre el **conjunto de test independiente (n = 150, 10 por clase)**, que no se usó ni en el K-Fold ni en la selección del modelo.

#### Métricas globales y de eficiencia

| Métrica | Valor |
|---|---|
| Modelo evaluado | `models/mejor_modelo_small_AdamW.pth` |
| Peso en disco | **5.98 MB** |
| **Accuracy (test)** | **86.67 %** (130 / 150) |
| Macro Precision | 0.9057 |
| Macro Recall | 0.8667 |
| **Macro F1-Score** | **0.8539** |
| **ROC-AUC Macro (One-vs-Rest)** | **0.9951** |
| ROC-AUC Micro (One-vs-Rest) | 0.9945 |
| ROC-AUC Macro (One-vs-One) | 0.9951 |
| Latencia media de inferencia | **3.97 ms/imagen (251.6 FPS)**, `batch_size=1`, tras 10 pasadas de calentamiento y con `torch.cuda.synchronize()` cuando hay GPU |

#### Métricas por clase

| Clase | Precision | Recall | F1-Score | ROC-AUC (OvR) | Soporte |
|---|---|---|---|---|---|
| FM-ED | 1.0000 | **0.3000** | **0.4615** | 0.9557 | 10 |
| FM-LD | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 |
| FM-MD | 0.5882 | 1.0000 | 0.7407 | 0.9871 | 10 |
| FM-OM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 |
| FM-SD | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 |
| HF-ED | 1.0000 | **0.4000** | 0.5714 | 0.9957 | 10 |
| HF-LD | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 |
| HF-MD | 0.9091 | 1.0000 | 0.9524 | 1.0000 | 10 |
| HF-OM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 |
| HF-SD | 0.6667 | 1.0000 | 0.8000 | 0.9971 | 10 |
| RJ-ED | 0.8182 | 0.9000 | 0.8571 | 0.9957 | 10 |
| RJ-LD | 1.0000 | 0.6000 | 0.7500 | 0.9993 | 10 |
| RJ-MD | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 |
| RJ-OM | 0.7143 | 1.0000 | 0.8333 | 1.0000 | 10 |
| RJ-SD | 0.8889 | 0.8000 | 0.8421 | 0.9957 | 10 |

#### Análisis de errores (`results/reportes/reporte_errores_test.txt`)

| Tipo de error | Cantidad | Detalle |
|---|---|---|
| **Total de errores** | **20 / 150** | |
| Errores de etapa fenológica (FM ↔ HF ↔ RJ) | **0** | El modelo **nunca confundió la etapa fenológica** |
| Errores de estrés adyacente (±1 nivel) | **12** | HF-ED → HF-SD (×5), RJ-LD → RJ-OM (×4), RJ-SD → RJ-ED (×2), RJ-ED → RJ-SD (×1) |
| Saltos de ±2 niveles | **8** | FM-ED → FM-MD (×7), HF-ED → HF-MD (×1) |

**Interpretación:** el 100 % de los errores ocurre **dentro de la misma etapa fenológica**, y el 60 % (12/20) son niveles de estrés contiguos. Esto indica que el modelo aprendió bien la estructura ordinal del problema. El punto débil es **`FM-ED`** (recall 0.30): en la etapa de madurez, la senescencia natural del cultivo (amarillamiento y secado de hojas y espigas) se parece visualmente al estrés extremo, y 7 de las 10 imágenes se clasificaron como `FM-MD`, varias con confianza > 95 %.

---

## 4. Visualizaciones y explicabilidad

### 4.1 Curvas de entrenamiento de la Etapa 1

![Curvas de pérdida y accuracy del identificador de 48 especies](results/figuras/curvas_identificador_especies.png)

Pérdida (*Weighted Cross-Entropy*) y accuracy de entrenamiento y validación en las 26 épocas ejecutadas. La línea discontinua en la época 5 marca el paso del *warm-up* (backbone congelado, val. acc ≈ 72–73 %) al *fine-tuning* completo, donde la validación sube de golpe por encima del 82 %. Después se estabiliza en ≈ 89 % mientras la accuracy de entrenamiento se acerca al 99 %. Esa brecha muestra cierto sobreajuste, que el *early stopping* (paciencia 7) y la restauración de los mejores pesos según `val_loss` mantienen bajo control.

### 4.2 F1-Score por especie (Etapa 1)

![F1-Score por especie en validación](results/figuras/f1_por_especie.png)

Gráfico de barras horizontales ordenado de menor a mayor F1 por especie. Se usa en lugar de una matriz de confusión de 48×48, que sería ilegible. La barra naranja es `Wheat` (F1 = 1.000) y la línea roja discontinua marca el Macro F1 promedio (0.888). Las especies con F1 más bajo (Yucca, Calathea, Pothos, Elephant Ear, Ctenanthe) son de follaje parecido entre sí (marantáceas, aráceas) o tienen muy pocas imágenes (Yucca, n = 13 en validación).

### 4.3 Matriz de confusión 15×15 (Etapa 2, test)

![Matriz de confusión 15x15 en el conjunto de test](results/figuras/matriz_confusion_test_15x15.png)

Matriz de confusión del especialista sobre las 150 imágenes de test (accuracy 86.67 %). Hay 11 clases con 10/10 aciertos o casi. Todos los errores quedan **dentro de los bloques diagonales de cada etapa fenológica** (FM, HF, RJ), sin confusión entre etapas. Las desviaciones principales son FM-ED → FM-MD (7), HF-ED → HF-SD (5) y RJ-LD → RJ-OM (4).

### 4.4 Curvas ROC One-vs-Rest (Etapa 2, test)

![Curvas ROC One-vs-Rest por etapa fenológica](results/figuras/curvas_roc_test.png)

Curvas ROC One-vs-Rest de las 15 clases, separadas en tres paneles por etapa fenológica (FM, HF, RJ) y coloreadas por nivel de estrés (OM verde, LD azul, MD naranja, SD rojo, ED morado). El ROC-AUC macro es **0.9951** y el micro **0.9945**. La curva más baja es FM-ED (AUC = 0.9557). Que las AUC sean altas mientras el recall de FM-ED es bajo indica que **el modelo sí ordena bien las probabilidades**, y que el problema está en el umbral implícito del `argmax` entre FM-ED y FM-MD, no en una falta de separabilidad.

### 4.5 Explicabilidad con Grad-CAM (Etapa 2)

![Comparativa Grad-CAM de un acierto y un error en test](results/figuras/comparativa_gradcam_test.png)

Mapas de activación **Grad-CAM** (`pytorch-grad-cam`, capa objetivo `modelo.features[-1]`) superpuestos a la imagen original. **Fila superior (acierto):** `RJ-ED_1.jpg`, predicho como RJ-ED con 99.9 %. La activación se concentra en las **hojas curvadas y caídas** del centro de la planta, que es el rasgo morfológico del estrés hídrico. **Fila inferior (error):** `FM-ED_9.jpg`, real FM-ED y predicho FM-MD con 99.8 %. La atención cae en una zona central de espigas secas cuyo color, en madurez, se parece al de niveles de estrés menores. Esto refleja el "solapamiento" visual de la etapa FM.

---

## 5. Estructura del repositorio

```text
MobilnetV3/
├── app_demo.py                             # Demo web (Gradio, puerto 7860) de la cascada Etapa 1 → Etapa 2
├── Dockerfile                              # Imagen base pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime + libgl1/libglib2.0-0
├── requirements.txt                        # pillow, numpy, scikit-learn, grad-cam, opencv-python-headless, matplotlib, seaborn
├── .dockerignore                           # Excluye __pycache__, .git, .vscode y **/*.pth del contexto de build
├── .gitignore                              # Excluye datasets y archivos de pruebas iniciales descartadas
├── README.md
│
├── src/                                    # Scripts (se ejecutan desde la raíz: python src/<script>.py)
│   ├── buscar_duplicados.py                # Auditoría del dataset: duplicados exactos (SHA-256) y visuales (aHash)
│   ├── experimento_kfold.py                # Etapa 2: 5-Fold estratificado, {Small, Large} × {AdamW, SGD}; guarda el mejor .pth en models/
│   ├── entrenar_identificador.py           # Etapa 1: entrenamiento de 48 especies (Warm-up + FT, Weighted CE)
│   ├── evaluar_test_final.py               # Etapa 2: accuracy, classification report, latencia/FPS, peso y matriz 15×15
│   ├── evaluar_roc_auc.py                  # Etapa 2: ROC-AUC macro/micro (OvR), OvO y curvas ROC por etapa fenológica
│   ├── buscar_errores.py                   # Etapa 2: lista y categoriza los errores en test (etapa / ±1 / ±k)
│   └── mapa_calor.py                       # Etapa 2: figura comparativa Grad-CAM (acierto vs. error)
│
├── models/                                 # Modelos entrenados
│   ├── modelo_identificador_especies.pth   # Etapa 1: state_dict MobileNetV3-Small, 48 salidas
│   ├── mejor_modelo_small_AdamW.pth        # Etapa 2: state_dict MobileNetV3-Small, 15 salidas (mejor pliegue del K-Fold)
│   └── clases_especies.json                # Lista ordenada (índice → nombre) de las 48 especies (orden de ImageFolder)
│
├── results/
│   ├── reportes/
│   │   ├── reporte_identificador_especies.txt  # Etapa 1: accuracy, balanced accuracy, macro F1 y classification report (48 clases)
│   │   ├── reporte_test_final.txt              # Etapa 2: accuracy test, peso, latencia y classification report (15 clases)
│   │   ├── reporte_roc_auc.txt                 # Etapa 2: ROC-AUC macro/micro/OvO y AUC por clase
│   │   └── reporte_errores_test.txt            # Etapa 2: detalle de los 20 errores en test y su tipología
│   └── figuras/
│       ├── curvas_identificador_especies.png   # Generada por src/entrenar_identificador.py
│       ├── f1_por_especie.png                  # Generada por src/entrenar_identificador.py
│       ├── matriz_confusion_test_15x15.png     # Generada por src/evaluar_test_final.py
│       ├── curvas_roc_test.png                 # Generada por src/evaluar_roc_auc.py
│       └── comparativa_gradcam_test.png        # Generada por src/mapa_calor.py
│
├── dataset/                                # (no versionado) Etapa 2: estrés hídrico en trigo
│   ├── train/<ETAPA-NIVEL>/                #   300 imágenes (20 × 15 clases), usadas en el K-Fold
│   └── test/<ETAPA-NIVEL>/                 #   150 imágenes (10 × 15 clases), test final independiente
└── dataset_especies/<Especie>/             # (no versionado) Etapa 1: 15.090 imágenes, 48 especies
```

> [!NOTE]
> En la raíz de la copia local también quedan archivos de la prueba inicial descartada (`train_mobilenet.py`, `evaluar_modelo.py`, `modelo.pth`, `curvas_entrenamiento.png`, `matriz_confusion.png`, `reporte_metricas.txt`, un prototipo de 5 clases Sana/Leve/Moderado/Severo/Extremo). Están en `.gitignore` y no forman parte de los resultados finales.

---

## 6. Instalación y uso con Docker

### 6.1 Requisitos

- Docker con soporte para GPU NVIDIA (**NVIDIA Container Toolkit**; en Windows, Docker Desktop con backend WSL 2).
- Driver NVIDIA compatible con **CUDA 12.8**. Según el `Dockerfile`, las GPU RTX serie 50 (Blackwell, `sm_120`) necesitan PyTorch ≥ 2.7 con CUDA 12.8, de ahí la imagen base `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`, que ya incluye `torch` y `torchvision`.
- Los datasets en `./dataset/` y `./dataset_especies/` con la estructura descrita en la sección 2.2.

### 6.2 Construir la imagen

```bash
docker build -t mobilenetv3-vivero .
```

> [!IMPORTANT]
> - El `CMD` por defecto del `Dockerfile` ejecuta `train_mobilenet.py`, que es un **script de la prueba inicial ya descartado**. Indica siempre de forma explícita el script que quieres ejecutar (ver ejemplos abajo).
> - El `.dockerignore` excluye los `**/*.pth` (incluidos los de `models/`), así que los modelos **no se copian a la imagen**. Monta el directorio del proyecto con `-v` para que los scripts puedan leer los modelos y para que los modelos, reportes y figuras generados queden en tu máquina.

En los ejemplos se usa `-v "${PWD}:/app"`, que funciona en **PowerShell**. En Linux/macOS (bash), usa `-v "$(pwd):/app"`.

### 6.3 Entrenamiento (requiere `--gpus all` y `--shm-size=4g`)

Los `DataLoader` de entrenamiento usan `num_workers=2`, y los procesos *worker* se comunican por memoria compartida (`/dev/shm`). El valor por defecto de Docker (64 MB) se queda corto, por eso se usa `--shm-size=4g`.

```powershell
# 0) (Opcional, recomendado) Auditoría de duplicados en ./dataset
docker run --rm -v "${PWD}:/app" mobilenetv3-vivero python src/buscar_duplicados.py

# 1) Etapa 2: validación cruzada 5-Fold y selección de arquitectura/optimizador
#    -> genera models/mejor_modelo_<arq>_<opt>.pth
docker run --rm --gpus all --shm-size=4g -v "${PWD}:/app" mobilenetv3-vivero python src/experimento_kfold.py

# 2) Etapa 1: identificador de 48 especies
#    -> genera models/modelo_identificador_especies.pth, models/clases_especies.json,
#       results/reportes/reporte_identificador_especies.txt y 2 figuras en results/figuras/
docker run --rm --gpus all --shm-size=4g -v "${PWD}:/app" mobilenetv3-vivero python src/entrenar_identificador.py
```

### 6.4 Evaluación de la Etapa 2 en test

```powershell
docker run --rm --gpus all -v "${PWD}:/app" mobilenetv3-vivero python src/evaluar_test_final.py   # results/reportes/reporte_test_final.txt + results/figuras/matriz_confusion_test_15x15.png
docker run --rm --gpus all -v "${PWD}:/app" mobilenetv3-vivero python src/evaluar_roc_auc.py      # results/reportes/reporte_roc_auc.txt + results/figuras/curvas_roc_test.png
docker run --rm --gpus all -v "${PWD}:/app" mobilenetv3-vivero python src/buscar_errores.py       # results/reportes/reporte_errores_test.txt
docker run --rm --gpus all -v "${PWD}:/app" mobilenetv3-vivero python src/mapa_calor.py           # results/figuras/comparativa_gradcam_test.png
```

> [!TIP]
> Todos los scripts usan `torch.device("cuda" if torch.cuda.is_available() else "cpu")`, así que también corren sin `--gpus all`, aunque más lento. La latencia de 3.97 ms reportada corresponde a la ejecución con GPU.

### 6.5 Demo interactiva de la cascada (`app_demo.py`)

`app_demo.py` levanta una interfaz **Gradio** en `0.0.0.0:7860`. Carga ambos modelos y `models/clases_especies.json`, y muestra el **Top-3 de especies**, el **Top-3 de clases de estrés** (solo para trigo) y un resumen con la etapa fenológica y el estado hídrico. Un *slider* ajusta el umbral de confianza para activar la Etapa 2 (0.30–0.95, por defecto 0.70).

> [!WARNING]
> `gradio` **no aparece en `requirements.txt`**. Agrégalo a ese archivo y reconstruye la imagen, o instálalo al arrancar el contenedor como en el ejemplo:

```powershell
docker run --rm --gpus all -p 7860:7860 -v "${PWD}:/app" mobilenetv3-vivero sh -c "pip install --no-cache-dir gradio && python app_demo.py"
```

Luego abre http://localhost:7860 en el navegador.

### 6.6 Ejecución local sin Docker (alternativa)

```bash
pip install torch torchvision   # versión compatible con tu CUDA (ver https://pytorch.org/get-started/locally/)
pip install -r requirements.txt gradio
python src/entrenar_identificador.py
```

---

## 7. Limitaciones y trabajo futuro

### Limitaciones

1. **Cambio de dominio (*domain shift*).** Las imágenes de trigo del dataset de estrés hídrico son de **campo abierto** (densidad de siembra, suelo y luz natural de parcela), mientras que el sistema está pensado para **maceta / vivero** (plantas aisladas, sustrato, fondos de invernadero e iluminación artificial). Los resultados en test (86.67 %) se obtuvieron **dentro del mismo dominio de origen** y no garantizan el mismo rendimiento en fotos reales de vivero. Pasa lo mismo con la Etapa 1, cuyas especies ornamentales vienen de fotos web heterogéneas.
2. **Sensibilidad a fondos recargados al redimensionar a 224×224.** El preprocesamiento aplica `Resize((224, 224))` a la **imagen completa**, sin recorte previo y deformando la relación de aspecto. Cuando la planta ocupa una fracción pequeña del encuadre o el fondo tiene mucha información (otras plantas, estructuras, macetas, etiquetas), los detalles finos que importan (**curvatura y enrollamiento foliar**) quedan con muy pocos píxeles, y el modelo puede fijarse en el contexto en vez de la planta.
3. **Etapa 2 entrenada con pocos datos.** Solo hay 300 imágenes de entrenamiento (20 por clase), y el modelo final es el **mejor pliegue individual** del K-Fold (entrenado con ≈ 240 imágenes), no un modelo re-entrenado con todo el conjunto de entrenamiento.
4. **Confusión ordinal en estrés extremo.** `FM-ED` (recall 0.30) y `HF-ED` (recall 0.40) se confunden con niveles inferiores, probablemente porque la senescencia propia de las etapas tardías se parece visualmente al estrés severo.
5. **Etapa 1 sin test externo y posible atajo en `Wheat`.** Las métricas de la Etapa 1 vienen de una validación interna del 20 %, y la clase `Wheat` proviene de una sola fuente de imágenes muy distinta del resto (ver advertencia de la sección 3.1).
6. **Alcance acotado.** El sistema **no** detecta enfermedades, plagas ni deficiencias nutricionales, y la Etapa 2 solo existe para trigo.

### Trabajo futuro

- **Etapa 0 de detección y recorte previo.** Agregar al inicio un detector ligero (p. ej. un detector de objetos de una sola etapa, o un segmentador de planta/maceta) que localice la planta, recorte su *bounding box* con margen y entregue esa región a la Etapa 1. Así se reduce el ruido del fondo, se conserva la resolución de las hojas y se mitiga parte del cambio de dominio.
- **Datos propios de vivero.** Capturar y etiquetar un conjunto en maceta/vivero para hacer *fine-tuning* de dominio y tener un test realmente representativo del uso final.
- **Re-entrenamiento final** de la Etapa 2 con las 300 imágenes de entrenamiento usando los hiperparámetros ganadores, y reporte de media ± desviación del K-Fold.
- **Enfoque ordinal**, con pérdidas que penalicen según la distancia de severidad (p. ej. regresión ordinal o CORAL), y **calibración de probabilidades** (*temperature scaling*) para fijar con más fundamento el umbral de activación de la Etapa 2.
- **Despliegue embebido.** Exportar a ONNX / TorchScript, cuantizar a INT8 y medir la latencia en el hardware de destino (p. ej. Raspberry Pi), no solo en GPU de escritorio.
- Ampliar la Etapa 2 a otras especies del vivero.

---

## 8. Referencias y datasets

> Plantilla para completar. Reemplaza cada marcador por la referencia en el formato de citación del informe (APA/IEEE).

**Arquitectura y frameworks**

- Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., … Adam, H. (2019). *Searching for MobileNetV3*. ICCV 2019. [PENDIENTE: insertar link]
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019. [PENDIENTE: insertar link]
- TorchVision: modelos pre-entrenados (`mobilenet_v3_small`, `MobileNet_V3_Small_Weights.DEFAULT`). [PENDIENTE: insertar link]
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization* (AdamW). ICLR 2019. [PENDIENTE: insertar link]
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017. [PENDIENTE: insertar link]
- Librería `pytorch-grad-cam` (paquete `grad-cam`). [PENDIENTE: insertar link]
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12. [PENDIENTE: insertar link]

**Datasets**

- *House Plant Species* (47 especies ornamentales/de interior usadas en la Etapa 1). [PENDIENTE: insertar link]
- *Dataset de estrés hídrico en trigo* (15 clases: etapas RJ/HF/FM × niveles OM/LD/MD/SD/ED; Etapa 2 y clase `Wheat` de la Etapa 1). [PENDIENTE: insertar link]
- Publicación original asociada al dataset de trigo (definición de etapas fenológicas y niveles de sequía). [PENDIENTE: insertar link]

**Otros**

- Docker image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`. [PENDIENTE: insertar link]
- Gradio (interfaz de la demo). [PENDIENTE: insertar link]
