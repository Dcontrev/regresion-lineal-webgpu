# Regresión Lineal Vectorizada en WebGPU — Proyecto Final M01 ML 2026-B

**Autor:** David Contreras Vizcaino — Matrícula M261131050 — Aprendizaje Automático (MPIA0101) — M261131050@gamadero.tecnm.mx

**Paso 1 (este repositorio):** aquí implementamos la regresión lineal
vectorizada con descenso de gradiente en WebGPU/WGSL, con su interfaz
en el navegador y generación de datos sintéticos. **Paso 2 (incluido):**
el baseline en Python y un benchmark reproducible contra el que
comparamos WebGPU (ver `benchmark.md`). El paso 3, el artículo LNCS,
vendrá después y reutilizará este código y estos datos.

## Paso 2 — Baseline Python y benchmark (resumen)

- `baseline_python.py`: descenso de gradiente en Python, con la misma
  fórmula y los mismos datos. Usa **TensorFlow si está instalado**
  (gradiente manual con `tf.matmul`); si no, **NumPy fp32 como fallback
  documentado**. En la VM donde corrimos el benchmark se usó NumPy,
  porque TF no estaba instalado.
- `benchmark.py`: rejilla N = 1 000 / 10 000 / 100 000 (100 épocas) y
  1 000 000 (50 épocas, D=2/10/20) × D = 2/10/20/100, 3 repeticiones
  por caso (seeds 42/43/44). Los resultados reales están en
  `results_python.csv`, `results_summary.md` y en las gráficas de
  `results/`.
- **Convergencia:** los 45 entrenamientos llegaron a MSE ≈ 0.010
  (σ²) y R² > 0.99. Tiempos de referencia (ms/época): N=10 000, D=10 →
  0.17 ms; N=100 000, D=100 → 69.20 ms; N=1 000 000, D=20 → 130.19 ms.
- **No medido aquí:** N=1 000 000, D=100 (404 MB de matriz, fuera de
  la RAM de esta VM) ni los tiempos WebGPU/TF.js — sus columnas en
  `results_summary.md` están vacías a propósito. David las llena con
  el prototipo (botón "Copiar fila CSV" en la página) y con
  `tfjs_benchmark.js`. El protocolo completo está en `benchmark.md`.

## Fórmula

```
theta := theta - (alpha / m) * X^T (X theta - y)      fp32
```

`m = N`. `X` es la matriz aumentada `N x (D+1)`: las `D` características
más una columna de 1s (intercepto). `theta` tiene longitud `D+1`.

## Cómo correrlo

Requisitos: **Chrome o Edge 113+** (o un navegador Chromium con WebGPU
habilitado) en una máquina con GPU. No hace falta instalar nada: no hay
dependencias de npm.

```bash
# 1. Servir la carpeta (los módulos ES y el fetch de los shaders
#    NO funcionan abriendo index.html con doble clic / file://)
python3 -m http.server 8000
#    o bien:  npm run serve

# 2. Abrir en el navegador:
#    http://localhost:8000/
```

3. Configurar N, D, α, épocas y seed, y pulsar **Entrenar en WebGPU**.
4. Si el navegador no soporta WebGPU, la página muestra un mensaje claro
   de error y deshabilita el botón de entrenar.

## Qué mide y muestra la interfaz

- **Warm-up:** tiempo de compilación del módulo WGSL + creación de los
  4 compute pipelines (se mide al cargar la página).
- **Transferencia CPU → GPU:** tiempo de `queue.writeBuffer` de X, y,
  θ inicial y params, esperando a `queue.onSubmittedWorkDone()`.
- **Tiempo por época (ms)** y tiempo total, medidos con
  `performance.now()` alrededor del envío de los comandos y la espera
  a `onSubmittedWorkDone()`.
- **MSE por época** (gráfica y listado) y **MSE / R² finales**.
- **θ final vs. θ verdadero**, con el error por parámetro.

## Estructura de archivos

```
proyecto-final-webgpu/
├── README.md               # este archivo
├── verification.md         # resultados de la verificación en Python
├── verification.py         # verificación NumPy (sin TensorFlow)
├── baseline_python.py      # baseline Python, Paso 2 (TF si existe, si no NumPy)
├── benchmark.py            # benchmark reproducible, Paso 2
├── plot_results.py         # gráficas desde results_python.csv
├── tfjs_benchmark.js       # protocolo TensorFlow.js (sin resultados)
├── benchmark.md            # documento del Paso 2
├── results_python.csv      # 45 filas reales (una por repetición)
├── results_summary.md      # tabla agregada + comparativa (WebGPU/TF.js vacías)
├── results_webgpu_tfjs_template.csv  # plantilla para David
├── results/                # mse_history.csv + 3 gráficas PNG
├── package.json            # scripts: serve / verify / baseline / benchmark / plot
├── .gitignore
├── index.html              # interfaz ligera (controles + resultados + fila CSV)
└── src/
    ├── shaders.wgsl        # 4 compute shaders: predict, gradient,
    │                       #   mse_partial, update (fp32)
    ├── data.js             # datos sintéticos con semilla fija (mulberry32)
    └── main.js             # pipeline WebGPU: buffers, bind groups,
                            #   bucle de entrenamiento, métricas
```

## Arquitectura (WGSL)

Trabajamos con un solo módulo WGSL y **un conjunto compartido de 8
bindings** (ver `src/shaders.wgsl`), con un layout explícito en
`src/main.js`:

| binding | buffer | uso |
|---|---|---|
| 0 | X (N×d, fp32) | storage, read |
| 1 | θ (d) | storage, read_write |
| 2 | y_pred (N) | storage, read_write |
| 3 | y (N) | storage, read |
| 4 | residual (N) | storage, read_write |
| 5 | grad (d) | storage, read_write |
| 6 | partials (⌈N/256⌉) | storage, read_write |
| 7 | params (N, d, α) | uniform |

Kernels:

1. **`predict`** — un hilo por instancia: `y_pred[i] = dot(X[i,:], θ)`,
   `residual[i] = y_pred[i] - y[i]`.
2. **`gradient`** — un workgroup (256 hilos) por parámetro `j`:
   `grad[j] = (1/N)·Σᵢ X[i,j]·residual[i]`, con reducción en árbol en
   memoria compartida de workgroup.
3. **`mse_partial`** — un workgroup por bloque de 256 instancias, con
   reducción en memoria compartida; el host suma las
   `⌈N/256⌉` parciales y divide por N.
4. **`update`** — un hilo por parámetro: `θ[j] -= α·grad[j]`
   (el factor `1/N` ya está en `grad`).

No usamos TensorFlow, ONNX Runtime, Brain.js ni ninguna librería de ML
de alto nivel para los cálculos en GPU. Solo WebGPU nativo + JS puro.

## Datos sintéticos

`src/data.js` (misma especificación que `verification.py`):

- `X ~ N(0, 1)`, `y = X_aug · θ_true + N(0, 0.1²)`
- `θ_true[j] = ((j % 5) - 2) * 0.7` (j = 0..D-1), intercepto = 2.0
- RNG con semilla fija (mulberry32, seed por defecto 42): mismo seed
  ⇒ mismos datos. N = 10³, 10⁴, 10⁵, 10⁶; D = 2 a 100.

## Verificación

`python3 verification.py` (NumPy, sin TensorFlow) replica la misma
fórmula y los mismos datos, y comprueba: gradiente por diferencias
finitas, convergencia del MSE, R² final y cercanía de θ a la solución
de mínimos cuadrados. Los resultados están en `verification.md`.

## Limitaciones conocidas

- **WebGPU no se ejecutó en el entorno donde se escribió este código:**
  no hay GPU ni navegador con WebGPU en esa máquina, y no hay validador
  WGSL instalado (naga/tint). Revisamos el código WGSL a mano y la
  sintaxis JS se comprobó con `node --check`; la compilación de los
  shaders y el entrenamiento en GPU deben probarse en la máquina de
  David (Chrome/Edge con WebGPU). Ver `verification.md`.
- **El benchmark contra TensorFlow en Python está en el Paso 2**
  (`benchmark.md`, `results_python.csv`): NumPy fp32 como baseline
  medido de verdad. Los tiempos **WebGPU y TensorFlow.js** siguen sin
  medirse: deben tomarse en la máquina de David (ver `benchmark.md`).
  No hay resultados de speedup en este repositorio todavía.
- El coste por época es O(N·D). Para N = 10⁶ y D = 100, conviene empezar
  con pocas épocas (p. ej. 10) para medir el tiempo por época antes de
  lanzar 100 épocas.
- El MSE se lee de la GPU cada época (copia de `⌈N/256⌉` parciales).
  Es una transferencia pequeña, pero añade sincronización por época;
  lo dejamos así a propósito, para poder graficar la convergencia.
- `adapter.info` puede no existir en navegadores antiguos; el código
  lo maneja con encadenamiento opcional.
