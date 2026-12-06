# Benchmark — Paso 2 (baseline Python y protocolo comparativo)

Proyecto Final M01 ML 2026-B: Implementación Vectorizada de Regresión
Lineal en WebGPU y Evaluación de Rendimiento frente a TensorFlow.

## Qué se hizo

En este paso montamos el baseline en Python y corrimos el benchmark
reproducible con **exactamente la misma fórmula y los mismos datos**
que en el Paso 1 (WebGPU/WGSL):

```
theta := theta - (alpha / m) * X^T (X theta - y)      fp32, alpha = 0.1
X ~ N(0,1),  y = X_aug · theta_true + N(0, 0.1^2)
theta_true[j] = ((j % 5) - 2) * 0.7,  intercepto = 2.0,  seed 42/43/44
```

## Entorno exacto donde se midió

| | |
|---|---|
| Máquina | VM Linux (htch-runtime), 4 núcleos de CPU, sin GPU |
| CPU | AMD EPYC 9D25 126-Core Processor (4 vCPU asignadas) |
| RAM | 7.7 GiB totales (durante el benchmark: ~0.5–2.5 GiB libres) |
| SO | Linux 7.0.0-44-generic, x86_64 |
| Python | 3.12.3 |
| TensorFlow | **2.22.0 (tensorflow-cpu)**, instalado en `~/.venv-tf`, Keras 3.16.0, NumPy 2.5.5 dentro de ese venv |
| NumPy (baseline) | 1.26.4 (Python del sistema) y 2.5.5 (venv de TF); ambos fp32 con BLAS |
| PyTorch | **No instalado ni medido** (ver abajo) |
| Navegador / WebGPU | No disponible en esta VM: sin GPU ni navegador con WebGPU |

### Sobre la instalación de TensorFlow

El primer intento fue en `/tmp/venv-tf` y **falló**: `/tmp` es un
tmpfs de solo 512 MB y pip se quedó sin espacio (`OSError: [Errno 28]
No space left on device`). Lo volvimos a intentar en `~/.venv-tf`
(disco de 150 GB, 149 GB libres) y esta vez **sí funcionó**: `pip install
tensorflow-cpu` instaló TensorFlow 2.22.0 y `import tensorflow`
confirma la versión con `GPUs: []` (CPU solamente). El venv ocupa
1.6 GB y NO forma parte del repositorio: para reproducirlo en otra
máquina basta `python3 -m venv .venv && pip install -r requirements.txt`.

En esta VM decidimos no instalar PyTorch (otra rueda de ~800 MB en el mismo
entorno de RAM limitada); `train_torch.py` ya está listo con la misma
fórmula y gradiente manual, y termina con un mensaje claro si PyTorch
no está presente. No se reporta ningún tiempo de PyTorch.

## Metodología

- **Rejilla:** N = 1 000, 10 000, 100 000 (100 épocas) y 1 000 000
  (50 épocas, D = 2/10/20) × D = 2, 10, 20, 100.
  15 casos × 3 repeticiones (seeds 42, 43, 44) × 2 backends
  (TensorFlow y NumPy) = **90 entrenamientos medidos**, 83 s en total.
- **Warm-up:** 3 épocas sin medir antes de cada entrenamiento
  (compilación de grafo en TF, ~6–124 ms según el caso; en NumPy
  < 1 ms en casos pequeños, hasta ~114 ms en N=10⁶, D=20).
- **Tiempo por época:** el tiempo total cronometrado entre las épocas, con
  `time.perf_counter()` alrededor del bucle (sin contar la generación de
  datos ni la solución cerrada).
- **Gradiente:** lo escribimos a mano en ambos backends (`tf.matmul` /
  `GradientTape` sobre MSE/2 en TF; `X.T @ resid / N` en NumPy).
  No usamos ningún optimizador de alto nivel (nada de Adam/SGD de
  Keras): la única diferencia entre backends es la librería que
  ejecuta las multiplicaciones de matrices.
- **Referencia:** la solución cerrada por mínimos cuadrados
  (`np.linalg.lstsq`, float64) en todos los casos; se reportan
  `max|θ−θ_lstsq|` y el MSE de mínimos cuadrados.
- **Transferencia CPU↔GPU:** no aplica en CPU (0.0); en WebGPU
  se mide en el prototipo del Paso 1 y se llenará en la tabla vacía.

### Corrección importante: 20 épocas no bastan para N = 10⁶

La primera corrida usó 20 épocas para N = 10⁶ y **no convergió**:
MSE final 0.06–0.19 y R² 0.975–0.990. Al subir a 50 épocas, los mismos casos
llegan a MSE ≈ 0.010 y R² > 0.995. Por eso la rejilla final usa
50 épocas para N = 10⁶. Lo que nos llevamos para el artículo: el número de
épocas hay que fijarlo por convergencia, no por N; con 20 épocas solo se mide
tiempo, no precisión.

### Caso omitido

N = 1 000 000, D = 100: la matriz X es de ~404 MB (10⁶ × 101 × 4 B)
y no cabe con seguridad en la RAM de esta VM. Lo dejamos registrado como
`omitido` en `results/results.csv` (no inventado, no medido).

## Resultados reales (medias de 3 repeticiones)

La tabla completa está en `results/summary.csv`; el detalle por repetición en
`results/results.csv`; la historia del MSE en `results/mse_history.csv`, y las
gráficas en `plots/`.

### Tiempo por época (ms) — media ± std

| N | D | épocas | NumPy (ms/época) | TensorFlow CPU (ms/época) | TF / NumPy |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 2 | 100 | 0.016 ± 0.000 | 1.292 ± 0.030 | 83× más lento |
| 1,000 | 10 | 100 | 0.022 ± 0.001 | 1.479 ± 0.078 | 68× |
| 1,000 | 20 | 100 | 0.022 ± 0.001 | 1.739 ± 0.387 | 78× |
| 1,000 | 100 | 100 | 0.038 ± 0.004 | 2.150 ± 0.627 | 56× |
| 10,000 | 2 | 100 | 0.038 ± 0.002 | 1.537 ± 0.073 | 41× |
| 10,000 | 10 | 100 | 0.098 ± 0.002 | 1.798 ± 0.029 | 18× |
| 10,000 | 20 | 100 | 0.134 ± 0.015 | 1.820 ± 0.081 | 14× |
| 10,000 | 100 | 100 | 0.208 ± 0.038 | 3.450 ± 0.310 | 17× |
| 100,000 | 2 | 100 | 0.369 ± 0.008 | 2.736 ± 0.068 | 7.4× |
| 100,000 | 10 | 100 | 1.202 ± 0.039 | 4.351 ± 0.139 | 3.6× |
| 100,000 | 20 | 100 | 3.950 ± 0.288 | 5.062 ± 0.887 | 1.3× |
| 100,000 | 100 | 100 | 9.356 ± 2.321 | 7.273 ± 0.082 | 0.78× (TF más rápido) |
| 1,000,000 | 2 | 50 | 8.576 ± 2.273 | 12.219 ± 1.057 | 1.4× |
| 1,000,000 | 10 | 50 | 16.442 ± 2.126 | 12.652 ± 0.460 | 0.77× (TF más rápido) |
| 1,000,000 | 20 | 50 | 48.422 ± 2.000 | 15.230 ± 0.973 | 0.32× (TF 3.2× más rápido) |

### Precisión final (misma en ambos backends, misma fórmula)

| N | D | MSE final (media) | R² final | max\|θ−θ_lstsq\| |
|---:|---:|---:|---:|---:|
| 1,000 | 2 | 0.010018 | 0.9959 | 0.00005 |
| 1,000 | 10 | 0.009741 | 0.9990 | 0.00008 |
| 1,000 | 20 | 0.010077 | 0.9995 | 0.00016 |
| 1,000 | 100 | 0.009725 | 0.9999 | 0.00269 |
| 10,000 | 2 | 0.010092 | 0.9959 | 0.00004 |
| 10,000 | 10 | 0.010073 | 0.9990 | 0.00004 |
| 10,000 | 20 | 0.009979 | 0.9995 | 0.00005 |
| 10,000 | 100 | 0.010021 | 0.9999 | 0.00011 |
| 100,000 | 2 | 0.009983 | 0.9960 | 0.00004 |
| 100,000 | 10 | 0.010004 | 0.9990 | 0.00004 |
| 100,000 | 20 | 0.009961 | 0.9995 | 0.00004 |
| 100,000 | 100 | 0.009982 | 0.9999 | 0.00004 |
| 1,000,000 | 2 | 0.010094 | 0.9959 | 0.00751 |
| 1,000,000 | 10 | 0.010185 | 0.9990 | 0.00748 |
| 1,000,000 | 20 | 0.010322 | 0.9995 | 0.00747 |

**Los 90 entrenamientos convergieron** a MSE ≈ 0.010 (≈ σ²,
el ruido irreducible) y R² > 0.99. Los MSE finales de TensorFlow y
NumPy coinciden hasta la 6ª cifra decimal en cada caso (misma
fórmula, mismos datos): entre backends cambia solo el tiempo,
no la precisión. En N = 10⁶, `max|θ−θ_lstsq|` ≈ 0.0075 es mayor que en
los casos pequeños (≈ 0.00004) porque 50 épocas aún no llegan del
todo a la solución cerrada, aunque el MSE ya está en σ²; con 100
épocas ese error bajaría, a costa del doble de tiempo.

## Lectura de los resultados (para el artículo, Paso 3)

1. **TensorFlow eager tiene un piso de ~1.3–1.8 ms por época**
   (overhead de `GradientTape` + lanzamiento de ops), visible en
   todos los casos con N ≤ 10⁴: ahí NumPy es 14–83× más rápido.
   No es que NumPy "gane" en cómputo: el problema es tan
   pequeño que el overhead domina.
2. **El cruce ocurre en N·D ≈ 10⁷.** En N = 10⁵, D = 100 y en
   N = 10⁶, D = 10/20, TensorFlow CPU ya es más rápido que NumPy
   (hasta 3.2× en N = 10⁶, D = 20), porque sus kernels BLAS
   paralelizados amortizan el overhead.
3. **NumPy escala linealmente con N·D** (ver `plots/tiempo_vs_N.png`:
   pendiente ≈ 1 en escala log-log), tal como predice el coste O(N·D)
   por época. TensorFlow escala peor en pequeño y mejor en grande.
4. **El warm-up de TF (6–124 ms)** es despreciable frente a 100 épocas
   en casos grandes, pero domina el tiempo total en casos pequeños
   (N = 10³, 100 épocas ≈ 130 ms de cómputo + ~12 ms de warm-up).
5. Esto anticipa el resultado clave que debe medir WebGPU: el
   **punto de quiebre** no es solo "GPU vs CPU", sino "overhead de
   lanzamiento + transferencia vs cómputo O(N·D)". WebGPU tiene su
   propio overhead (compilación de shaders, `writeBuffer`, sincronización
   por época para leer el MSE), así que el cruce con TF/NumPy hay que
   medirlo caso por caso, no asumirlo.

## Tabla plantilla para WebGPU y TensorFlow.js (VACÍA — la llena David)

`results_webgpu_tfjs_template.csv` tiene las filas para N = 10³/10⁴/
10⁵/10⁶ × D = 2/10/20/100 en WebGPU, y para TF.js (backends WebGPU y
WebGL) en N = 10³/10⁴/10⁵, D = 10. **Ningún número de WebGPU ni de
TF.js se ha medido todavía: no hay speedup en este repositorio.**
El prototipo del Paso 1 ya incluye un botón "Copiar fila CSV" para
pegar cada medición en esa plantilla, y `tfjs_benchmark.js` es el
protocolo (esqueleto) para TF.js en el navegador.

| N | D | épocas | WebGPU ms/época | TF.js WebGPU ms/época | TF.js WebGL ms/época | TF Python ms/época (esta VM) | Speedup S = T_ref / T_webgpu |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 10 | 100 | | | | 1.479 | |
| 10,000 | 10 | 100 | | | | 1.798 | |
| 100,000 | 10 | 100 | | | | 4.351 | |
| 1,000,000 | 10 | 50 | | | | 12.652 | |
| 1,000,000 | 20 | 50 | | | | 15.230 | |

(Filas completas en `results_webgpu_tfjs_template.csv`.)

## Cómo reproducirlo

```bash
# 1. Entorno (en la máquina de David; en esta VM ya existe ~/.venv-tf)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # numpy, matplotlib, tensorflow-cpu

# 2. Un caso rápido (TensorFlow, de verdad)
python3 train_tf.py --n 10000 --d 10 --epochs 100
#    Sin TensorFlow instalado, el script lo dice y no inventa tiempos.
#    El baseline NumPy equivalente: python3 train_numpy.py --n 10000 --d 10

# 3. Benchmark completo (TensorFlow + NumPy, 90 entrenamientos, ~85 s)
python3 run_benchmark.py --backend all
#    Solo NumPy:  python3 run_benchmark.py --backend numpy
#    Solo TF:     python3 run_benchmark.py --backend tensorflow
#    Prueba corta: python3 run_benchmark.py --quick

# 4. Gráficas
python3 plot_results.py
```

## Archivos de este directorio

```
benchmark/
├── benchmark.md              # este documento
├── generate_data.py          # datos sintéticos, misma especificación que el Paso 1
├── train_tf.py               # baseline TensorFlow (gradiente manual, fp32)
├── train_torch.py            # baseline PyTorch (listo, no ejecutado aquí)
├── train_numpy.py            # baseline NumPy fp32 (verificado, ejecutado)
├── run_benchmark.py          # rejilla completa -> results/
├── plot_results.py           # gráficas desde results/results.csv
├── tfjs_benchmark.js         # protocolo TF.js (pendiente, sin resultados)
├── requirements.txt          # numpy, matplotlib, tensorflow-cpu
├── results_webgpu_tfjs_template.csv  # plantilla VACÍA para David
├── results/
│   ├── results.csv           # 90 filas ok + 1 omitida (N=1e6, D=100)
│   ├── summary.csv           # medias por caso (N, D, backend)
│   └── mse_history.csv       # MSE por época, N=10000, D=10, seed 42
└── plots/
    ├── tiempo_vs_N.png       # ms/época vs N, paneles NumPy / TF
    ├── tiempo_vs_D.png       # ms/época vs D, paneles NumPy / TF
    └── mse_vs_epoca.png      # convergencia del MSE
```

## Pendiente (para David, en su máquina)

- **WebGPU:** correr el prototipo del Paso 1 en Chrome/Edge con GPU
  y llenar `results_webgpu_tfjs_template.csv` (eso da el speedup real).
- **TensorFlow.js:** correr `tfjs_benchmark.js` en el navegador
  (backends WebGPU y WebGL) y llenar la misma plantilla.
- **PyTorch:** opcional — `pip install torch` y
  `python3 train_torch.py --n 10000 --d 10`; o
  `python3 run_benchmark.py --backend torch` (el script lo detecta).
- **CUDA:** si la máquina tiene GPU NVIDIA, instalar `tensorflow`
  (no `tensorflow-cpu`) y repetir el benchmark: los tiempos de TF
  cambiarán y el punto de quiebre con WebGPU también.
- **N = 10⁶, D = 100:** medirlo en una máquina con más RAM (o con
  50 épocas y cuidado con la memoria: X son ~404 MB en fp32).
