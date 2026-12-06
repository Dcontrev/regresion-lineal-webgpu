# Benchmark — Paso 2 (baseline Python y protocolo comparativo)

## Qué se hizo

Implementamos el baseline en Python (`baseline_python.py`) y corrimos el
benchmark reproducible (`benchmark.py`) con **exactamente la misma fórmula
y los mismos datos** que en el Paso 1 (WebGPU/WGSL):

```
theta := theta - (alpha / m) * X^T (X theta - y)      fp32, alpha = 0.1
X ~ N(0,1),  y = X_aug · theta_true + N(0, 0.1²)
theta_true[j] = ((j % 5) - 2) * 0.7,  intercepto = 2.0,  seed 42/43/44
```

## Qué librería se usó realmente

**NumPy 1.26.4 (fp32, BLAS), Python 3.12.3.** TensorFlow **no estaba
instalado** en la VM donde corrimos el benchmark y decidimos no
instalarlo: la rueda de TensorFlow pesa ~500 MB y esa máquina tenía
menos de 200 MB de RAM libre, así que la instalación no era viable.
El código de `baseline_python.py` sí incluye la ruta TensorFlow
(`train_tensorflow`, gradiente manual con `tf.matmul`, sin optimizador
de alto nivel): si David instala TensorFlow en su máquina
(`pip install tensorflow`) y corre
`python3 baseline_python.py --backend tensorflow`, usará TensorFlow de
verdad; si no está instalado, el mensaje de error lo dice claro y el
fallback es NumPy. Matemáticamente el resultado es el mismo: misma
fórmula, mismos datos, fp32. La solución cerrada (`np.linalg.lstsq`) se
incluye como referencia en todos los casos hasta N=100 000.

## Rejilla medida

| | |
|---|---|
| N | 1 000, 10 000, 100 000 (100 épocas) y 1 000 000 (50 épocas, D=2/10/20) |
| D | 2, 10, 20, 100 |
| Repeticiones | 3 por caso (seeds 42, 43, 44), media ± std |
| Warm-up | 3 épocas sin contar, antes de medir |

Total: 15 casos × 3 repeticiones = 45 entrenamientos, ≈67 s en esta VM
(4 CPU, sin GPU).

## Resultados reales (resumen)

La tabla completa está en `results_summary.md`; el detalle por
repetición, en `results_python.csv`; y las gráficas, en `results/`.

| N | D | épocas | ms/época (media) | MSE final | R² final |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 2 | 100 | 0.02 | 0.010018 | 0.995936 |
| 1,000 | 10 | 100 | 0.02 | 0.009741 | 0.999043 |
| 1,000 | 20 | 100 | 0.04 | 0.010077 | 0.999505 |
| 1,000 | 100 | 100 | 0.14 | 0.009725 | 0.999901 |
| 10,000 | 2 | 100 | 0.10 | 0.010092 | 0.995871 |
| 10,000 | 10 | 100 | 0.17 | 0.010073 | 0.998983 |
| 10,000 | 20 | 100 | 0.29 | 0.009979 | 0.999491 |
| 10,000 | 100 | 100 | 1.32 | 0.010021 | 0.999898 |
| 100,000 | 2 | 100 | 1.02 | 0.009983 | 0.995956 |
| 100,000 | 10 | 100 | 3.97 | 0.010004 | 0.998982 |
| 100,000 | 20 | 100 | 8.98 | 0.009961 | 0.999492 |
| 100,000 | 100 | 100 | 69.20 | 0.009982 | 0.999899 |
| 1,000,000 | 2 | 50 | 10.73 | 0.010094 | 0.995902 |
| 1,000,000 | 10 | 50 | 57.65 | 0.010185 | 0.998962 |
| 1,000,000 | 20 | 50 | 130.19 | 0.010322 | 0.999474 |

**Convergencia verificada:** en los 45 entrenamientos, el MSE final
quedó en ≈ 0.010 (σ² = 0.01, el ruido irreducible) y R² > 0.99, con θ
cerca de la solución de mínimos cuadrados (max|θ − θ_lstsq| ≤ 0.0034 en
N ≤ 100 000; en N=1 000 000 no calculamos lstsq para no duplicar
memoria, y comparamos con θ_true: max|θ − θ_true| ≈ 0.0074–0.0076).
Ningún caso falló ni necesitó ajustar alpha: α=0.1 funcionó en toda la
rejilla. El caso N=1 000 000, D=20 con 50 épocas queda un poco menos
convergido (MSE 0.01032 frente a 0.010) — con 100 épocas bajaría a
≈0.010, como los demás; lo documentamos, no lo ocultamos.

**Lectura del tiempo:** los ms/época crecen ~linealmente con N·D, tal
como predice el coste O(N·D) por época. Con N=1 000, D=100 el tiempo
está dominado por overhead (0.14 ms/época); con N=100 000, D=100 ya son
~69 ms/época. Esa es la línea base contra la que WebGPU debe
compararse: el punto de quiebre es el N donde WebGPU pasa a ser más
rápido que estos números. (Los tiempos varían un poco entre corridas
por la carga del sistema; los valores de MSE/R² son deterministas con
semilla fija.)

## Casos no medidos aquí (y por qué)

- **N=1 000 000, D=100:** lo omitimos en esta VM. X_aug fp32 = 1e6 × 101 ×
  4 B ≈ 404 MB; la VM tenía ~190 MB de RAM libre (+1 GB de swap).
  Correrlo aquí entraría en swap u OOM. David debe medirlo en su
  máquina (100 épocas, o 20 para una primera medida).
- **TensorFlow (Python) y TensorFlow.js:** no los medimos aquí (TF no
  instalado; TF.js corre en el navegador de David). Sus columnas en
  `results_summary.md` están vacías a propósito. **No se inventó
  ningún tiempo ni speedup.**

## Cómo correrlo (David, en su máquina)

```bash
python3 baseline_python.py                 # caso demo N=10000, D=10
python3 baseline_python.py --backend tensorflow   # si instaló TF
python3 benchmark.py                       # rejilla completa
python3 benchmark.py --quick               # solo N<=10000
python3 plot_results.py                    # regenera results/*.png
```

## Cómo llenar las columnas de WebGPU (Paso 1, en su navegador)

1. Servir la carpeta y abrir `http://localhost:8000/` en Chrome/Edge
   (ver README.md).
2. Para cada fila de `results_webgpu_tfjs_template.csv`, poner los
   mismos N, D, α=0.1, épocas y seed=42 en la página y pulsar
   **Entrenar en WebGPU**.
3. Al terminar, la página muestra una **fila CSV lista para copiar**
   (`N,D,alpha,epocas,seed,ms_por_epoca,MSE,R2,warmup_ms,transfer_ms`)
   con el botón "Copiar fila CSV". Pegarla en la plantilla, en las columnas `webgpu_*`.
4. Repetir con seeds 43 y 44 si quiere media ± std como en Python
   (recomendado para el artículo; mínimo 1 repetición por caso con
   seed 42).

## Cómo llenar las columnas de TensorFlow.js

1. Crear `tfjs_test.html` con el snippet del encabezado de
   `tfjs_benchmark.js` (carga TF.js 4.22.0 del CDN + backend WebGPU).
2. En la consola del navegador (F12), llamar a
   `runTfjsBenchmark({N, D, alpha: 0.1, epochs: 100, seed: 42})`
   para cada caso. Para el baseline WebGL, cambiar el backend a
   `'webgl'` antes (`await tf.setBackend('webgl')`).
3. Copiar las líneas `TFJS_CSV,...` que imprime y pegarlas en la
   plantilla, columnas `tfjs_*`. Repetir con seeds 43 y 44.
4. El tiempo de carga/compilación del backend se reporta aparte como
   `warmup_backend_ms` y no se mezcla con ms/época.

## Archivos de este paso

```
baseline_python.py                  # baseline (TF si existe, si no NumPy)
benchmark.py                        # rejilla reproducible (3 reps/caso)
plot_results.py                     # gráficas desde results_python.csv
tfjs_benchmark.js                   # protocolo TF.js (sin resultados)
benchmark.md                        # este documento
results_python.csv                  # 45 filas reales (una por repetición)
results_summary.md                  # tabla agregada + comparativa vacía
results_webgpu_tfjs_template.csv    # plantilla para David
results/
  mse_history.csv                   # MSE por época, N=10000 D=10 seed 42
  tiempo_vs_N.png                   # ms/época vs N (log-log), por D
  mse_vs_epoca.png                  # convergencia, caso representativo
  mse_final_vs_D.png                # MSE final vs D, por N
```
