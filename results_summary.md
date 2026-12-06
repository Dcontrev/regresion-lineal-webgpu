# Resultados del benchmark — Paso 2 (Python, real)

Fecha: 2026-12-06. Backend usado: **numpy** (disponibles: numpy). TensorFlow NO estaba instalado en esta VM; el baseline corrió en NumPy fp32 (ver benchmark.md). Python 3.12.3, NumPy 1.26.4. alpha=0.1, seeds 42/43/44, 3 repeticiones por caso, media ± std entre repeticiones.

## Tabla agregada (Python, medido de verdad)

| N | D | épocas | ms/época (media) | MSE final | R² final |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 2 | 100 | 0.02 ± 0.01 | 0.010018 | 0.995936 |
| 1,000 | 10 | 100 | 0.02 ± 0.01 | 0.009741 | 0.999043 |
| 1,000 | 20 | 100 | 0.04 ± 0.01 | 0.010077 | 0.999506 |
| 1,000 | 100 | 100 | 0.14 ± 0.01 | 0.009725 | 0.999901 |
| 10,000 | 2 | 100 | 0.10 ± 0.01 | 0.010092 | 0.995871 |
| 10,000 | 10 | 100 | 0.17 ± 0.03 | 0.010073 | 0.998983 |
| 10,000 | 20 | 100 | 0.29 ± 0.05 | 0.009979 | 0.999491 |
| 10,000 | 100 | 100 | 1.32 ± 0.10 | 0.010021 | 0.999898 |
| 100,000 | 2 | 100 | 1.02 ± 0.06 | 0.009983 | 0.995956 |
| 100,000 | 10 | 100 | 3.97 ± 0.20 | 0.010004 | 0.998982 |
| 100,000 | 20 | 100 | 8.98 ± 0.86 | 0.009961 | 0.999492 |
| 100,000 | 100 | 100 | 69.20 ± 13.66 | 0.009982 | 0.999899 |
| 1,000,000 | 2 | 50 | 10.73 ± 0.90 | 0.010094 | 0.995902 |
| 1,000,000 | 10 | 50 | 57.65 ± 7.24 | 0.010185 | 0.998962 |
| 1,000,000 | 20 | 50 | 130.19 ± 24.40 | 0.010322 | 0.999474 |

En todos los casos medidos, el MSE final quedó en ≈ 0.010 (σ² = 0.01,
el ruido irreducible) y R² > 0.99, igual que en verification.py. El
detalle por repetición está en `results_python.csv`.

## Tabla comparativa (para el artículo LNCS)

**Los valores de WebGPU y TensorFlow.js están VACÍOS a propósito: no se inventó ningún número.** David debe llenarlos corriendo el prototipo del Paso 1 en su navegador y el protocolo de `tfjs_benchmark.js` con los mismos N, D, alpha=0.1, épocas y seed=42. Las instrucciones están en `benchmark.md` y la plantilla en `results_webgpu_tfjs_template.csv`.

| N | D | Python ms/época | WebGPU ms/época | TF.js ms/época | Python MSE | WebGPU MSE | TF.js MSE | Speedup WebGPU vs Python |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 2 | 0.02 |  |  | 0.010018 |  |  |  |
| 1,000 | 10 | 0.02 |  |  | 0.009741 |  |  |  |
| 1,000 | 20 | 0.04 |  |  | 0.010077 |  |  |  |
| 1,000 | 100 | 0.14 |  |  | 0.009725 |  |  |  |
| 10,000 | 2 | 0.10 |  |  | 0.010092 |  |  |  |
| 10,000 | 10 | 0.17 |  |  | 0.010073 |  |  |  |
| 10,000 | 20 | 0.29 |  |  | 0.009979 |  |  |  |
| 10,000 | 100 | 1.32 |  |  | 0.010021 |  |  |  |
| 100,000 | 2 | 1.02 |  |  | 0.009983 |  |  |  |
| 100,000 | 10 | 3.97 |  |  | 0.010004 |  |  |  |
| 100,000 | 20 | 8.98 |  |  | 0.009961 |  |  |  |
| 100,000 | 100 | 69.20 |  |  | 0.009982 |  |  |  |
| 1,000,000 | 2 | 10.73 |  |  | 0.010094 |  |  |  |
| 1,000,000 | 10 | 57.65 |  |  | 0.010185 |  |  |  |
| 1,000,000 | 20 | 130.19 |  |  | 0.010322 |  |  |  |

Speedup S = T_ref / T_webgpu (T_ref = tiempo Python o TF.js, según el baseline que se compare). El punto de quiebre (break-even) se lee de la gráfica `results/tiempo_vs_N.png`: el N a partir del cual WebGPU pasa a ser más rápido que el baseline, una vez descontado el overhead de transferencia.

## Casos no medidos aquí

- **N=1 000 000, D=100:** lo omitimos en esta VM. La matriz X_aug fp32 es ≈404 MB y la VM tenía ~190 MB de RAM libre (+1 GB de swap): entraría en swap/OOM. Hay que correrlo en la máquina de David con 100 épocas (o 20 para medir).
- **N=1 000 000, D=2/10/20:** los medimos con 50 épocas (no 100) por el coste O(N·D); la convergencia se verifica igual (MSE ≈ 0.01, R² > 0.99).
