# Baseline en TensorFlow — Proyecto Final M01 ML 2026-B, Paso 2

Este es el baseline de regresión lineal con descenso de gradiente en TensorFlow
(CPU). Lo construimos con la **misma especificación** que el Paso 1 (WebGPU/WGSL) y
que `verification.py`, para que la comparación sea justa:

```
theta := theta - (alpha / m) * X^T (X theta - y)      fp32
```

- Datos sintéticos: `X ~ N(0,1)`, `X_aug = [X | 1]`,
  `y = X_aug · θ_true + N(0, 0.1²)`
- `θ_true[j] = ((j % 5) - 2) * 0.7`, intercepto = 2.0
- seed = 42, alpha = 0.1
- El gradiente lo escribimos a mano con operaciones TensorFlow
  (`tf.matmul`, `GradientTape` sobre el MSE, con el factor 1/2
  corregido para que sea exactamente la fórmula del proyecto, no
  un optimizador distinto como Adam).

## Archivos

```
python_baseline/
├── README.md            # este archivo
├── baseline.py          # un caso: entrena y reporta MSE / R² / tiempos
├── benchmark.py         # todos los casos del protocolo -> results/
├── plots.py             # gráficas (tiempo vs N, MSE vs época, tiempo vs D)
├── requirements.txt
├── results/
│   ├── benchmark_results.csv
│   ├── benchmark_results.json
│   └── benchmark.md     # lectura de resultados y comparación pendiente
└── plots/
    ├── tiempo_vs_N.png
    ├── mse_vs_epoca.png
    └── tiempo_vs_D.png
```

## Cómo correrlo

```bash
# 1. Entorno virtual (recomendado: evita conflictos con paquetes del sistema)
python3 -m venv .venv-tf
source .venv-tf/bin/activate

# 2. Dependencias (TensorFlow CPU; en máquina con GPU NVIDIA usar
#    "tensorflow" en lugar de "tensorflow-cpu")
pip install -r requirements.txt

# 3. Un caso rápido
python3 baseline.py --n 10000 --d 10 --epochs 100

# 4. Benchmark completo (12 casos)
python3 benchmark.py

# 5. Versión corta, para probar
python3 benchmark.py --quick
```

## Protocolo del benchmark

| N | D | Épocas |
|---|---|---|
| 10³ | 2, 10 | 100 |
| 10⁴ | 2, 10, 20, 100 | 100 |
| 10⁵ | 10, 20, 100 | 100 (50 para D=100) |
| 10⁶ | 10, 20, 100 | 20 |

Épocas: 100 para N ≤ 10⁵; 20 para N = 10⁶. El coste por época es
O(N·D) y con N=10⁶, D=100 una época ya es cara en CPU; con 20 épocas
se mide el tiempo por época con estabilidad y se comprueba
la convergencia.

Cada caso mide por separado:
- **warm-up:** 1 época de prueba (compilación de grafo / inicialización),
  no incluida en el tiempo por época.
- **tiempo por época (ms):** el tiempo total cronometrado entre las épocas.
- **MSE época 1, MSE final, R²**, error de θ vs. θ_true y vs.
  mínimos cuadrados (`np.linalg.lstsq`).
- **transferencia CPU↔GPU:** no aplica en CPU (0.0); en
  TensorFlow CPU no hay transferencia que medir.

## Entorno de esta verificación

Ver `results/benchmark_results.json`, campo `environment`, y
`results/benchmark.md`. En resumen: Python 3.12.3, CPU de 4 núcleos
de la máquina virtual donde se escribió el código, TensorFlow CPU
(sin GPU/CUDA en ese entorno), NumPy 1.26.4.

## Limitaciones

- **Sin GPU/CUDA en el entorno de verificación:** los tiempos son
  de TensorFlow CPU. La variante GPU/CUDA del proyecto debe correrse
  en una máquina con GPU NVIDIA; el código es el mismo, solo cambia
  la instalación de TensorFlow (ver requirements.txt).
- **WebGPU no se ejecutó aquí:** no hay GPU ni navegador con WebGPU
  en esta VM. Los speedups WebGPU vs. TensorFlow **no** se calculan
  en este paso; quedan pendientes de correr el prototipo del Paso 1
  en la máquina de David con el mismo protocolo. Ver
  `results/benchmark.md` para el procedimiento.
- El cronometraje incluye la sincronización por época (`.numpy()` del
  loss en cada época), igual que el Paso 1 lee el MSE parcial de la
  GPU en cada época para graficar la convergencia. Lo dejamos así a propósito
  y lo documentamos para que la comparación sea honesta.
- Los datos de TensorFlow se generan con NumPy `default_rng(42)`,
  igual que en `verification.py`; no son bit a bit idénticos a los
  de `src/data.js` (RNG mulberry32 en JS), pero sí la misma
  distribución, fórmula y algoritmo.
