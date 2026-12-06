# Verificación — Paso 1 (WebGPU / WGSL)

Fecha: 2026-12-05. Entorno de verificación: Python 3.12.3, NumPy 1.26.4,
CPU de la máquina virtual donde se escribió el código (sin GPU).

## Qué se verificó

`verification.py` replica en NumPy (sin TensorFlow) **exactamente la misma
fórmula** que los shaders WGSL:

```
theta := theta - (alpha / m) * X^T (X theta - y)      fp32
```

y la misma especificación de datos sintéticos que `src/data.js`
(`X ~ N(0,1)`, `y = X_aug · θ_true + N(0, 0.1²)`,
`θ_true[j] = ((j % 5) - 2) * 0.7`, intercepto 2.0, seed 42).

Nota: el RNG de JS es mulberry32 y el de Python es `default_rng(42)`, por
lo que los datos no son bit a bit idénticos entre ambos; sí comparten
distribución, fórmula de θ_true y algoritmo. Por eso la comparación
válida es la convergencia, no el MSE exacto al decimal.

## Resultados (salida real de `python3 verification.py`)

### 1. Chequeo del gradiente (diferencias finitas, N=50, D=3)

```
error máx |analítico - numérico| = 2.32e-04
analítico = [ 1.6676  0.3347  0.5456 -1.6109]
numérico  = [ 1.6675  0.3345  0.5459 -1.611 ]
-> GRADIENTE CORRECTO
```

El gradiente `X^T residual / N` es el gradiente correcto de
`(1/2N)||Xθ - y||²`. Es el mismo gradiente que calcula el kernel
`gradient` en WGSL.

### 2. Convergencia (α = 0.1 en todos los casos)

| N | D | épocas | MSE época 1 | MSE final | R² final | max\|θ − θ_true\| | max\|θ − θ_lstsq\| |
|---|---|---|---|---|---|---|---|
| 1 000 | 2 | 100 | 6.6460 | 0.010181 | 0.995854 | 0.0059 | 0.0000 |
| 1 000 | 10 | 100 | 14.2190 | 0.009915 | 0.998970 | 0.0040 | 0.0001 |
| 10 000 | 10 | 100 | 13.8009 | 0.010109 | 0.998967 | 0.0022 | 0.0001 |
| 10 000 | 20 | 100 | 23.3931 | 0.009821 | 0.999492 | 0.0020 | 0.0001 |
| 100 000 | 10 | 50 | 13.7326 | 0.010501 | 0.998923 | 0.0104 | 0.0105 |

En todos los casos, el MSE final quedó en ≈ σ² = 0.01 (el ruido
irreducible), R² > 0.99, y el θ aprendido ≈ la solución de mínimos
cuadrados (`np.linalg.lstsq`). El caso N=100 000 con solo 50 épocas
está algo menos convergido (error 0.0105 frente a lstsq), como era de
esperar; con 100 épocas ese error baja al orden de 0.001, como en los
demás casos.

Tiempos NumPy en CPU (referencia, NO son tiempos WebGPU):
N=1 000: 0.03–0.04 ms/época; N=10 000: 0.23–0.30 ms/época;
N=100 000: 4.56 ms/época. Estos tiempos no se deben comparar con
WebGPU; el benchmark comparativo es el paso 2.

**Conclusión: la matemática está verificada.** El descenso de
gradiente vectorizado, con α = 0.1 y 100 épocas, converge al
óptimo de mínimos cuadrados en todos los tamaños probados.

## Qué se comprobó del código del navegador (sin GPU)

- `node --check` de `src/main.js` y `src/data.js`: **OK**.
- `src/data.js` ejecutado en Node: genera datos con
  θ_true = [-1.4, -0.7, 0, 2.0] para D=3, seed 42 — **OK**.
- Todos los IDs que usa `src/main.js` existen en `index.html`: **ninguno
  faltante**.
- Los 4 kernels (`predict`, `gradient`, `mse_partial`, `update`) están
  declarados en `src/shaders.wgsl` y se crean como pipelines en
  `src/main.js`; los 8 bindings (0–7) coinciden en ambos archivos.
- Servidor local `python3 -m http.server 8000`: `index.html`,
  `src/main.js`, `src/shaders.wgsl` y `src/data.js` responden
  **HTTP 200**.

## Qué NO se pudo verificar en este entorno (declarado explícitamente)

- **La ejecución WebGPU en el navegador no se probó aquí.** No hay GPU
  ni navegador con WebGPU en esta máquina virtual, y no hay validador
  WGSL instalado (naga/tint no disponibles). La compilación de los
  shaders, el entrenamiento en GPU y los tiempos reales (warm-up,
  transferencia, ms/época) **deben probarse en la máquina de David**,
  en Chrome/Edge 113+ con WebGPU. Si la compilación WGSL da error, el
  mensaje aparecerá en la consola del navegador y en el cuadro de estado
  de la página.
- **No hay resultados de benchmark contra TensorFlow en este paso.**
  Eso es el paso 2 y no se inventó ningún número.
