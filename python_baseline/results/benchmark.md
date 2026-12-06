# Resultados del benchmark — Baseline TensorFlow (CPU), Paso 2

Fecha: 2026-12-05. Lo ejecutamos de verdad en este entorno (no son números
estimados ni inventados).

## Entorno de la medición

- Python 3.12.3, NumPy 2.5.5 (en el venv; el NumPy del sistema es 1.26.4)
- TensorFlow **2.22.0 (tensorflow-cpu)**, instalado en un venv
  (`~/workspace/.venv-tf`, no en el Python del sistema, porque el
  sistema tiene `typing_extensions` instalado por Debian y pip no
  podía desinstalarlo)
- CPU: 4 núcleos lógicos, máquina virtual Linux x86_64, 7.7 GB de RAM
- **GPU: ninguna.** `tf.config.list_physical_devices('GPU')` devuelve
  `[]`. No hay CUDA en este entorno.
- oneDNN desactivado en la corrida (`TF_ENABLE_ONEDNN_OPTS=0`) para
  que los tiempos sean reproducibles y comparables.

## Protocolo

Misma especificación que el Paso 1: `X ~ N(0,1)`,
`y = X_aug · θ_true + N(0, 0.1²)`, `θ_true[j] = ((j%5)-2)*0.7`,
intercepto 2.0, seed 42, α = 0.1, fp32, fórmula
`θ := θ - (α/m)·Xᵀ(Xθ - y)`. El gradiente lo escribimos a mano con
`GradientTape` sobre el MSE y el factor 1/2 corregido, para que sea
exactamente esa fórmula y no un optimizador distinto.

Para comprobar que los datos son los mismos que en el Paso 1: el MSE
de la época 1 coincide al decimal con `verification.py` (NumPy) en
todos los casos comparables, p. ej. N=10000, D=10: 13.800925 en ambos.

## Tabla resumida (tiempos reales)

| N | D | Épocas | Warm-up (ms) | ms/época | MSE época 1 → final | R² final |
|---|---|---:|---:|---:|---:|---:|
| 10³ | 2 | 100 | 49.29 | 1.037 | 6.646 → 0.010181 | 0.995854 |
| 10³ | 10 | 100 | 10.66 | 1.107 | 14.219 → 0.009915 | 0.998970 |
| 10⁴ | 2 | 100 | 11.10 | 2.774 | 6.461 → 0.010254 | 0.995756 |
| 10⁴ | 10 | 100 | 13.29 | 2.573 | 13.801 → 0.010109 | 0.998967 |
| 10⁴ | 20 | 100 | 13.94 | 3.854 | 23.393 → 0.009821 | 0.999492 |
| 10⁴ | 100 | 100 | 37.80 | 3.447 | 102.573 → 0.010093 | 0.999898 |
| 10⁵ | 10 | 100 | 98.06 | 5.466 | 13.733 → 0.010021 | 0.998973 |
| 10⁵ | 20 | 100 | 16.43 | 7.145 | 23.445 → 0.009949 | 0.999491 |
| 10⁵ | 100 | 50 | 19.47 | 11.920 | 101.764 → 0.012898 | 0.999868 |
| 10⁶ | 10 | 20 | 20.60 | 18.751 | 13.786 → 0.215193 | 0.978017 |
| 10⁶ | 20 | 20 | 32.97 | 23.865 | 23.576 → 0.360565 | 0.981585 |
| 10⁶ | 100 | 20 | 199.15 | 73.526 | 102.069 → 1.515599 | 0.984542 |

Los datos completos están en `benchmark_results.csv` y
`benchmark_results.json` (incluyen θ final, error vs. θ_true y vs.
mínimos cuadrados, tiempo de generación de datos y la historia de
MSE por época). Las gráficas están en `../plots/`.

## Lectura de los resultados

1. **Convergencia: correcta donde se dieron 100 épocas.** En todos
   los casos con 100 épocas el MSE final queda ≈ 0.010, que es σ²
   (0.1²), el ruido irreducible, con R² entre 0.9958 y 0.9999 y
   `max|θ − θ_lstsq|` ≤ 0.00013. El algoritmo es el mismo que el
   del Paso 1 y converge igual que en la verificación NumPy.
2. **Los casos N=10⁶ con 20 épocas NO convergieron del todo.**
   Vale decirlo con claridad: con α=0.1 hacen falta ~100 épocas para llegar
   a MSE ≈ 0.01 (a las 20 épocas el MSE está en 0.22–1.52 según D).
   Usamos 20 épocas solo para medir el tiempo por época sin que
   el benchmark durara horas; el tiempo por época es válido, el MSE
   final de esas filas no es comparable con el de las filas de 100
   épocas. Lo mismo vale para N=10⁵, D=100 con 50 épocas
   (MSE 0.0129, casi convergido, R² 0.999868).
3. **Escalado: el tiempo por época crece ~linealmente con N·D,**
   como predice el coste O(N·D). De N=10³ a N=10⁶ (×1000) con D=10,
   el tiempo pasa de ~1.1 a ~18.8 ms/época (×17, no ×1000: el
   overhead fijo de TensorFlow domina en los casos pequeños).
   Con N=10⁴ fijo, pasar de D=2 a D=100 apenas cambia el tiempo
   (2.8 → 3.4 ms), porque el overhead fijo domina; con N=10⁶ el
   efecto de D sí se nota (18.8 → 73.5 ms).
4. **Warm-up:** la primera época cuesta 10–50 ms (hasta 199 ms en
   el caso más grande, por la asignación de memoria), y se mide por
   separado: no contamina el tiempo por época. El valor de 98 ms en
   N=10⁵, D=10 es variabilidad de la primera compilación de grafo.
5. **Transferencia CPU↔GPU: no aplica.** En TensorFlow CPU no
   hay transferencia que medir; se registra como 0.0. En WebGPU
   esa transferencia sí existe y es parte del benchmark del Paso 1.
6. **Memoria:** el caso N=10⁶, D=100 usa ~404 MB solo para X en
   fp32; TensorFlow avisó de asignaciones grandes
   (`Allocation of 404000000 exceeds 10% of free system memory`).
   En la máquina de David, con más RAM, no debería ser problema.

## Lo que queda pendiente: comparación WebGPU vs. TensorFlow

**No hay speedups en este paso, y no inventamos ninguno.**

WebGPU no se pudo ejecutar en este entorno: no hay GPU ni navegador
con WebGPU en esta VM. Por tanto no existe ningún tiempo WebGPU
medido aquí, y cualquier `S = T_ref / T_webgpu` calculado ahora
sería falso.

### Cómo completar la comparación (en la máquina de David)

1. Correr el prototipo del Paso 1 en Chrome/Edge con WebGPU:
   `python3 -m http.server 8000` en
   `proyecto-final-webgpu/` y abrir `http://localhost:8000/`.
2. Usar **los mismos casos** de la tabla de arriba (mismos N, D,
   α=0.1, seed 42, épocas). La interfaz ya mide warm-up,
   transferencia CPU↔GPU, ms/época, MSE y R².
3. Anotar los ms/época de WebGPU por caso y calcular el speedup
   `S = T_TensorFlow_CPU / T_WebGPU` (y, si se corre TensorFlow
   con CUDA en una máquina con GPU, también `T_TensorFlow_CUDA`).
4. Determinar el **punto de quiebre (break-even)**: el N a partir
   del cual WebGPU supera a TensorFlow CPU, teniendo en cuenta que
   en N pequeños el overhead de transferencia y compilación del
   shader puede hacer que WebGPU sea más lento.
5. Guardar esos números en `results/` (p. ej.
   `webgpu_results.csv`) y añadirlos a las gráficas de `plots/`.
   Ese material es el que alimenta la sección 4 del artículo LNCS
   (Paso 3).

### Variante GPU/CUDA de TensorFlow

Tampoco se midió aquí. Para medirla, en una máquina con GPU NVIDIA
hay que instalar `tensorflow` (no `tensorflow-cpu`) y correr exactamente
`benchmark.py` sin cambiar nada: el código detecta la GPU
automáticamente y el CSV registra el dispositivo en el JSON de
entorno. Los resultados no son intercambiables con los de CPU.
