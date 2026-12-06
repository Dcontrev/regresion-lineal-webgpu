# Benchmark — Paso 2

Aquí está el baseline en Python y el benchmark comparativo del Proyecto Final M01 ML 2026-B. La metodología completa, con sus tablas y la lectura que hacemos de los resultados, está en **`benchmark.md`**.

## Correrlo

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # numpy, matplotlib, tensorflow-cpu
python3 train_tf.py --n 10000 --d 10 --epochs 100   # un caso, TF real
python3 run_benchmark.py --backend all              # rejilla completa
python3 plot_results.py                             # gráficas en plots/
```

Si TensorFlow no está instalado, `train_tf.py` lo avisa y no inventa ningún tiempo; en ese caso el baseline verificado equivalente es `train_numpy.py`.

## Resultados ya medidos (esta VM, CPU, sin GPU)

90 entrenamientos (15 casos × 3 reps × TensorFlow 2.22 CPU + NumPy):
en todos ellos el MSE final quedó en ≈ 0.010 y la R² por encima de 0.99. El detalle está en
`results/results.csv`, las medias en `results/summary.csv` y las gráficas en
`plots/`. Lo que más nos llamó la atención: TensorFlow arrastra un piso de ~1.5 ms por
época y solo le gana a NumPy cuando N·D ya es grande (hasta 3.2× en N=10⁶, D=20).

## Pendiente (máquina de David)

WebGPU y TensorFlow.js siguen sin medirse. Hay que llenar
`results_webgpu_tfjs_template.csv` con el prototipo del Paso 1 y con
`tfjs_benchmark.js`. PyTorch y CUDA quedan como opcionales, aunque los scripts ya están listos.
