/**
 * Protocolo TensorFlow.js — Proyecto Final M01 ML 2026-B, Paso 2.
 *
 * NO contiene resultados: es el protocolo exacto para que David mida
 * TensorFlow.js en su navegador con los MISMOS datos y la MISMA fórmula
 * que el Paso 1 (WebGPU) y el baseline Python, y llene las columnas
 * vacías de results_summary.md / results_webgpu_tfjs_template.csv.
 *
 * Cómo usarlo (en el navegador de David):
 *  1. Crea un archivo tfjs_test.html con esto:
 *
 *     <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
 *     <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js"></script>
 *     <script type="module">
 *       import { runTfjsBenchmark } from './tfjs_benchmark.js';
 *       // Backend WebGPU (o 'webgl' para el otro baseline):
 *       await tf.setBackend('webgpu'); await tf.ready();
 *       await runTfjsBenchmark({ N: 10000, D: 10, alpha: 0.1, epochs: 100, seed: 42 });
 *     </script>
 *
 *     (Necesita internet solo para descargar TensorFlow.js del CDN;
 *     el entrenamiento corre en la GPU/CPU local del navegador.)
 *  2. Abre la consola del navegador (F12) y copia las líneas CSV que
 *     imprime: N,D,backend,ms_por_epoca,MSE_final,R2.
 *  3. Repite 3 veces por caso (seeds 42, 43, 44) y anota la media.
 *     Casos: N = 1000, 10000, 100000 (y 1000000 solo con pocas épocas),
 *     D = 2, 10, 20, 100, alpha = 0.1, épocas = 100 (50 si N = 1e6).
 *
 * Datos: EXACTAMENTE la misma especificación que src/data.js:
 *   X ~ N(0,1), y = X_aug·theta_true + N(0, 0.1²),
 *   theta_true[j] = ((j % 5) - 2) * 0.7, intercepto = 2.0.
 *   RNG mulberry32 + Box-Muller (idéntico a src/data.js), así que con
 *   el mismo seed los datos son BIT A BIT los mismos que en WebGPU.
 * Fórmula: theta := theta - (alpha/m) * X^T (X theta - y), fp32,
 *   con gradiente manual (tf.matMul), sin optimizador de alto nivel.
 * Medición: performance.now() alrededor de cada época, incluyendo
 *   dataSync() para forzar la sincronización (si no, el tiempo medido
 *   sería solo el encolado). El warm-up (3 épocas) no se cuenta.
 *   El tiempo de cambio de backend / carga de TF.js se anota aparte
 *   como "warmup_backend_ms" y NO se mezcla con ms/época.
 */

// --- RNG idéntico a src/data.js (mulberry32 + Box-Muller) ---
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function makeGaussian(rng) {
  let spare = null;
  return function () {
    if (spare !== null) { const v = spare; spare = null; return v; }
    let u = 0, v = 0, s = 0;
    do { u = rng() * 2 - 1; v = rng() * 2 - 1; s = u * u + v * v; }
    while (s >= 1 || s === 0);
    const mul = Math.sqrt((-2 * Math.log(s)) / s);
    spare = v * mul; return u * mul;
  };
}
function generateSynthetic(N, nFeatures, seed = 42, sigma = 0.1) {
  const d = nFeatures + 1;
  const rng = mulberry32(seed);
  const randn = makeGaussian(rng);
  const thetaTrue = new Float32Array(d);
  for (let j = 0; j < nFeatures; j++) thetaTrue[j] = ((j % 5) - 2) * 0.7;
  thetaTrue[nFeatures] = 2.0;
  const X = new Float32Array(N * d);
  const y = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let dot = 0;
    for (let j = 0; j < nFeatures; j++) {
      const v = randn(); X[i * d + j] = v; dot += v * thetaTrue[j];
    }
    X[i * d + nFeatures] = 1.0; dot += thetaTrue[nFeatures];
    y[i] = dot + randn() * sigma;
  }
  return { X, y, thetaTrue, d, N };
}

/** Corre UN caso y devuelve { msPerEpoch, mse, r2, backend, warmupMs }. */
export async function runTfjsBenchmark({ N, D, alpha = 0.1, epochs = 100, seed = 42 }) {
  const backend = tf.getBackend();
  const tBackend0 = performance.now();
  // Warm-up del backend (compilación de kernels de TF.js, no se cuenta).
  const { X, y, thetaTrue, d } = generateSynthetic(N, D, seed);
  const xT = tf.tensor2d(X, [N, d]);          // N x d
  const yT = tf.tensor1d(y);                  // N
  let theta = tf.variable(tf.zeros([d]));     // d
  const warmupMs = performance.now() - tBackend0;

  const times = [];
  let mse = NaN;
  for (let epoch = 0; epoch < epochs + 3; epoch++) {  // 3 épocas warm-up
    const t0 = performance.now();
    const loss = tf.tidy(() => {
      const pred = xT.matMul(theta.reshape([d, 1])).reshape([N]);
      const resid = pred.sub(yT);
      const grad = xT.transpose().matMul(resid.reshape([N, 1]))
        .reshape([d]).div(N);
      theta.assign(theta.sub(grad.mul(alpha)));
      return resid.square().mean();
    });
    mse = loss.dataSync()[0];  // fuerza sincronización: tiempo real
    loss.dispose();
    const ms = performance.now() - t0;
    if (epoch >= 3) times.push(ms);
  }
  const msPerEpoch = times.reduce((a, b) => a + b, 0) / times.length;
  // R² = 1 - MSE / Var(y)
  const meanY = y.reduce((a, b) => a + b, 0) / N;
  const varY = y.reduce((a, b) => a + (b - meanY) ** 2, 0) / N;
  const r2 = 1 - mse / varY;
  const row = { N, D, backend, alpha, epochs, seed,
    msPerEpoch: +msPerEpoch.toFixed(3), mse: +mse.toFixed(6),
    r2: +r2.toFixed(6), warmupBackendMs: +warmupMs.toFixed(1) };
  console.log('TFJS_CSV,N,D,backend,alpha,epochs,seed,ms_por_epoca,mse,r2,warmup_backend_ms');
  console.log(`TFJS_CSV,${row.N},${row.D},${row.backend},${row.alpha},${row.epochs},${row.seed},${row.msPerEpoch},${row.mse},${row.r2},${row.warmupBackendMs}`);
  console.log('TFJS_RESULT', JSON.stringify(row));
  tf.dispose([xT, yT, theta]);
  return row;
}
