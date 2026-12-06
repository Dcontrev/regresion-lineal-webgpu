// ============================================================================
// Generación de datos sintéticos controlados — Proyecto Final M01 ML 2026-B
// Reproducible: mismo seed => mismos datos. Sin librerías externas.
// ============================================================================

/**
 * RNG con semilla (mulberry32). Determinista en cualquier navegador.
 * @param {number} seed entero
 * @returns {() => number} función que devuelve uniformes en [0, 1)
 */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Normal estándar (media 0, varianza 1) por Box-Muller, a partir de un RNG
 * uniforme con semilla. Guarda el segundo valor generado (spare).
 */
export function makeGaussian(rng) {
  let spare = null;
  return function () {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    let s = 0;
    do {
      u = rng() * 2 - 1;
      v = rng() * 2 - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const mul = Math.sqrt((-2 * Math.log(s)) / s);
    spare = v * mul;
    return u * mul;
  };
}

/**
 * Parámetros verdaderos (deterministas, conocidos).
 * Para el parámetro j (0..D-1, características): ((j % 5) - 2) * 0.7
 * Para el intercepto (último): 2.0
 * Es la MISMA fórmula que usa verification.py, para que ambos
 * entrenamientos sean comparables.
 */
export function trueTheta(nFeatures) {
  const d = nFeatures + 1;
  const theta = new Float32Array(d);
  for (let j = 0; j < nFeatures; j++) {
    theta[j] = ((j % 5) - 2) * 0.7;
  }
  theta[nFeatures] = 2.0; // intercepto
  return theta;
}

/**
 * Genera un dataset sintético:
 *   X ~ N(0, 1)  (N x D_features)
 *   X_aug = [X | 1]  (N x (D+1), row-major, Float32Array)
 *   y = X_aug · theta_true + ruido,  ruido ~ N(0, sigma^2), sigma = 0.1
 *
 * @param {number} N número de instancias (1e3, 1e4, 1e5, 1e6)
 * @param {number} nFeatures D (2..100+)
 * @param {number} seed semilla fija (por defecto 42)
 * @param {number} sigma desviación del ruido (por defecto 0.1)
 * @returns {{X: Float32Array, y: Float32Array, thetaTrue: Float32Array,
 *            nFeatures: number, d: number, N: number, sigma: number}}
 */
export function generateSynthetic(N, nFeatures, seed = 42, sigma = 0.1) {
  const d = nFeatures + 1;
  const rng = mulberry32(seed);
  const randn = makeGaussian(rng);
  const thetaTrue = trueTheta(nFeatures);

  const X = new Float32Array(N * d);
  const y = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let dot = 0;
    for (let j = 0; j < nFeatures; j++) {
      const v = randn();
      X[i * d + j] = v;
      dot += v * thetaTrue[j];
    }
    X[i * d + nFeatures] = 1.0; // columna de intercepto
    dot += thetaTrue[nFeatures];
    y[i] = dot + randn() * sigma;
  }
  return { X, y, thetaTrue, nFeatures, d, N, sigma };
}

/** Varianza de un Float32Array (para R² = 1 - MSE / Var(y)). */
export function variance(arr) {
  let mean = 0;
  for (let i = 0; i < arr.length; i++) mean += arr[i];
  mean /= arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    v += d * d;
  }
  return v / arr.length;
}
