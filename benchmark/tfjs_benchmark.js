/**
 * Plantilla / protocolo TensorFlow.js — Paso 2, M01 ML 2026-B.
 *
 * PENDIENTE DE CORRER en la máquina de David (navegador Chrome/Edge).
 * NO contiene resultados: ningún tiempo de TF.js se ha medido todavía.
 *
 * Misma fórmula y mismos datos que el Paso 1 y que benchmark/:
 *   theta := theta - (alpha/m) * X^T (X theta - y), fp32, alpha = 0.1
 *   X ~ N(0,1), y = X_aug . theta_true + N(0, 0.1^2),
 *   theta_true[j] = ((j%5)-2)*0.7, intercepto 2.0, seed 42.
 *
 * Protocolo: para cada (N, D) de la rejilla, con el backend
 * 'webgpu' y luego con 'webgl', medir warm-up (3 épocas), ms/época
 * (performance.now, media de las épocas medidas), MSE final y R^2,
 * y escribir una fila CSV con las columnas de
 * results_webgpu_tfjs_template.csv (misma tabla que en benchmark.md).
 *
 * Uso (en la máquina de David, con el prototipo sirviendo en local):
 *   1. npm install @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu
 *   2. Adaptar este archivo a la página del prototipo, o correrlo con
 *      node + un entorno de navegador; NO correrlo en esta VM sin GPU.
 *   3. Pegar las filas medidas en results_webgpu_tfjs_template.csv.
 *
 * La función trainTfjs() es el esqueleto completo; solo falta el
 * entorno de navegador con WebGPU/WebGL para ejecutarla.
 */
// import * as tf from '@tensorflow/tfjs';
// import '@tensorflow/tfjs-backend-webgpu'; // o '-webgl'

function trueTheta(d) {
  const t = [];
  for (let j = 0; j < d; j++) t.push(((j % 5) - 2) * 0.7);
  t.push(2.0); // intercepto
  return t;
}

// Generador mulberry32 (mismo que src/data.js, seed 42 por defecto).
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function trainTfjs(N, D, epochs, alpha = 0.1, backend = 'webgpu') {
  // const tf = window.tf; // TF.js cargado en la página
  // await tf.setBackend(backend); await tf.ready();
  // ... generar X, y con mulberry32(42), crear tf.tensors fp32 ...
  // ... bucle: pred = X.matMul(theta); resid = pred.sub(y);
  //     grad = X.transpose().matMul(resid).div(N);
  //     theta = theta.sub(grad.mul(alpha));
  //     medir warm-up (3 épocas) y ms/época con performance.now() ...
  // ... devolver { backend, N, D, epochs, warmup_ms, ms_per_epoch,
  //               mse_final, r2_final } y escribirlo como fila CSV.
  throw new Error('PENDIENTE: ejecutar en navegador con TF.js + ' + backend);
}

module.exports = { trueTheta, mulberry32, trainTfjs };
