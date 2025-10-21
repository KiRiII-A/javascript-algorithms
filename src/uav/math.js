/*
 * Набор математических утилит для 3D-динамики БПЛА.
 * Векторы/матрицы, преобразования и углы Эйлера (крен γ, тангаж θ, курс ψ).
 */

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;

export function clamp(value, min, max) {
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function wrapPi(angle) {
  // Приведение угла к диапазону [-π, π]
  let a = angle;
  a = ((a + Math.PI) % (2 * Math.PI));
  if (a < 0) a += 2 * Math.PI;
  return a - Math.PI;
}

export function vec3(x = 0, y = 0, z = 0) {
  return [x, y, z];
}

export function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
export function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
export function mul3(a, k) { return [a[0] * k, a[1] * k, a[2] * k]; }
export function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
export function norm3(a) { return Math.hypot(a[0], a[1], a[2]); }
export function normalize3(a, eps = 1e-9) {
  const n = norm3(a);
  if (n < eps) return [0, 0, 0];
  return mul3(a, 1 / n);
}

// Матрица поворота из корпуса (body) в инерциальную (inertial) по углам γ (roll), θ (pitch), ψ (yaw)
export function rotationBodyToInertial(roll, pitch, yaw) {
  const sr = Math.sin(roll); const cr = Math.cos(roll);
  const sp = Math.sin(pitch); const cp = Math.cos(pitch);
  const sy = Math.sin(yaw); const cy = Math.cos(yaw);

  // Z(ψ) * Y(θ) * X(γ)
  return [
    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
    [-sp, cp * sr, cp * cr],
  ];
}

export function rotationInertialToBody(roll, pitch, yaw) {
  // Обратная к R_b2i — это транспонированная, так как ортонормированная матрица
  const R = rotationBodyToInertial(roll, pitch, yaw);
  return [
    [R[0][0], R[1][0], R[2][0]],
    [R[0][1], R[1][1], R[2][1]],
    [R[0][2], R[1][2], R[2][2]],
  ];
}

export function mat3MulVec3(m, v) {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

// Восстановление углов Эйлера из матрицы вращения, ZYX-конвенция
export function eulerFromRotation(R) {
  const pitch = Math.atan2(-R[2][0], Math.hypot(R[0][0], R[1][0]));
  const yaw = Math.atan2(R[1][0], R[0][0]);
  const roll = Math.atan2(R[2][1], R[2][2]);
  return [roll, pitch, yaw];
}
