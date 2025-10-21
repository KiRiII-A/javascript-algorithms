/*
 * Простая 6-ОС динамика вертолёта/БПЛА в теле-СК + Эйлерова ориентация.
 * Уравнения соответствуют скриншоту: поступательное, вращательное, ориентация, положение.
 */

import { rotationBodyToInertial, rotationInertialToBody, mat3MulVec3, wrapPi } from './math.js';

export default class Helicopter {
  constructor(params = {}) {
    // Параметры
    this.m = params.mass ?? 10; // кг
    this.g = params.g ?? 9.80665;
    this.Ix = params.Ix ?? 0.5;
    this.Iy = params.Iy ?? 0.6;
    this.Iz = params.Iz ?? 0.7;

    // Состояние
    this.pos = [0, 0, 0]; // x,y,z (м) в инерциальной СК (NED: z вниз)
    this.vel = [0, 0, 0]; // Vx,Vy,Vz в телесной СК
    this.angles = [0, 0, 0]; // roll(γ), pitch(θ), yaw(ψ)
    this.omega = [0, 0, 0]; // ωx, ωy, ωz

    // Управления (могут устанавливаться извне): тяга и моменты
    this.u = { thrust: 0, Mx: 0, My: 0, Mz: 0 };

    // Внешние силы, например, гравитация в инерциальной СК
    this.windBody = [0, 0, 0];
  }

  setState({ pos, vel, angles, omega }) {
    if (pos) this.pos = [...pos];
    if (vel) this.vel = [...vel];
    if (angles) this.angles = [...angles].map(wrapPi);
    if (omega) this.omega = [...omega];
  }

  setControl(u) {
    this.u = { ...this.u, ...u };
  }

  // Вычисление производной состояния согласно уравнениям
  derivatives() {
    const { m, g, Ix, Iy, Iz } = this;
    const [Vx, Vy, Vz] = this.vel;
    const [wx, wy, wz] = this.omega;
    const [roll, pitch, yaw] = this.angles;

    // Силы в телесной СК: тяга вдоль -Z body (принято для мультикоптеров)
    // Используем знак минус, чтобы положительная тяга удерживала аппарат от падения (NED)
    const Fb = [0, 0, -this.u.thrust];

    // Гравитация в инерциальной СК, затем в телесную
    const Fi = [0, 0, m * g];
    const R_i2b = rotationInertialToBody(roll, pitch, yaw);
    const Fg_b = mat3MulVec3(R_i2b, Fi);

    // Сумма сил в body
    const Fx = Fb[0] + Fg_b[0];
    const Fy = Fb[1] + Fg_b[1];
    const Fz = Fb[2] + Fg_b[2];

    // Поступательное движение в body (модель с членами ω×V)
    const dVx = (Fx / m) - (wy * Vz - wz * Vy);
    const dVy = (Fy / m) - (wz * Vx - wx * Vz);
    const dVz = (Fz / m) - (wx * Vy - wy * Vx);

    // Вращательное движение (Эйлер)
    const Mx = this.u.Mx; const My = this.u.My; const Mz = this.u.Mz;
    const dwx = (Mx - (Iz - Iy) * wy * wz) / Ix;
    const dwy = (My - (Ix - Iz) * wx * wz) / Iy;
    const dwz = (Mz - (Iy - Ix) * wx * wy) / Iz;

    // Ориентация: производные углов (из картинки)
    const dPitch = wy * Math.sin(roll) + wz * Math.cos(roll);
    // Осторожно с cos(θ) в знаменателе — избегаем сингулярностей через clamp
    const dYaw = (wy * Math.cos(roll) - wz * Math.sin(roll)) / Math.max(1e-6, Math.cos(pitch));
    const dRoll = wx - Math.tan(pitch) * (wy * Math.cos(roll) - wz * Math.sin(roll));

    // Положение: преобразуем скорость из body в инерциальную
    const R_b2i = rotationBodyToInertial(roll, pitch, yaw);
    const Vi = mat3MulVec3(R_b2i, [Vx, Vy, Vz]);
    const dx = Vi[0];
    const dy = Vi[1];
    const dz = Vi[2];

    return {
      pos: [dx, dy, dz],
      vel: [dVx, dVy, dVz],
      angles: [dRoll, dPitch, dYaw],
      omega: [dwx, dwy, dwz],
    };
  }

  // Шаг интегрирования Эйлера (достаточно для стартовой симуляции)
  step(dt) {
    const d = this.derivatives();

    this.pos[0] += d.pos[0] * dt;
    this.pos[1] += d.pos[1] * dt;
    this.pos[2] += d.pos[2] * dt;

    this.vel[0] += d.vel[0] * dt;
    this.vel[1] += d.vel[1] * dt;
    this.vel[2] += d.vel[2] * dt;

    this.angles[0] = wrapPi(this.angles[0] + d.angles[0] * dt);
    this.angles[1] = wrapPi(this.angles[1] + d.angles[1] * dt);
    this.angles[2] = wrapPi(this.angles[2] + d.angles[2] * dt);

    this.omega[0] += d.omega[0] * dt;
    this.omega[1] += d.omega[1] * dt;
    this.omega[2] += d.omega[2] * dt;
  }
}
