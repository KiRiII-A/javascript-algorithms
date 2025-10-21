/*
 * Простейшая точечная динамика вертолёта в связанной системе с Эйлеровыми углами.
 * Транслирует уравнения из скриншотов: поступательное + вращательное движение,
 * плюс кинематика ориентации и положения.
 *
 * Упрощения:
 * - Аэродинамика сведена к силам тяги/тяги ротора в теле и силу тяжести в инерц. ССК.
 * - Моменты управляются ПИДами по углам -> требуемые моменты.
 * - Ограничения/насыщения заданы параметрами.
 */

const g = 9.81;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

class Helicopter {
  constructor(params = {}) {
    const {
      mass = 10.0,
      inertia = { ix: 0.5, iy: 0.5, iz: 1.0 },
      maxThrust = 3 * mass * g, // запас тяги
      maxTilt = Math.PI / 4,
      dragLinear = 0.05, // линейное демпфирование скорости в теле
    } = params;

    this.m = mass;
    this.Ix = inertia.ix;
    this.Iy = inertia.iy;
    this.Iz = inertia.iz;

    // Состояние
    this.x = 0; this.y = 0; this.z = 0; // в мировой ССК
    this.Vx = 0; this.Vy = 0; this.Vz = 0; // в телесной ССК
    this.roll = 0; this.pitch = 0; this.yaw = 0; // γ, θ, ψ
    this.wx = 0; this.wy = 0; this.wz = 0; // угл. скорости в теле

    // Управления (команды)
    this.cmd = {
      thrust: mass * g, // Н, общий шаг
      mx: 0, my: 0, mz: 0, // момент по осям тела
    };

    // Пределы
    this.maxThrust = maxThrust;
    this.maxTilt = maxTilt;
    this.dragLinear = dragLinear;
  }

  setState(state) {
    Object.assign(this, state);
  }

  getState() {
    return {
      x: this.x, y: this.y, z: this.z,
      Vx: this.Vx, Vy: this.Vy, Vz: this.Vz,
      roll: this.roll, pitch: this.pitch, yaw: this.yaw,
      wx: this.wx, wy: this.wy, wz: this.wz,
    };
  }

  // Преобразование скоростей из тела в мир
  bodyToWorldVelocity(Vx, Vy, Vz) {
    const { roll: gamma, pitch: theta, yaw: psi } = this;
    const cth = Math.cos(theta), sth = Math.sin(theta);
    const cpsi = Math.cos(psi), spsi = Math.sin(psi);
    const cg = Math.cos(gamma), sg = Math.sin(gamma);

    // Формулы из скриншота (dx/dt, dy/dt, dz/dt)
    const dx = Vx * cth * cpsi + Vy * (sg * sth * cpsi - cg * spsi) + Vz * (cg * sth * cpsi + sg * spsi);
    const dy = Vx * cth * spsi + Vy * (sg * sth * spsi + cg * cpsi) + Vz * (cg * sth * spsi - sg * cpsi);
    const dz = -Vx * sth + Vy * sg * cth + Vz * cg * cth;
    return { dx, dy, dz };
  }

  // Обратное преобразование мирового ускорения тяжести в тело
  gravityInBody() {
    const { roll: gamma, pitch: theta, yaw: psi } = this;
    const cth = Math.cos(theta), sth = Math.sin(theta);
    const cpsi = Math.cos(psi), spsi = Math.sin(psi);
    const cg = Math.cos(gamma), sg = Math.sin(gamma);

    // Вектор g в мире: (0,0,-g), переведём в тело — используем транспонированную матрицу поворота
    // Получим компоненты силы тяжести в теле: Fx_g, Fy_g, Fz_g
    const Fx = -g * (-sth);
    const Fy = -g * (sg * cth);
    const Fz = -g * (cg * cth);
    return { Fx, Fy, Fz };
  }

  step(dt, inputs) {
    if (inputs) Object.assign(this.cmd, inputs);
    // Ограничения по тяге
    this.cmd.thrust = clamp(this.cmd.thrust, 0, this.maxThrust);

    // Силы в теле: тяга вдоль +Z тела (вверх), плюс «гравитация в теле», плюс вязкое демпфирование
    const Ft = { Fx: 0, Fy: 0, Fz: this.cmd.thrust };
    const Fg = this.gravityInBody();
    const Fd = { Fx: -this.dragLinear * this.Vx, Fy: -this.dragLinear * this.Vy, Fz: -this.dragLinear * this.Vz };

    const Fx = Ft.Fx + Fg.Fx + Fd.Fx;
    const Fy = Ft.Fy + Fg.Fy + Fd.Fy;
    const Fz = Ft.Fz + Fg.Fz + Fd.Fz;

    // Поступательное движение в теле (из скриншота):
    // m(dVx/dt + wy*Vz - wz*Vy) = Fx, и т.д.
    const dVx = (Fx / this.m) - (this.wy * this.Vz - this.wz * this.Vy);
    const dVy = (Fy / this.m) - (this.wz * this.Vx - this.wx * this.Vz);
    const dVz = (Fz / this.m) - (this.wx * this.Vy - this.wy * this.Vx);

    this.Vx += dVx * dt;
    this.Vy += dVy * dt;
    this.Vz += dVz * dt;

    // Переход положения (скорость в мире)
    const { dx, dy, dz } = this.bodyToWorldVelocity(this.Vx, this.Vy, this.Vz);
    this.x += dx * dt;
    this.y += dy * dt;
    this.z += dz * dt;

    // Вращательное движение: I*dwx/dt + (Iz - Iy)*wy*wz = Mx
    const dwx = (this.cmd.mx - (this.Iz - this.Iy) * this.wy * this.wz) / this.Ix;
    const dwy = (this.cmd.my - (this.Ix - this.Iz) * this.wx * this.wz) / this.Iy;
    const dwz = (this.cmd.mz - (this.Iy - this.Ix) * this.wx * this.wy) / this.Iz;

    this.wx += dwx * dt;
    this.wy += dwy * dt;
    this.wz += dwz * dt;

    // Кинематика ориентации (из скриншота)
    const { roll: gamma, pitch: theta } = this;
    const dtheta = this.wy * Math.sin(gamma) + this.wz * Math.cos(gamma);
    const dpsi = (this.wy * Math.cos(gamma) - this.wz * Math.sin(gamma)) / Math.cos(theta);
    const dgamma = this.wx - Math.tan(theta) * (this.wy * Math.cos(gamma) - this.wz * Math.sin(gamma));

    this.pitch += dtheta * dt;
    this.yaw += dpsi * dt;
    this.roll += dgamma * dt;
  }
}

module.exports = { Helicopter, g };
