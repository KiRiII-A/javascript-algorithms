/*
 * Простой ПИД-регулятор с антиwindup и ограничениями.
 */

export default class PID {
  constructor({ kp = 0, ki = 0, kd = 0, min = -Infinity, max = Infinity, tau = 0.02 } = {}) {
    this.kp = kp;
    this.ki = ki;
    this.kd = kd;
    this.min = min;
    this.max = max;
    this.tau = tau; // фильтр производной

    this.integrator = 0;
    this.prevError = 0;
    this.prevDeriv = 0;
    this.prevMeasurement = 0;
    this.initialized = false;
  }

  reset() {
    this.integrator = 0;
    this.prevError = 0;
    this.prevDeriv = 0;
    this.prevMeasurement = 0;
    this.initialized = false;
  }

  update(setpoint, measurement, dt) {
    const error = setpoint - measurement;

    // Пропорциональная часть
    const P = this.kp * error;

    // Интегральная часть с антиwindup
    this.integrator += 0.5 * this.ki * dt * (error + this.prevError);

    // Производная по измерению (чтобы уменьшить реакцию на шум setpoint)
    const deriv = this.tau / (this.tau + dt) * this.prevDeriv
      + (1 / (this.tau + dt)) * (measurement - this.prevMeasurement);
    const D = -this.kd * deriv;

    // Сумма и насыщение
    let u = P + this.integrator + D;
    if (u > this.max) {
      u = this.max;
      // антиwindup: вычитать вклад интегратора, если насыщение
      this.integrator = u - P - D;
    } else if (u < this.min) {
      u = this.min;
      this.integrator = u - P - D;
    }

    this.prevError = error;
    this.prevDeriv = deriv;
    this.prevMeasurement = measurement;
    this.initialized = true;

    return u;
  }
}
