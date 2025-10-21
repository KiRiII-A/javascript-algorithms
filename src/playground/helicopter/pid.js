/**
 * Универсальный PID‑регулятор с анти‑windup и ограничением выхода.
 */
class PID {
  constructor({
    kp = 0,
    ki = 0,
    kd = 0,
    iMin = -Infinity,
    iMax = Infinity,
    outMin = -Infinity,
    outMax = Infinity,
  } = {}) {
    this.kp = kp;
    this.ki = ki;
    this.kd = kd;

    this.integral = 0;
    this.prevError = 0;
    this.initialized = false;

    this.iMin = iMin;
    this.iMax = iMax;
    this.outMin = outMin;
    this.outMax = outMax;
  }

  reset() {
    this.integral = 0;
    this.prevError = 0;
    this.initialized = false;
  }

  /**
   * derivativeMeasurement — производная измерения (например, угловая скорость),
   * тогда производная берётся по измерению, что снижает чувствительность к шуму.
   */
  update(error, dt, derivativeMeasurement = null) {
    // Интегратор с насыщением
    this.integral += error * dt;
    if (this.integral > this.iMax) this.integral = this.iMax;
    if (this.integral < this.iMin) this.integral = this.iMin;

    let derivative;
    if (derivativeMeasurement !== null && Number.isFinite(derivativeMeasurement)) {
      derivative = -derivativeMeasurement; // производная по измерению
    } else if (this.initialized) {
      derivative = (error - this.prevError) / dt;
    } else {
      derivative = 0;
      this.initialized = true;
    }

    const output = this.kp * error + this.ki * this.integral + this.kd * derivative;
    this.prevError = error;

    // Ограничение выхода
    const clipped = Math.max(this.outMin, Math.min(this.outMax, output));
    return clipped;
  }
}

module.exports = PID;
