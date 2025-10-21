const PID = require('./pid');
const { g } = require('./dynamics');

/**
 * Контур управления: внешняя петля по горизонтальной скорости к курсу/крену,
 * по высоте — по вертикальной скорости -> тяга.
 * Внутренняя петля — PID по углам даёт требуемые моменты.
 */
class HelicopterController {
  constructor(cfg = {}) {
    const {
      // внутренние PIDы по углам
      pidRoll = { kp: 4, ki: 0.5, kd: 1, outMax: 10, outMin: -10 },
      pidPitch = { kp: 4, ki: 0.5, kd: 1, outMax: 10, outMin: -10 },
      pidYaw = { kp: 2, ki: 0.2, kd: 0.5, outMax: 5, outMin: -5 },

      // внешние
      pidVz = { kp: 6, ki: 2, kd: 2, outMax: 1, outMin: -1 }, // нормализованный вклад в тягу от вертикалки
      pidVx = { kp: 0.6, ki: 0.0, kd: 0.2, outMax: 0.35, outMin: -0.35 }, // командует тангажем
      pidVy = { kp: 0.6, ki: 0.0, kd: 0.2, outMax: 0.35, outMin: -0.35 }, // командует креном

      cruiseSpeed = 25,
      slowRadius = 60,
      stopRadius = 5,
    } = cfg;

    this.pidRoll = new PID(pidRoll);
    this.pidPitch = new PID(pidPitch);
    this.pidYaw = new PID(pidYaw);

    this.pidVz = new PID(pidVz);
    this.pidVx = new PID(pidVx);
    this.pidVy = new PID(pidVy);

    this.cruiseSpeed = cruiseSpeed;
    this.slowRadius = slowRadius;
    this.stopRadius = stopRadius;

    this.currentWpIndex = 0;
  }

  /** Расчёт целевой горизонтальной скорости на отрезке к активной точке. */
  computeDesiredVelocity(state, waypoints) {
    const { x, y } = state;
    const wp = waypoints[this.currentWpIndex];
    const dx = wp[0] - x;
    const dy = wp[1] - y;
    const dist = Math.hypot(dx, dy);

    // Замедление к точке: от cruise до 0 по линейному профилю внутри slowRadius
    let targetSpeed;
    if (dist <= this.stopRadius) {
      targetSpeed = 0;
    } else if (dist < this.slowRadius) {
      targetSpeed = this.cruiseSpeed * (dist - this.stopRadius) / (this.slowRadius - this.stopRadius);
    } else {
      targetSpeed = this.cruiseSpeed;
    }

    // Единичное направление на точку
    const ux = dist > 1e-6 ? dx / dist : 0;
    const uy = dist > 1e-6 ? dy / dist : 0;

    // Желательная скорость в мире
    const Vx_world = ux * targetSpeed;
    const Vy_world = uy * targetSpeed;

    return { Vx_world, Vy_world, dist };
  }

  /** Преобразуем требуемую скорость мира в команды углам (малые углы). */
  worldVelocityToAngles(Vx_world, Vy_world, yaw) {
    // Для малых углов и yaw≈константа: pitch ~ Vx/g, roll ~ -Vy/g
    const desiredPitch = Math.atan2(Vx_world, this.cruiseSpeed);
    const desiredRoll = -Math.atan2(Vy_world, this.cruiseSpeed);
    // курс можно держать постоянным (=yaw0) или направлять на вектор скорости, но стабилизируем yaw
    const desiredYaw = yaw; // удерживаем текущий курс
    return { desiredRoll, desiredPitch, desiredYaw };
  }

  update(dt, heli, waypoints) {
    const s = heli.getState();

    // Переключение точки, если в радиусе остановки
    const wp = waypoints[this.currentWpIndex];
    const dxy = Math.hypot(wp[0] - s.x, wp[1] - s.y);
    const dh = Math.abs(wp[2] - s.z);
    if (dxy < this.stopRadius && dh < 2.0) {
      if (this.currentWpIndex < waypoints.length - 1) this.currentWpIndex += 1;
    }

    const { Vx_world, Vy_world } = this.computeDesiredVelocity(s, waypoints);

    // Управление по высоте (скорость по z в мире ≈ -Vz в теле при небольших углах)
    const desiredVz = (s.z < wp[2]) ? -2 : (s.z > wp[2] ? 2 : 0);
    const vzCmd = this.pidVz.update(desiredVz - s.Vz, dt, 0);

    // Из желаемой горизонтальной скорости получаем желаемые углы
    const { desiredRoll, desiredPitch, desiredYaw } = this.worldVelocityToAngles(Vx_world, Vy_world, s.yaw);

    // Внутренние PID по углам -> моменты
    const mx = this.pidRoll.update(desiredRoll - s.roll, dt, s.wx);
    const my = this.pidPitch.update(desiredPitch - s.pitch, dt, s.wy);
    const mz = this.pidYaw.update(desiredYaw - s.yaw, dt, s.wz);

    // Тяга: базовая на баланс веса + поправка от вертикалки
    const thrust = heli.m * g * (1 + vzCmd);

    return { thrust, mx, my, mz };
  }
}

module.exports = HelicopterController;
