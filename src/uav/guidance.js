/*
 * Простейший навигатор/планировщик скорости по точкам.
 * Приближаясь к точке, скорость снижается на основе правила тормозного пути.
 */

import { sub3, norm3, normalize3, mul3 } from './math.js';

export default class WaypointNavigator {
  constructor(waypoints, { cruise = 25, maxAccel = 5, arriveRadius = 3 } = {}) {
    this.waypoints = waypoints.map((p) => [...p]);
    this.cruise = cruise;
    this.maxAccel = maxAccel; // м/с^2, используется для расчёта тормозного пути
    this.arriveRadius = arriveRadius; // завершение точки
    this.index = 0;
    this.finished = false;
  }

  currentTarget() {
    if (this.finished) return null;
    return this.waypoints[this.index];
  }

  // Расчёт желаемой скорости в инерциальной СК
  desiredVelocity(currentPosition) {
    if (this.finished) return [0, 0, 0];

    const target = this.currentTarget();
    const toTarget = sub3(target, currentPosition);
    const dist = norm3(toTarget);

    if (dist < this.arriveRadius) {
      // Переход к следующей точке
      if (this.index < this.waypoints.length - 1) {
        this.index += 1;
      } else {
        this.finished = true;
        return [0, 0, 0];
      }
    }

    // Скорость-ограничение по тормозному пути s = v^2 / (2a)
    const vLimit = Math.sqrt(Math.max(0, 2 * this.maxAccel * Math.max(0, dist)));
    const vDesired = Math.min(this.cruise, vLimit);
    const direction = normalize3(toTarget);
    return mul3(direction, vDesired);
  }
}
