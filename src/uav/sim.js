/*
 * Скрипт симуляции: вертолёт с ПИД-контуром по углам и скоростям.
 * Полёт по точкам: (0,0,200) -> (500,0,200) -> (500,500,200) -> (0,500,200)
 */

import fs from 'fs';
import { fileURLToPath } from 'url';
import Helicopter from './helicopter.js';
import PID from './pid.js';
import WaypointNavigator from './guidance.js';
import { rotationInertialToBody, rotationBodyToInertial, mat3MulVec3 } from './math.js';

function runSimulation() {
  const heli = new Helicopter({ mass: 8, Ix: 0.25, Iy: 0.30, Iz: 0.35 });
  heli.setState({ pos: [0, 0, 200], vel: [0, 0, 0], angles: [0, 0, 0] });

  const waypoints = [
    [0, 0, 200],
    [500, 0, 200],
    [500, 500, 200],
    [0, 500, 200],
  ];

  const navigator = new WaypointNavigator(waypoints, { cruise: 25, maxAccel: 5, arriveRadius: 3 });

  // Внутренние ПИДы по скоростям (в body) -> целевые углы и тяга
  const pidVx = new PID({ kp: 0.8, ki: 0.1, kd: 0.1, min: -5, max: 5 }); // м/с -> рад (тангаж)
  const pidVy = new PID({ kp: 0.8, ki: 0.1, kd: 0.1, min: -5, max: 5 }); // м/с -> рад (крен)
  const pidVz = new PID({ kp: 2.0, ki: 0.4, kd: 0.1, min: -20, max: 20 }); // выдаёт удельное ускорение (м/с^2)

  // Контуры ориентации -> моменты
  const pidRoll = new PID({ kp: 3.0, ki: 0.2, kd: 0.3, min: -5, max: 5 });
  const pidPitch = new PID({ kp: 3.0, ki: 0.2, kd: 0.3, min: -5, max: 5 });
  const pidYaw = new PID({ kp: 1.5, ki: 0.05, kd: 0.1, min: -2, max: 2 });

  // Номинальная тяга для висения (в Н)
  const thrustHover = heli.m * heli.g;

  const dt = 0.01; // 100 Гц
  const T = 2000; // шагов (20 c)
  const rows = [];

  for (let k = 0; k < T; k += 1) {
    const t = k * dt;

    // Навигатор выдаёт желаемую скорость в инерциальной СК
    const vDesiredI = navigator.desiredVelocity(heli.pos);

    // Переводим желаемую скорость в body, чтобы управлять Vx,Vy
    const R_i2b = rotationInertialToBody(heli.angles[0], heli.angles[1], heli.angles[2]);
    const vDesiredB = mat3MulVec3(R_i2b, vDesiredI);
    const vInertial = mat3MulVec3(rotationBodyToInertial(heli.angles[0], heli.angles[1], heli.angles[2]), heli.vel);

    // Внутренние петли скорости -> целевые углы roll/pitch и приращение тяги
    const pitchCmd = pidVx.update(vDesiredB[0], heli.vel[0], dt); // положительный Vx -> наклон носа вниз
    const rollCmd = pidVy.update(vDesiredB[1], heli.vel[1], dt);
    const aCmd = pidVz.update(vDesiredI[2], vInertial[2], dt); // жел. вертикальная скорость -> требуемое ускорение вниз

    // Наружные контуры ориентации -> моменты
    const Mx = pidRoll.update(rollCmd, heli.angles[0], dt);
    const My = pidPitch.update(pitchCmd, heli.angles[1], dt);
    const Mz = pidYaw.update(0, heli.angles[2], dt);

    // Управления
    const thrust = Math.max(0, thrustHover - aCmd * heli.m); // Н; уменьшить тягу при желаемом ускорении вниз
    heli.setControl({ thrust, Mx, My, Mz });

    heli.step(dt);

    rows.push([
      t.toFixed(3),
      ...heli.pos.map((v) => v.toFixed(3)),
      ...heli.vel.map((v) => v.toFixed(3)),
      ...heli.angles.map((v) => v.toFixed(4)),
      navigator.index,
    ].join(','));
  }

  return rows.join('\n');
}

// Если запускается напрямую через node - пишем CSV
const isMain = process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) {
  const csv = runSimulation();
  const outPath = './out/trajectory.csv';
  fs.mkdirSync('./out', { recursive: true });
  fs.writeFileSync(outPath, 't,x,y,z,Vx,Vy,Vz,roll,pitch,yaw,wp\n' + csv, 'utf8');
  // eslint-disable-next-line no-console
  console.log('CSV сохранён в', outPath);
}

export default runSimulation;
