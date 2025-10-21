const fs = require('fs');
const path = require('path');
const { Helicopter } = require('./dynamics');
const HelicopterController = require('./controller');

function runSimulation({ waypoints, dt = 0.02, tMax = 2000, outCsv = null }) {
  const heli = new Helicopter();
  const ctrl = new HelicopterController();

  // Инициализация по первой точке: поставить на высоту/позицию старта
  const [x0, y0, z0] = waypoints[0];
  heli.setState({ x: x0, y: y0, z: z0, Vx: 0, Vy: 0, Vz: 0 });

  const rows = ['t,x,y,z,Vx,Vy,Vz,roll,pitch,yaw,wpIndex'];

  for (let t = 0, step = 0; t <= tMax; t += dt, step += 1) {
    const cmd = ctrl.update(dt, heli, waypoints);
    heli.step(dt, cmd);

    if (step % 5 === 0) { // реже логируем
      const s = heli.getState();
      rows.push([
        t.toFixed(2),
        s.x.toFixed(3), s.y.toFixed(3), s.z.toFixed(3),
        s.Vx.toFixed(3), s.Vy.toFixed(3), s.Vz.toFixed(3),
        s.roll.toFixed(4), s.pitch.toFixed(4), s.yaw.toFixed(4),
        ctrl.currentWpIndex,
      ].join(','));

      // Завершим, если дошли до последней точки и почти остановились
      const last = waypoints[waypoints.length - 1];
      const dxy = Math.hypot(last[0] - s.x, last[1] - s.y);
      const dh = Math.abs(last[2] - s.z);
      const speed = Math.hypot(s.Vx, s.Vy, s.Vz);
      if (ctrl.currentWpIndex === waypoints.length - 1 && dxy < 3 && dh < 1 && speed < 0.5) break;
    }
  }

  if (outCsv) {
    const p = path.resolve(outCsv);
    fs.writeFileSync(p, rows.join('\n'));
    return p;
  }
  return rows.join('\n');
}

module.exports = { runSimulation };
