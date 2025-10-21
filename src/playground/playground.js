/* eslint-disable */
// Симуляция вертолёта по маршруту.
const { runSimulation } = require('./helicopter/sim');

const waypoints = [
  [0, 0, 200],
  [500, 0, 200],
  [500, 500, 200],
  [0, 500, 200],
];

const csv = runSimulation({ waypoints, dt: 0.02, tMax: 5000 });
console.log(csv.split('\n').slice(0, 10).join('\n'));
