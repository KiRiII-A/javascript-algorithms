"""
Демонстрационная симуляция вертолета.
Короткая версия для быстрой демонстрации работы системы.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Использовать backend без GUI
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from helicopter_dynamics import HelicopterDynamics
from pid_controller import HelicopterController
from trajectory_planner import SquareTrajectory
from speed_controller import AdaptiveSpeedController


def run_demo_simulation():
    """Запуск демонстрационной симуляции"""
    
    print("ДЕМОНСТРАЦИОННАЯ СИМУЛЯЦИЯ ВЕРТОЛЕТА")
    print("="*50)
    print("Параметры:")
    print("- Траектория: квадрат 300x300м на высоте 200м")
    print("- Крейсерская скорость: 20 м/с")
    print("- Время симуляции: ~60 секунд")
    print("- Контрольные точки с автоматическим замедлением")
    print("-" * 50)
    
    # Создание системы
    helicopter = HelicopterDynamics()
    controller = HelicopterController()
    trajectory = SquareTrajectory(
        start_point=(0, 0, 200), 
        side_length=300,  # Меньший квадрат для быстрой демонстрации
        cruise_speed=20.0  # Немного меньшая скорость
    )
    speed_controller = AdaptiveSpeedController(
        max_acceleration=4.0,
        max_deceleration=6.0,
        lookahead_distance=60.0
    )
    
    # Настройка ПИД-регуляторов для лучшей производительности
    controller.tune_position_gains(kp_xy=2.5, ki_xy=0.08, kd_xy=1.2)
    controller.tune_attitude_gains(kp=12.0, ki=1.2, kd=2.0)
    
    # Установка начального состояния
    helicopter.set_state(x=0, y=0, z=200)
    
    # Параметры симуляции
    dt = 0.02
    max_time = 120.0  # Максимальное время симуляции
    
    # Массивы для записи данных
    times = []
    positions = []
    velocities = []
    targets = []
    speeds = []
    waypoint_indices = []
    
    current_time = 0.0
    step_count = 0
    
    print("Начало симуляции...")
    
    while current_time < max_time:
        # Получение текущего состояния
        current_pos = helicopter.get_position()
        current_vel = helicopter.get_velocity()
        
        # Обновление планировщика траектории
        trajectory_info = trajectory.update(current_pos)
        
        # Обновление контроллера скорости
        speed_controller.set_target_speed(trajectory_info['desired_speed'])
        speed_info = speed_controller.update_with_trajectory(
            current_vel, trajectory_info, dt
        )
        
        # Установка целевой позиции для контроллера
        target_pos = trajectory_info['target_position']
        controller.set_desired_position(target_pos[0], target_pos[1], target_pos[2])
        
        # Вычисление управляющих воздействий
        controls = controller.update(helicopter, dt)
        
        # Применение управления к вертолету
        helicopter.set_controls(**controls)
        helicopter.update(dt)
        
        # Запись данных каждые 10 шагов (для экономии памяти)
        if step_count % 10 == 0:
            times.append(current_time)
            positions.append(current_pos.copy())
            velocities.append(current_vel.copy())
            targets.append(target_pos.copy())
            speeds.append(np.linalg.norm(current_vel[:2]))
            waypoint_indices.append(trajectory.current_waypoint_index)
        
        # Показ прогресса каждые 2 секунды
        if step_count % 100 == 0:
            current_speed = np.linalg.norm(current_vel[:2])
            distance_to_target = trajectory_info['distance_to_target']
            corner = trajectory.get_corner_info()
            
            print(f"t={current_time:5.1f}с | "
                  f"Поз: ({current_pos[0]:6.1f}, {current_pos[1]:6.1f}, {current_pos[2]:5.1f}) | "
                  f"Скор: {current_speed:4.1f} м/с | "
                  f"До цели: {distance_to_target:5.1f}м | "
                  f"Угол: {corner}")
        
        # Проверка завершения траектории
        if trajectory_info['is_completed']:
            print(f"\\nТраектория завершена за {current_time:.1f} секунд!")
            break
            
        current_time += dt
        step_count += 1
    
    # Обработка результатов
    times = np.array(times)
    positions = np.array(positions)
    velocities = np.array(velocities)
    targets = np.array(targets)
    speeds = np.array(speeds)
    
    # Вычисление статистики
    total_distance = 0.0
    for i in range(1, len(positions)):
        total_distance += np.linalg.norm(positions[i] - positions[i-1])
    
    position_errors = []
    for i in range(len(positions)):
        error = np.linalg.norm(positions[i] - targets[i])
        position_errors.append(error)
    
    print("\\n" + "="*50)
    print("РЕЗУЛЬТАТЫ СИМУЛЯЦИИ:")
    print(f"Время полета: {current_time:.1f} с")
    print(f"Пройденное расстояние: {total_distance:.1f} м")
    print(f"Средняя скорость: {np.mean(speeds):.1f} м/с")
    print(f"Максимальная скорость: {np.max(speeds):.1f} м/с")
    print(f"Средняя ошибка позиции: {np.mean(position_errors):.2f} м")
    print(f"Максимальная ошибка позиции: {np.max(position_errors):.2f} м")
    print(f"Контрольных точек достигнуто: {trajectory.current_waypoint_index}/{len(trajectory.waypoints)}")
    print(f"Траектория завершена: {'Да' if trajectory.is_completed else 'Нет'}")
    
    # Построение графиков
    create_demo_plots(times, positions, targets, speeds, position_errors, trajectory.waypoints)
    
    print("\\nГрафики сохранены в demo_results.png")
    print("="*50)
    
    return {
        'times': times,
        'positions': positions,
        'speeds': speeds,
        'errors': position_errors,
        'completed': trajectory.is_completed
    }


def create_demo_plots(times, positions, targets, speeds, errors, waypoints):
    """Создание графиков результатов демонстрации"""
    
    fig = plt.figure(figsize=(15, 10))
    
    # 3D траектория
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, label='Фактическая траектория')
    
    # Контрольные точки
    waypoints_array = np.array(waypoints)
    ax1.scatter(waypoints_array[:, 0], waypoints_array[:, 1], waypoints_array[:, 2], 
               c='red', s=100, marker='o', label='Контрольные точки')
    
    ax1.set_xlabel('X (м)')
    ax1.set_ylabel('Y (м)')
    ax1.set_zlabel('Z (м)')
    ax1.set_title('3D Траектория вертолета')
    ax1.legend()
    
    # 2D вид сверху
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Траектория')
    ax2.scatter(waypoints_array[:, 0], waypoints_array[:, 1], c='red', s=100, marker='o', label='Контрольные точки')
    
    # Нумерация точек
    for i, wp in enumerate(waypoints_array):
        ax2.annotate(f'{i}', (wp[0], wp[1]), xytext=(5, 5), textcoords='offset points')
    
    ax2.set_xlabel('X (м)')
    ax2.set_ylabel('Y (м)')
    ax2.set_title('Вид сверху')
    ax2.legend()
    ax2.grid(True)
    ax2.axis('equal')
    
    # Скорость
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(times, speeds, 'g-', linewidth=2)
    ax3.axhline(y=20, color='r', linestyle='--', alpha=0.7, label='Крейсерская скорость')
    ax3.set_xlabel('Время (с)')
    ax3.set_ylabel('Скорость (м/с)')
    ax3.set_title('Скорость полета')
    ax3.legend()
    ax3.grid(True)
    
    # Высота
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(times, positions[:, 2], 'b-', linewidth=2)
    ax4.axhline(y=200, color='r', linestyle='--', alpha=0.7, label='Целевая высота')
    ax4.set_xlabel('Время (с)')
    ax4.set_ylabel('Высота (м)')
    ax4.set_title('Высота полета')
    ax4.legend()
    ax4.grid(True)
    
    # Ошибки позиционирования
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(times, errors, 'r-', linewidth=2)
    ax5.set_xlabel('Время (с)')
    ax5.set_ylabel('Ошибка позиции (м)')
    ax5.set_title('Точность следования')
    ax5.grid(True)
    
    # XY координаты во времени
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(times, positions[:, 0], label='X координата', linewidth=2)
    ax6.plot(times, positions[:, 1], label='Y координата', linewidth=2)
    ax6.set_xlabel('Время (с)')
    ax6.set_ylabel('Координаты (м)')
    ax6.set_title('Координаты во времени')
    ax6.legend()
    ax6.grid(True)
    
    plt.tight_layout()
    plt.savefig('demo_results.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    results = run_demo_simulation()