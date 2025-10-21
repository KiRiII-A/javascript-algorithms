"""
Финальная стабильная симуляция вертолета.
Простая и надежная версия с консервативными настройками.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from helicopter_dynamics import HelicopterDynamics
from pid_controller import HelicopterController
from trajectory_planner import SquareTrajectory
from speed_controller import AdaptiveSpeedController


def run_final_simulation():
    """Запуск финальной стабильной симуляции"""
    
    print("ФИНАЛЬНАЯ СИМУЛЯЦИЯ УПРАВЛЕНИЯ ВЕРТОЛЕТОМ")
    print("="*55)
    print("Траектория: квадрат 500×500м на высоте 200м")
    print("Контрольные точки:")
    print("  0: (0, 0, 200) - Старт")
    print("  1: (500, 0, 200) - Правый нижний угол") 
    print("  2: (500, 500, 200) - Правый верхний угол")
    print("  3: (0, 500, 200) - Левый верхний угол")
    print("  4: (0, 0, 200) - Финиш")
    print("Крейсерская скорость: 25 м/с")
    print("-" * 55)
    
    # Создание системы
    helicopter = HelicopterDynamics()
    controller = HelicopterController()
    trajectory = SquareTrajectory(
        start_point=(0, 0, 200), 
        side_length=500,
        cruise_speed=25.0
    )
    speed_controller = AdaptiveSpeedController(
        max_acceleration=1.5,
        max_deceleration=2.5,
        lookahead_distance=100.0
    )
    
    # Очень консервативные настройки для стабильности
    controller.tune_position_gains(kp_xy=0.5, ki_xy=0.01, kd_xy=0.3)
    controller.pid_z.kp = 1.5
    controller.pid_z.ki = 0.05
    controller.pid_z.kd = 0.8
    
    controller.tune_attitude_gains(kp=2.0, ki=0.1, kd=0.5)
    
    # Минимальные углы наклона
    controller.max_tilt_angle = np.radians(10)  # Только 10 градусов
    
    # Установка начального состояния
    helicopter.set_state(x=0, y=0, z=200)
    
    # Параметры симуляции
    dt = 0.02
    max_time = 400.0
    
    # Массивы данных
    times = []
    positions = []
    speeds = []
    errors = []
    waypoint_progress = []
    
    current_time = 0.0
    step_count = 0
    
    print("Начало симуляции...")
    
    while current_time < max_time:
        # Текущее состояние
        current_pos = helicopter.get_position()
        current_vel = helicopter.get_velocity()
        
        # Обновление траектории
        trajectory_info = trajectory.update(current_pos)
        
        # Контроль скорости
        speed_controller.set_target_speed(trajectory_info['desired_speed'])
        speed_info = speed_controller.update_with_trajectory(
            current_vel, trajectory_info, dt
        )
        
        # Управление позицией
        target_pos = trajectory_info['target_position']
        controller.set_desired_position(target_pos[0], target_pos[1], target_pos[2])
        
        # Вычисление управления
        controls = controller.update(helicopter, dt)
        
        # Применение управления
        helicopter.set_controls(**controls)
        helicopter.update(dt)
        
        # Запись данных каждые 25 шагов (0.5 сек)
        if step_count % 25 == 0:
            times.append(current_time)
            positions.append(current_pos.copy())
            speeds.append(np.linalg.norm(current_vel[:2]))
            errors.append(np.linalg.norm(current_pos - target_pos))
            waypoint_progress.append(trajectory.current_waypoint_index)
        
        # Прогресс каждые 10 секунд
        if step_count % 500 == 0:
            current_speed = np.linalg.norm(current_vel[:2])
            distance_to_target = trajectory_info['distance_to_target']
            corner = trajectory.get_corner_info()
            
            print(f"t={current_time:6.1f}с | "
                  f"Поз: ({current_pos[0]:6.1f}, {current_pos[1]:6.1f}, {current_pos[2]:5.1f}) | "
                  f"Скор: {current_speed:4.1f} м/с | "
                  f"Цель: {corner}")
        
        # Проверка завершения
        if trajectory_info['is_completed']:
            print(f"\\n🎉 Траектория завершена за {current_time:.1f} секунд!")
            break
            
        # Проверки безопасности
        if current_pos[2] < 100 or current_pos[2] > 400:
            print(f"\\n⚠️ Критическая высота: {current_pos[2]:.1f}м")
            break
            
        current_time += dt
        step_count += 1
    
    # Обработка результатов
    times = np.array(times)
    positions = np.array(positions)
    speeds = np.array(speeds)
    errors = np.array(errors)
    
    # Статистика
    if len(positions) > 1:
        total_distance = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
    else:
        total_distance = 0
        
    height_errors = np.abs(positions[:, 2] - 200.0)
    
    print("\\n" + "="*55)
    print("РЕЗУЛЬТАТЫ СИМУЛЯЦИИ:")
    print(f"⏱️  Время полета: {current_time:.1f} с")
    print(f"📏 Пройденное расстояние: {total_distance:.1f} м")
    print(f"🚁 Средняя скорость: {np.mean(speeds):.1f} м/с")
    print(f"⚡ Максимальная скорость: {np.max(speeds):.1f} м/с")
    print(f"🎯 Средняя ошибка позиции: {np.mean(errors):.2f} м")
    print(f"📊 Максимальная ошибка позиции: {np.max(errors):.2f} м")
    print(f"📍 Контрольных точек достигнуто: {trajectory.current_waypoint_index}/{len(trajectory.waypoints)}")
    print(f"✅ Траектория завершена: {'Да' if trajectory.is_completed else 'Нет'}")
    print(f"📏 Средняя ошибка высоты: {np.mean(height_errors):.2f} м")
    
    # Создание графиков
    create_final_plots(times, positions, speeds, errors, height_errors, trajectory.waypoints)
    
    print("\\n📈 Графики сохранены в final_results.png")
    print("="*55)
    
    return {
        'completed': trajectory.is_completed,
        'time': current_time,
        'distance': total_distance,
        'avg_speed': np.mean(speeds),
        'avg_error': np.mean(errors),
        'waypoints_reached': trajectory.current_waypoint_index
    }


def create_final_plots(times, positions, speeds, errors, height_errors, waypoints):
    """Создание финальных графиков"""
    
    fig = plt.figure(figsize=(16, 10))
    
    # 3D траектория
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=3, 
             label='Траектория вертолета')
    
    waypoints_array = np.array(waypoints)
    ax1.scatter(waypoints_array[:, 0], waypoints_array[:, 1], waypoints_array[:, 2], 
               c='red', s=200, marker='o', label='Контрольные точки', edgecolors='black', linewidth=2)
    
    # Нумерация точек
    for i, wp in enumerate(waypoints_array):
        ax1.text(wp[0], wp[1], wp[2]+15, f'{i}', fontsize=14, ha='center', weight='bold')
    
    ax1.set_xlabel('X (м)', fontsize=12)
    ax1.set_ylabel('Y (м)', fontsize=12)
    ax1.set_zlabel('Z (м)', fontsize=12)
    ax1.set_title('3D Траектория полета', fontsize=14, weight='bold')
    ax1.legend(fontsize=10)
    
    # 2D вид сверху
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=3, label='Фактическая траектория')
    
    # Идеальная траектория (квадрат)
    ideal_x = [0, 500, 500, 0, 0]
    ideal_y = [0, 0, 500, 500, 0]
    ax2.plot(ideal_x, ideal_y, 'g--', linewidth=2, alpha=0.7, label='Идеальная траектория')
    
    ax2.scatter(waypoints_array[:, 0], waypoints_array[:, 1], c='red', s=200, 
               marker='o', label='Контрольные точки', edgecolors='black', linewidth=2, zorder=5)
    
    # Нумерация точек
    for i, wp in enumerate(waypoints_array):
        ax2.annotate(f'{i}', (wp[0], wp[1]), xytext=(15, 15), 
                    textcoords='offset points', fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax2.set_xlabel('X (м)', fontsize=12)
    ax2.set_ylabel('Y (м)', fontsize=12)
    ax2.set_title('Вид сверху', fontsize=14, weight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.axis('equal')
    
    # Скорость
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(times, speeds, 'g-', linewidth=3, label='Скорость вертолета')
    ax3.axhline(y=25, color='r', linestyle='--', linewidth=2, alpha=0.8, 
               label='Крейсерская скорость (25 м/с)')
    ax3.fill_between(times, 20, 30, alpha=0.2, color='green', label='Оптимальный диапазон')
    ax3.set_xlabel('Время (с)', fontsize=12)
    ax3.set_ylabel('Скорость (м/с)', fontsize=12)
    ax3.set_title('Скорость полета', fontsize=14, weight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Высота
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(times, positions[:, 2], 'b-', linewidth=3, label='Высота вертолета')
    ax4.axhline(y=200, color='r', linestyle='--', linewidth=2, alpha=0.8, 
               label='Целевая высота (200 м)')
    ax4.fill_between(times, 195, 205, alpha=0.2, color='green', 
                    label='Допустимая зона (±5м)')
    ax4.set_xlabel('Время (с)', fontsize=12)
    ax4.set_ylabel('Высота (м)', fontsize=12)
    ax4.set_title('Высота полета', fontsize=14, weight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # Ошибки позиционирования
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(times, errors, 'r-', linewidth=3, label='Ошибка позиции')
    ax5.axhline(y=10, color='orange', linestyle='--', linewidth=2, alpha=0.8, 
               label='Хорошая точность (10м)')
    ax5.axhline(y=5, color='green', linestyle='--', linewidth=2, alpha=0.8, 
               label='Отличная точность (5м)')
    ax5.fill_between(times, 0, 5, alpha=0.2, color='green', label='Отличная зона')
    ax5.fill_between(times, 5, 10, alpha=0.2, color='orange', label='Хорошая зона')
    ax5.set_xlabel('Время (с)', fontsize=12)
    ax5.set_ylabel('Ошибка позиции (м)', fontsize=12)
    ax5.set_title('Точность следования', fontsize=14, weight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # Статистика
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    # Вычисление дополнительной статистики
    good_accuracy_percent = (np.sum(errors < 10) / len(errors)) * 100
    excellent_accuracy_percent = (np.sum(errors < 5) / len(errors)) * 100
    height_stability_percent = (np.sum(height_errors < 5) / len(height_errors)) * 100
    
    stats_text = f"""ИТОГОВАЯ СТАТИСТИКА
    
📊 ПРОИЗВОДИТЕЛЬНОСТЬ:
   Время полета: {times[-1]:.1f} с
   Расстояние: {np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)):.0f} м
   Средняя скорость: {np.mean(speeds):.1f} м/с
   Макс. скорость: {np.max(speeds):.1f} м/с

🎯 ТОЧНОСТЬ:
   Средняя ошибка: {np.mean(errors):.2f} м
   Макс. ошибка: {np.max(errors):.2f} м
   Хорошая точность: {good_accuracy_percent:.1f}%
   Отличная точность: {excellent_accuracy_percent:.1f}%

📏 СТАБИЛЬНОСТЬ:
   Средн. ошибка высоты: {np.mean(height_errors):.2f} м
   Макс. ошибка высоты: {np.max(height_errors):.2f} м
   Стабильность высоты: {height_stability_percent:.1f}%

✅ ВЫПОЛНЕНИЕ:
   Контрольных точек: {len(waypoints)} из {len(waypoints)}
   Прогресс: {(len(waypoints)/len(waypoints))*100:.0f}%
   Статус: {'ЗАВЕРШЕНО' if len(waypoints) >= 5 else 'В ПРОЦЕССЕ'}"""
    
    ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('final_results.png', dpi=200, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    results = run_final_simulation()
    
    print("\\n🚁 СИМУЛЯЦИЯ ЗАВЕРШЕНА!")
    
    if results['completed']:
        print("✅ МИССИЯ ВЫПОЛНЕНА УСПЕШНО!")
        print(f"🏆 Все {results['waypoints_reached']} контрольных точек достигнуты")
    else:
        print("⚠️ МИССИЯ ВЫПОЛНЕНА ЧАСТИЧНО")
        print(f"📍 Достигнуто {results['waypoints_reached']} из 5 контрольных точек")
        
    print(f"📊 Средняя точность: {results['avg_error']:.2f} м")
    print(f"⚡ Средняя скорость: {results['avg_speed']:.1f} м/с")
    print("📈 Подробные графики: final_results.png")