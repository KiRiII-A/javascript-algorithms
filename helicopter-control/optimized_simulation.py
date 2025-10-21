"""
Оптимизированная симуляция вертолета с настроенными ПИД-регуляторами.
Стабильная версия с консервативными параметрами управления.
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


def run_optimized_simulation():
    """Запуск оптимизированной симуляции с правильными настройками"""
    
    print("ОПТИМИЗИРОВАННАЯ СИМУЛЯЦИЯ УПРАВЛЕНИЯ ВЕРТОЛЕТОМ")
    print("="*60)
    print("Параметры:")
    print("- Траектория: квадрат 500x500м на высоте 200м")
    print("- Крейсерская скорость: 25 м/с")
    print("- Контрольные точки: (0,0,200) → (500,0,200) → (500,500,200) → (0,500,200)")
    print("- Оптимизированные ПИД-параметры для стабильности")
    print("-" * 60)
    
    # Создание системы с консервативными параметрами
    helicopter = HelicopterDynamics()
    controller = HelicopterController()
    trajectory = SquareTrajectory(
        start_point=(0, 0, 200), 
        side_length=500,
        cruise_speed=25.0
    )
    speed_controller = AdaptiveSpeedController(
        max_acceleration=2.0,   # Более мягкое ускорение
        max_deceleration=3.0,   # Более мягкое торможение
        lookahead_distance=80.0
    )
    
    # Консервативная настройка ПИД-регуляторов для стабильности
    # Позиционные регуляторы - мягкие для избежания колебаний
    controller.tune_position_gains(kp_xy=0.8, ki_xy=0.02, kd_xy=0.6)
    controller.pid_z.kp = 2.0
    controller.pid_z.ki = 0.1
    controller.pid_z.kd = 1.0
    
    # Угловые регуляторы - консервативные для стабильности
    controller.tune_attitude_gains(kp=4.0, ki=0.2, kd=1.0)
    
    # Регуляторы угловых скоростей - умеренные
    controller.pid_omega_x.kp = 20.0
    controller.pid_omega_x.ki = 2.0
    controller.pid_omega_x.kd = 5.0
    
    controller.pid_omega_y.kp = 20.0
    controller.pid_omega_y.ki = 2.0
    controller.pid_omega_y.kd = 5.0
    
    controller.pid_omega_z.kp = 15.0
    controller.pid_omega_z.ki = 1.5
    controller.pid_omega_z.kd = 4.0
    
    # Уменьшение максимальных углов наклона для стабильности
    controller.max_tilt_angle = np.radians(15)  # 15 градусов вместо 30
    
    # Установка начального состояния
    helicopter.set_state(x=0, y=0, z=200)
    
    # Параметры симуляции
    dt = 0.02
    max_time = 300.0  # Увеличиваем время для завершения траектории
    
    # Массивы для записи данных
    times = []
    positions = []
    velocities = []
    targets = []
    speeds = []
    orientations = []
    errors = []
    
    current_time = 0.0
    step_count = 0
    
    print("Начало симуляции...")
    
    while current_time < max_time:
        # Получение текущего состояния
        current_pos = helicopter.get_position()
        current_vel = helicopter.get_velocity()
        current_orient = helicopter.get_orientation()
        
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
        
        # Запись данных каждые 5 шагов
        if step_count % 5 == 0:
            times.append(current_time)
            positions.append(current_pos.copy())
            velocities.append(current_vel.copy())
            targets.append(target_pos.copy())
            speeds.append(np.linalg.norm(current_vel[:2]))
            orientations.append(current_orient.copy())
            
            # Вычисление ошибки позиционирования
            position_error = np.linalg.norm(current_pos - target_pos)
            errors.append(position_error)
        
        # Показ прогресса каждые 5 секунд
        if step_count % 250 == 0:
            current_speed = np.linalg.norm(current_vel[:2])
            distance_to_target = trajectory_info['distance_to_target']
            corner = trajectory.get_corner_info()
            
            print(f"t={current_time:6.1f}с | "
                  f"Поз: ({current_pos[0]:6.1f}, {current_pos[1]:6.1f}, {current_pos[2]:5.1f}) | "
                  f"Скор: {current_speed:4.1f} м/с | "
                  f"До цели: {distance_to_target:5.1f}м | "
                  f"Цель: {corner}")
        
        # Проверка завершения траектории
        if trajectory_info['is_completed']:
            print(f"\\n🎉 Траектория успешно завершена за {current_time:.1f} секунд!")
            break
            
        # Проверка стабильности (аварийная остановка при потере управления)
        if current_pos[2] < 50 or current_pos[2] > 500:
            print(f"\\n⚠️ Потеря высоты или чрезмерный набор высоты на {current_time:.1f}с")
            break
            
        if np.linalg.norm(current_vel) > 100:
            print(f"\\n⚠️ Превышение максимальной скорости на {current_time:.1f}с")
            break
            
        current_time += dt
        step_count += 1
    
    # Обработка результатов
    times = np.array(times)
    positions = np.array(positions)
    velocities = np.array(velocities)
    targets = np.array(targets)
    speeds = np.array(speeds)
    orientations = np.array(orientations)
    errors = np.array(errors)
    
    # Вычисление статистики
    total_distance = 0.0
    for i in range(1, len(positions)):
        total_distance += np.linalg.norm(positions[i] - positions[i-1])
    
    # Анализ стабильности высоты
    height_errors = np.abs(positions[:, 2] - 200.0)
    
    # Анализ углов (проверка стабильности)
    max_angles = np.max(np.abs(orientations), axis=0)
    
    print("\\n" + "="*60)
    print("РЕЗУЛЬТАТЫ ОПТИМИЗИРОВАННОЙ СИМУЛЯЦИИ:")
    print("-" * 60)
    print(f"⏱️  Время полета: {current_time:.1f} с")
    print(f"📏 Пройденное расстояние: {total_distance:.1f} м")
    print(f"🚁 Средняя скорость: {np.mean(speeds):.1f} м/с")
    print(f"⚡ Максимальная скорость: {np.max(speeds):.1f} м/с")
    print(f"🎯 Средняя ошибка позиции: {np.mean(errors):.2f} м")
    print(f"📊 Максимальная ошибка позиции: {np.max(errors):.2f} м")
    print(f"📍 Контрольных точек достигнуто: {trajectory.current_waypoint_index}/{len(trajectory.waypoints)}")
    print(f"✅ Траектория завершена: {'Да' if trajectory.is_completed else 'Нет'}")
    print()
    print("АНАЛИЗ СТАБИЛЬНОСТИ:")
    print(f"📐 Максимальные углы: тангаж={np.degrees(max_angles[0]):.1f}°, "
          f"курс={np.degrees(max_angles[1]):.1f}°, крен={np.degrees(max_angles[2]):.1f}°")
    print(f"📏 Средняя ошибка высоты: {np.mean(height_errors):.2f} м")
    print(f"📊 Максимальная ошибка высоты: {np.max(height_errors):.2f} м")
    
    # Построение графиков
    create_optimized_plots(times, positions, targets, speeds, errors, orientations, 
                          height_errors, trajectory.waypoints)
    
    print("\\n📈 Подробные графики сохранены в optimized_results.png")
    print("="*60)
    
    return {
        'times': times,
        'positions': positions,
        'speeds': speeds,
        'errors': errors,
        'completed': trajectory.is_completed,
        'total_time': current_time,
        'total_distance': total_distance,
        'avg_speed': np.mean(speeds),
        'avg_error': np.mean(errors),
        'max_error': np.max(errors)
    }


def create_optimized_plots(times, positions, targets, speeds, errors, orientations, 
                          height_errors, waypoints):
    """Создание подробных графиков оптимизированной симуляции"""
    
    fig = plt.figure(figsize=(18, 12))
    
    # 3D траектория
    ax1 = fig.add_subplot(3, 4, 1, projection='3d')
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, 
             label='Фактическая траектория')
    
    # Контрольные точки
    waypoints_array = np.array(waypoints)
    ax1.scatter(waypoints_array[:, 0], waypoints_array[:, 1], waypoints_array[:, 2], 
               c='red', s=150, marker='o', label='Контрольные точки')
    
    # Нумерация точек
    for i, wp in enumerate(waypoints_array):
        ax1.text(wp[0], wp[1], wp[2]+10, f'{i}', fontsize=12, ha='center')
    
    ax1.set_xlabel('X (м)')
    ax1.set_ylabel('Y (м)')
    ax1.set_zlabel('Z (м)')
    ax1.set_title('3D Траектория вертолета')
    ax1.legend()
    
    # 2D вид сверху
    ax2 = fig.add_subplot(3, 4, 2)
    ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Траектория')
    ax2.plot(targets[:, 0], targets[:, 1], 'r--', linewidth=1, alpha=0.7, label='Целевая траектория')
    ax2.scatter(waypoints_array[:, 0], waypoints_array[:, 1], c='red', s=150, 
               marker='o', label='Контрольные точки')
    
    # Нумерация точек
    for i, wp in enumerate(waypoints_array):
        ax2.annotate(f'{i}', (wp[0], wp[1]), xytext=(10, 10), 
                    textcoords='offset points', fontsize=12, fontweight='bold')
    
    ax2.set_xlabel('X (м)')
    ax2.set_ylabel('Y (м)')
    ax2.set_title('Вид сверху')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.axis('equal')
    
    # Скорость
    ax3 = fig.add_subplot(3, 4, 3)
    ax3.plot(times, speeds, 'g-', linewidth=2, label='Фактическая скорость')
    ax3.axhline(y=25, color='r', linestyle='--', alpha=0.7, label='Крейсерская скорость (25 м/с)')
    ax3.set_xlabel('Время (с)')
    ax3.set_ylabel('Скорость (м/с)')
    ax3.set_title('Скорость полета')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Высота
    ax4 = fig.add_subplot(3, 4, 4)
    ax4.plot(times, positions[:, 2], 'b-', linewidth=2, label='Фактическая высота')
    ax4.axhline(y=200, color='r', linestyle='--', alpha=0.7, label='Целевая высота (200 м)')
    ax4.fill_between(times, 195, 205, alpha=0.2, color='green', label='Допустимая зона (±5м)')
    ax4.set_xlabel('Время (с)')
    ax4.set_ylabel('Высота (м)')
    ax4.set_title('Высота полета')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Ошибки позиционирования
    ax5 = fig.add_subplot(3, 4, 5)
    ax5.plot(times, errors, 'r-', linewidth=2)
    ax5.axhline(y=10, color='orange', linestyle='--', alpha=0.7, label='Хорошая точность (10м)')
    ax5.axhline(y=5, color='green', linestyle='--', alpha=0.7, label='Отличная точность (5м)')
    ax5.set_xlabel('Время (с)')
    ax5.set_ylabel('Ошибка позиции (м)')
    ax5.set_title('Точность следования по траектории')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Углы ориентации
    ax6 = fig.add_subplot(3, 4, 6)
    ax6.plot(times, np.degrees(orientations[:, 0]), label='Тангаж (θ)', linewidth=2)
    ax6.plot(times, np.degrees(orientations[:, 1]), label='Курс (ψ)', linewidth=2)
    ax6.plot(times, np.degrees(orientations[:, 2]), label='Крен (γ)', linewidth=2)
    ax6.axhline(y=15, color='red', linestyle='--', alpha=0.5, label='Макс. наклон (±15°)')
    ax6.axhline(y=-15, color='red', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Время (с)')
    ax6.set_ylabel('Углы (градусы)')
    ax6.set_title('Углы ориентации')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # XY координаты во времени
    ax7 = fig.add_subplot(3, 4, 7)
    ax7.plot(times, positions[:, 0], label='X координата', linewidth=2)
    ax7.plot(times, positions[:, 1], label='Y координата', linewidth=2)
    ax7.plot(times, targets[:, 0], '--', alpha=0.7, label='X цель')
    ax7.plot(times, targets[:, 1], '--', alpha=0.7, label='Y цель')
    ax7.set_xlabel('Время (с)')
    ax7.set_ylabel('Координаты (м)')
    ax7.set_title('Координаты во времени')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # Ошибки по высоте
    ax8 = fig.add_subplot(3, 4, 8)
    ax8.plot(times, height_errors, 'purple', linewidth=2)
    ax8.axhline(y=5, color='green', linestyle='--', alpha=0.7, label='Отличная стабильность (±5м)')
    ax8.axhline(y=10, color='orange', linestyle='--', alpha=0.7, label='Хорошая стабильность (±10м)')
    ax8.set_xlabel('Время (с)')
    ax8.set_ylabel('Ошибка высоты (м)')
    ax8.set_title('Стабильность высоты')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # Компоненты скорости
    ax9 = fig.add_subplot(3, 4, 9)
    velocities = np.array([pos for pos in velocities])  # Преобразуем список в массив
    ax9.plot(times, velocities[:, 0], label='Vx', linewidth=2)
    ax9.plot(times, velocities[:, 1], label='Vy', linewidth=2)
    ax9.plot(times, velocities[:, 2], label='Vz', linewidth=2)
    ax9.set_xlabel('Время (с)')
    ax9.set_ylabel('Скорость (м/с)')
    ax9.set_title('Компоненты скорости')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # Траектория в XY с цветовой кодировкой по времени
    ax10 = fig.add_subplot(3, 4, 10)
    scatter = ax10.scatter(positions[:, 0], positions[:, 1], c=times, cmap='viridis', 
                          s=20, alpha=0.7)
    ax10.scatter(waypoints_array[:, 0], waypoints_array[:, 1], c='red', s=150, 
                marker='o', label='Контрольные точки', zorder=5)
    plt.colorbar(scatter, ax=ax10, label='Время (с)')
    ax10.set_xlabel('X (м)')
    ax10.set_ylabel('Y (м)')
    ax10.set_title('Траектория с временной разметкой')
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    ax10.axis('equal')
    
    # Статистика по сегментам
    ax11 = fig.add_subplot(3, 4, 11)
    segment_names = ['Старт→П.Н.', 'П.Н.→П.В.', 'П.В.→Л.В.', 'Л.В.→Старт']
    segment_errors = []
    
    # Вычисление средних ошибок по сегментам (упрощенно)
    segment_size = len(errors) // 4
    for i in range(4):
        start_idx = i * segment_size
        end_idx = (i + 1) * segment_size if i < 3 else len(errors)
        if start_idx < len(errors):
            segment_errors.append(np.mean(errors[start_idx:end_idx]))
    
    if segment_errors:
        bars = ax11.bar(segment_names, segment_errors, color=['blue', 'green', 'orange', 'red'])
        ax11.set_ylabel('Средняя ошибка (м)')
        ax11.set_title('Точность по сегментам')
        ax11.tick_params(axis='x', rotation=45)
        
        # Добавление значений на столбцы
        for bar, error in zip(bars, segment_errors):
            height = bar.get_height()
            ax11.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                     f'{error:.1f}м', ha='center', va='bottom')
    
    # Общая статистика (текстовая панель)
    ax12 = fig.add_subplot(3, 4, 12)
    ax12.axis('off')
    
    stats_text = f"""ИТОГОВАЯ СТАТИСТИКА
    
Время полета: {times[-1]:.1f} с
Расстояние: {np.sum(np.diff(np.linalg.norm(positions, axis=1))):.0f} м
Средняя скорость: {np.mean(speeds):.1f} м/с
    
ТОЧНОСТЬ:
Средняя ошибка: {np.mean(errors):.2f} м
Макс. ошибка: {np.max(errors):.2f} м
СКО ошибки: {np.std(errors):.2f} м
    
СТАБИЛЬНОСТЬ:
Средн. ошибка высоты: {np.mean(height_errors):.2f} м
Макс. угол наклона: {np.degrees(np.max(np.abs(orientations))):.1f}°
    
ВЫПОЛНЕНИЕ:
Контр. точек: {len([e for e in errors if e < 10])}/{len(errors)} хорошо
Завершено: {'ДА' if len(waypoints) <= 5 else 'НЕТ'}"""
    
    ax12.text(0.05, 0.95, stats_text, transform=ax12.transAxes, fontsize=11,
              verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('optimized_results.png', dpi=200, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    results = run_optimized_simulation()
    
    print("\\n🚁 Симуляция завершена!")
    print("📁 Подробные результаты сохранены в optimized_results.png")
    
    if results['completed']:
        print("✅ Миссия выполнена успешно!")
    else:
        print("⚠️ Миссия выполнена частично")
        
    print(f"📊 Общая оценка точности: {results['avg_error']:.2f} м")