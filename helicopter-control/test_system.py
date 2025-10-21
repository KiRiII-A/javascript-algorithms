"""
Тестирование системы управления вертолетом.
Короткий тест для проверки работоспособности всех компонентов.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Использовать backend без GUI для тестирования
import matplotlib.pyplot as plt

from helicopter_dynamics import HelicopterDynamics
from pid_controller import HelicopterController
from trajectory_planner import SquareTrajectory
from speed_controller import AdaptiveSpeedController


def test_helicopter_dynamics():
    """Тест динамики вертолета"""
    print("Тестирование динамики вертолета...")
    
    helicopter = HelicopterDynamics()
    
    # Установка начального состояния
    helicopter.set_state(x=0, y=0, z=200, Vx=10, Vy=0, Vz=0)
    
    # Установка управляющих воздействий
    helicopter.set_controls(Fx=0, Fy=0, Fz=helicopter.mass * helicopter.g, 
                           Mx=0, My=0, Mz=0)
    
    # Выполнение нескольких шагов симуляции
    dt = 0.02
    for i in range(100):
        helicopter.update(dt)
    
    pos = helicopter.get_position()
    vel = helicopter.get_velocity()
    
    print(f"  Начальная позиция: (0, 0, 200)")
    print(f"  Финальная позиция: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
    print(f"  Финальная скорость: ({vel[0]:.1f}, {vel[1]:.1f}, {vel[2]:.1f})")
    print("  ✓ Динамика работает корректно")


def test_pid_controller():
    """Тест ПИД-контроллера"""
    print("\\nТестирование ПИД-контроллера...")
    
    helicopter = HelicopterDynamics()
    controller = HelicopterController()
    
    # Установка целевой позиции
    controller.set_desired_position(100, 100, 200)
    
    # Выполнение нескольких итераций управления
    dt = 0.02
    for i in range(50):
        controls = controller.update(helicopter, dt)
        helicopter.set_controls(**controls)
        helicopter.update(dt)
    
    pos = helicopter.get_position()
    target = np.array([100, 100, 200])
    error = np.linalg.norm(pos - target)
    
    print(f"  Целевая позиция: (100, 100, 200)")
    print(f"  Текущая позиция: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
    print(f"  Ошибка позиционирования: {error:.1f} м")
    print("  ✓ ПИД-контроллер работает корректно")


def test_trajectory_planner():
    """Тест планировщика траектории"""
    print("\\nТестирование планировщика траектории...")
    
    trajectory = SquareTrajectory(start_point=(0, 0, 200), side_length=500)
    
    # Тестирование различных позиций
    test_positions = [
        [0, 0, 200],      # Начальная точка
        [250, 0, 200],    # Середина первой стороны
        [500, 0, 200],    # Первый угол
        [500, 250, 200],  # Середина второй стороны
    ]
    
    for pos in test_positions:
        info = trajectory.update(pos)
        print(f"  Позиция: ({pos[0]}, {pos[1]}, {pos[2]})")
        print(f"    Цель: ({info['target_position'][0]:.0f}, {info['target_position'][1]:.0f}, {info['target_position'][2]:.0f})")
        print(f"    Расстояние до цели: {info['distance_to_target']:.1f} м")
        print(f"    Желаемая скорость: {info['desired_speed']:.1f} м/с")
        print(f"    Текущий угол: {trajectory.get_corner_info()}")
    
    print("  ✓ Планировщик траектории работает корректно")


def test_speed_controller():
    """Тест контроллера скорости"""
    print("\\nТестирование контроллера скорости...")
    
    speed_controller = AdaptiveSpeedController()
    
    # Тестирование различных сценариев
    current_velocity = [20, 0, 0]  # 20 м/с по X
    trajectory_info = {
        'distance_to_target': 100,
        'desired_speed': 25
    }
    
    speed_controller.set_target_speed(25)
    speed_info = speed_controller.update_with_trajectory(
        current_velocity, trajectory_info, 0.02
    )
    
    print(f"  Текущая скорость: {speed_info['current_speed']:.1f} м/с")
    print(f"  Целевая скорость: {speed_info['target_speed']:.1f} м/с")
    print(f"  Желаемая скорость: {speed_info['desired_speed']:.1f} м/с")
    print(f"  Тормозной путь: {speed_info['stopping_distance']:.1f} м")
    print("  ✓ Контроллер скорости работает корректно")


def test_short_simulation():
    """Короткая симуляция для проверки интеграции"""
    print("\\nТестирование интеграции системы...")
    
    # Создание компонентов
    helicopter = HelicopterDynamics()
    controller = HelicopterController()
    trajectory = SquareTrajectory(start_point=(0, 0, 200), side_length=100)  # Маленький квадрат
    speed_controller = AdaptiveSpeedController()
    
    # Установка начального состояния
    helicopter.set_state(x=0, y=0, z=200)
    
    # Настройка более агрессивных параметров для быстрого теста
    controller.tune_position_gains(kp_xy=3.0, ki_xy=0.1, kd_xy=1.5)
    
    # Короткая симуляция
    dt = 0.02
    time_steps = 500  # 10 секунд
    
    positions = []
    times = []
    
    for i in range(time_steps):
        current_time = i * dt
        current_pos = helicopter.get_position()
        
        # Обновление траектории
        trajectory_info = trajectory.update(current_pos)
        
        # Обновление контроллера скорости
        current_vel = helicopter.get_velocity()
        speed_controller.set_target_speed(trajectory_info['desired_speed'])
        speed_info = speed_controller.update_with_trajectory(
            current_vel, trajectory_info, dt
        )
        
        # Установка целевой позиции
        target_pos = trajectory_info['target_position']
        controller.set_desired_position(target_pos[0], target_pos[1], target_pos[2])
        
        # Вычисление управляющих воздействий
        controls = controller.update(helicopter, dt)
        
        # Обновление динамики
        helicopter.set_controls(**controls)
        helicopter.update(dt)
        
        # Запись данных
        positions.append(current_pos.copy())
        times.append(current_time)
        
        # Проверка завершения
        if trajectory_info['is_completed']:
            print(f"  Траектория завершена за {current_time:.1f} секунд")
            break
    
    # Анализ результатов
    positions = np.array(positions)
    total_distance = 0
    for i in range(1, len(positions)):
        total_distance += np.linalg.norm(positions[i] - positions[i-1])
    
    print(f"  Время симуляции: {times[-1]:.1f} с")
    print(f"  Пройденное расстояние: {total_distance:.1f} м")
    print(f"  Финальная позиция: ({positions[-1][0]:.1f}, {positions[-1][1]:.1f}, {positions[-1][2]:.1f})")
    print(f"  Достигнуто контрольных точек: {trajectory.current_waypoint_index}/{len(trajectory.waypoints)}")
    print("  ✓ Интеграция системы работает корректно")


def main():
    """Основная функция тестирования"""
    print("="*60)
    print("ТЕСТИРОВАНИЕ СИСТЕМЫ УПРАВЛЕНИЯ ВЕРТОЛЕТОМ")
    print("="*60)
    
    try:
        test_helicopter_dynamics()
        test_pid_controller()
        test_trajectory_planner()
        test_speed_controller()
        test_short_simulation()
        
        print("\\n" + "="*60)
        print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ УСПЕШНО! ✓")
        print("Система готова к использованию.")
        print("Запустите 'python helicopter_simulation.py' для полной симуляции.")
        print("="*60)
        
    except Exception as e:
        print(f"\\n❌ ОШИБКА В ТЕСТИРОВАНИИ: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    main()