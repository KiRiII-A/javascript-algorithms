#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Симуляция полета вертолета по заданной траектории с ПИД-регуляторами

Математическая модель основана на уравнениях динамики БПЛА:
1. Уравнения поступательного движения
2. Уравнения вращательного движения
3. Уравнения ориентации (углы Эйлера)
4. Уравнения положения

Траектория: (0,0,200) -> (500,0,200) -> (500,500,200) -> (0,500,200)
Крейсерская скорость: 25 м/с
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation


class PIDController:
    """ПИД-регулятор для управления углами"""
    
    def __init__(self, kp, ki, kd, limit=None):
        """
        Инициализация ПИД-регулятора
        
        Args:
            kp: Пропорциональный коэффициент
            ki: Интегральный коэффициент
            kd: Дифференциальный коэффициент
            limit: Ограничение выходного сигнала (tuple: (min, max))
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = limit
        
        self.integral = 0.0
        self.previous_error = 0.0
        
    def compute(self, error, dt):
        """
        Вычисление управляющего сигнала
        
        Args:
            error: Ошибка (разница между заданием и текущим значением)
            dt: Временной шаг
            
        Returns:
            Управляющий сигнал
        """
        # Пропорциональная составляющая
        p_term = self.kp * error
        
        # Интегральная составляющая
        self.integral += error * dt
        i_term = self.ki * self.integral
        
        # Дифференциальная составляющая
        derivative = (error - self.previous_error) / dt if dt > 0 else 0.0
        d_term = self.kd * derivative
        
        # Сумма составляющих
        output = p_term + i_term + d_term
        
        # Ограничение выходного сигнала
        if self.limit is not None:
            output = np.clip(output, self.limit[0], self.limit[1])
        
        self.previous_error = error
        
        return output
    
    def reset(self):
        """Сброс интегральной составляющей и предыдущей ошибки"""
        self.integral = 0.0
        self.previous_error = 0.0


class HelicopterModel:
    """Математическая модель динамики вертолета"""
    
    def __init__(self):
        # Физические параметры вертолета
        self.m = 5.0  # масса, кг
        self.g = 9.81  # ускорение свободного падения, м/с²
        
        # Моменты инерции, кг·м²
        self.Ix = 0.5
        self.Iy = 0.5
        self.Iz = 0.8
        
        # Состояние вертолета
        # Положение [x, y, z]
        self.position = np.array([0.0, 0.0, 200.0])
        
        # Скорость в земной системе координат [Vx, Vy, Vz]
        self.velocity = np.array([0.0, 0.0, 0.0])
        
        # Углы Эйлера [roll (γ), pitch (θ), yaw (ψ)]
        self.angles = np.array([0.0, 0.0, 0.0])
        
        # Угловые скорости [ωx, ωy, ωz]
        self.angular_velocity = np.array([0.0, 0.0, 0.0])
        
        # Коэффициенты сопротивления
        self.drag_coef = 0.5
        self.angular_drag = 2.0
        
    def get_rotation_matrix(self):
        """
        Получить матрицу поворота из системы координат тела в земную
        
        Returns:
            Матрица поворота 3x3
        """
        gamma, theta, psi = self.angles  # roll, pitch, yaw
        
        # Матрица поворота
        R = np.array([
            [np.cos(theta)*np.cos(psi), 
             np.sin(gamma)*np.sin(theta)*np.cos(psi) - np.cos(gamma)*np.sin(psi),
             np.cos(gamma)*np.sin(theta)*np.cos(psi) + np.sin(gamma)*np.sin(psi)],
            
            [np.cos(theta)*np.sin(psi),
             np.sin(gamma)*np.sin(theta)*np.sin(psi) + np.cos(gamma)*np.cos(psi),
             np.cos(gamma)*np.sin(theta)*np.sin(psi) - np.sin(gamma)*np.cos(psi)],
            
            [-np.sin(theta),
             np.sin(gamma)*np.cos(theta),
             np.cos(gamma)*np.cos(theta)]
        ])
        
        return R
    
    def update(self, thrust, moments, dt):
        """
        Обновление состояния вертолета (упрощенная стабильная модель)
        
        Args:
            thrust: Тяга двигателей [Fx, Fy, Fz] в земной системе координат, Н
            moments: Моменты [Mx, My, Mz], Н·м
            dt: Временной шаг, с
        """
        # Ограничение углов для стабильности
        max_angle = np.pi / 4  # 45 градусов
        
        # 1. Уравнения вращательного движения (упрощенные)
        # Угловое демпфирование для стабильности
        angular_damping = -self.angular_drag * self.angular_velocity
        
        # Угловые ускорения (упрощенная модель без кориолисовых членов)
        alpha_x = (moments[0] + angular_damping[0]) / self.Ix
        alpha_y = (moments[1] + angular_damping[1]) / self.Iy
        alpha_z = (moments[2] + angular_damping[2]) / self.Iz
        
        # Ограничение угловых ускорений
        max_alpha = 10.0  # рад/с²
        alpha_x = np.clip(alpha_x, -max_alpha, max_alpha)
        alpha_y = np.clip(alpha_y, -max_alpha, max_alpha)
        alpha_z = np.clip(alpha_z, -max_alpha, max_alpha)
        
        # Обновление угловых скоростей
        self.angular_velocity[0] += alpha_x * dt
        self.angular_velocity[1] += alpha_y * dt
        self.angular_velocity[2] += alpha_z * dt
        
        # Ограничение угловых скоростей
        max_omega = 2.0  # рад/с
        self.angular_velocity = np.clip(self.angular_velocity, -max_omega, max_omega)
        
        # 2. Обновление углов (упрощенная кинематика)
        self.angles[0] += self.angular_velocity[0] * dt  # roll
        self.angles[1] += self.angular_velocity[1] * dt  # pitch
        self.angles[2] += self.angular_velocity[2] * dt  # yaw
        
        # Ограничение углов крена и тангажа
        self.angles[0] = np.clip(self.angles[0], -max_angle, max_angle)
        self.angles[1] = np.clip(self.angles[1], -max_angle, max_angle)
        
        # Нормализация угла рыскания
        self.angles[2] = np.arctan2(np.sin(self.angles[2]), np.cos(self.angles[2]))
        
        # 3. Уравнения поступательного движения
        gamma, theta, psi = self.angles
        
        # Сила тяжести
        gravity = np.array([0.0, 0.0, -self.m * self.g])
        
        # Аэродинамическое сопротивление
        drag = -self.drag_coef * self.velocity
        
        # Тяга с учетом наклона (упрощенная модель)
        # Тяга создает силу в направлении наклона
        thrust_rotated = np.array([
            thrust[2] * np.sin(theta),  # X: движение вперед при положительном тангаже
            -thrust[2] * np.sin(gamma) * np.cos(theta),  # Y: движение вправо при отрицательном крене
            thrust[2] * np.cos(theta) * np.cos(gamma)  # Z: вертикальная компонента
        ])
        
        # Полная сила
        total_force = gravity + drag + thrust_rotated
        
        # Ускорение
        acceleration = total_force / self.m
        
        # Ограничение ускорения для стабильности
        max_acc = 50.0  # м/с²
        acc_magnitude = np.linalg.norm(acceleration)
        if acc_magnitude > max_acc:
            acceleration = acceleration / acc_magnitude * max_acc
        
        # Обновление скорости
        self.velocity += acceleration * dt
        
        # Ограничение скорости
        max_velocity = 50.0  # м/с
        vel_magnitude = np.linalg.norm(self.velocity)
        if vel_magnitude > max_velocity:
            self.velocity = self.velocity / vel_magnitude * max_velocity
        
        # 4. Обновление положения
        self.position += self.velocity * dt


class TrajectoryController:
    """Контроллер для следования по траектории"""
    
    def __init__(self, waypoints, cruise_speed=25.0, slowdown_distance=50.0):
        """
        Args:
            waypoints: Список контрольных точек [(x, y, z), ...]
            cruise_speed: Крейсерская скорость, м/с
            slowdown_distance: Расстояние начала замедления, м
        """
        self.waypoints = [np.array(wp, dtype=float) for wp in waypoints]
        self.cruise_speed = cruise_speed
        self.slowdown_distance = slowdown_distance
        self.current_waypoint_idx = 0
        self.tolerance = 5.0  # допустимое отклонение от точки, м
        
        # ПИД-регуляторы для углов (оптимизированные коэффициенты)
        # Roll (крен) - для движения влево/вправо
        self.pid_roll = PIDController(kp=2.0, ki=0.1, kd=1.5, limit=(-5.0, 5.0))
        
        # Pitch (тангаж) - для движения вперед/назад
        self.pid_pitch = PIDController(kp=2.0, ki=0.1, kd=1.5, limit=(-5.0, 5.0))
        
        # Yaw (рыскание) - для поворота
        self.pid_yaw = PIDController(kp=1.5, ki=0.05, kd=1.0, limit=(-3.0, 3.0))
        
        # Регулятор высоты
        self.pid_altitude = PIDController(kp=5.0, ki=0.2, kd=3.0, limit=(-30, 30))
        
    def get_current_target(self):
        """Получить текущую целевую точку"""
        if self.current_waypoint_idx < len(self.waypoints):
            return self.waypoints[self.current_waypoint_idx]
        return None
    
    def update_waypoint(self, current_position):
        """
        Обновить индекс текущей контрольной точки
        
        Args:
            current_position: Текущее положение вертолета
            
        Returns:
            True если достигнута контрольная точка
        """
        target = self.get_current_target()
        if target is None:
            return False
        
        distance = np.linalg.norm(current_position - target)
        
        if distance < self.tolerance:
            self.current_waypoint_idx += 1
            print(f"Достигнута контрольная точка {self.current_waypoint_idx}: {target}")
            return True
        
        return False
    
    def compute_desired_speed(self, current_position, target_position):
        """
        Вычислить желаемую скорость с учетом замедления у точки
        
        Args:
            current_position: Текущее положение
            target_position: Целевое положение
            
        Returns:
            Желаемая скорость, м/с
        """
        distance = np.linalg.norm(target_position - current_position)
        
        if distance < self.slowdown_distance:
            # Линейное замедление
            speed = self.cruise_speed * (distance / self.slowdown_distance)
            speed = max(speed, 2.0)  # минимальная скорость 2 м/с
        else:
            speed = self.cruise_speed
        
        return speed
    
    def compute_control(self, helicopter, dt):
        """
        Вычислить управляющие сигналы
        
        Args:
            helicopter: Объект модели вертолета
            dt: Временной шаг
            
        Returns:
            thrust: Вектор тяги [Fx, Fy, Fz]
            moments: Вектор моментов [Mx, My, Mz]
        """
        target = self.get_current_target()
        
        if target is None:
            # Зависание
            thrust = np.array([0.0, 0.0, helicopter.m * helicopter.g])
            moments = np.array([0.0, 0.0, 0.0])
            return thrust, moments
        
        # Вектор к цели
        error_position = target - helicopter.position
        distance = np.linalg.norm(error_position)
        
        if distance < 0.1:
            distance = 0.1
        
        # Единичный вектор направления
        direction = error_position / distance
        
        # Желаемая скорость
        desired_speed = self.compute_desired_speed(helicopter.position, target)
        desired_velocity = direction * desired_speed
        
        # Текущая скорость
        current_velocity = helicopter.velocity
        
        # Ошибка скорости
        velocity_error = desired_velocity - current_velocity
        
        # Желаемые углы для достижения нужной скорости
        # Ограничим влияние для стабильности
        gain = 0.2  # коэффициент усиления
        
        # Pitch для движения вперед/назад (ось X)
        # Положительный тангаж для движения вперед (+X)
        desired_pitch = np.arctan2(velocity_error[0], helicopter.g + 1.0) * gain
        
        # Roll для движения влево/вправо (ось Y)
        # Отрицательный крен для движения вправо (+Y)
        desired_roll = -np.arctan2(velocity_error[1], helicopter.g + 1.0) * gain
        
        # Yaw - направление к цели (в горизонтальной плоскости)
        desired_yaw = np.arctan2(error_position[1], error_position[0])
        
        # Ошибки углов
        error_roll = desired_roll - helicopter.angles[0]
        error_pitch = desired_pitch - helicopter.angles[1]
        error_yaw = desired_yaw - helicopter.angles[2]
        
        # Нормализация ошибки yaw в диапазон [-π, π]
        error_yaw = np.arctan2(np.sin(error_yaw), np.cos(error_yaw))
        
        # ПИД-регуляторы для углов
        moment_roll = self.pid_roll.compute(error_roll, dt)
        moment_pitch = self.pid_pitch.compute(error_pitch, dt)
        moment_yaw = self.pid_yaw.compute(error_yaw, dt)
        
        moments = np.array([moment_roll, moment_pitch, moment_yaw])
        
        # Управление высотой
        error_altitude = target[2] - helicopter.position[2]
        thrust_z = helicopter.m * helicopter.g + self.pid_altitude.compute(error_altitude, dt)
        
        # Ограничение тяги
        thrust_z = np.clip(thrust_z, 0, helicopter.m * helicopter.g * 2.0)
        
        # Тяга
        thrust = np.array([0.0, 0.0, thrust_z])
        
        return thrust, moments
    
    def is_finished(self):
        """Проверка завершения траектории"""
        return self.current_waypoint_idx >= len(self.waypoints)


def simulate_helicopter(waypoints, duration=200.0, dt=0.01):
    """
    Симуляция полета вертолета
    
    Args:
        waypoints: Список контрольных точек
        duration: Длительность симуляции, с
        dt: Временной шаг, с
        
    Returns:
        trajectory: История положений
        angles_history: История углов
        time_points: Временные отметки
    """
    # Инициализация
    helicopter = HelicopterModel()
    helicopter.position = np.array(waypoints[0], dtype=float)
    
    controller = TrajectoryController(waypoints, cruise_speed=25.0, slowdown_distance=50.0)
    
    # История для визуализации
    trajectory = [helicopter.position.copy()]
    angles_history = [helicopter.angles.copy()]
    time_points = [0.0]
    
    # Симуляция
    time = 0.0
    step = 0
    
    print("Начало симуляции...")
    print(f"Начальная позиция: {helicopter.position}")
    
    while time < duration:
        # Проверка достижения контрольной точки
        controller.update_waypoint(helicopter.position)
        
        # Вычисление управляющих сигналов
        thrust, moments = controller.compute_control(helicopter, dt)
        
        # Обновление модели
        helicopter.update(thrust, moments, dt)
        
        # Сохранение истории
        if step % 10 == 0:  # сохраняем каждый 10-й шаг
            trajectory.append(helicopter.position.copy())
            angles_history.append(helicopter.angles.copy())
            time_points.append(time)
        
        # Вывод информации каждую секунду
        if step % int(1.0/dt) == 0:
            target = controller.get_current_target()
            if target is not None:
                dist = np.linalg.norm(helicopter.position - target)
                print(f"Время: {time:.1f}с, Позиция: [{helicopter.position[0]:.1f}, "
                      f"{helicopter.position[1]:.1f}, {helicopter.position[2]:.1f}], "
                      f"До цели: {dist:.1f}м")
        
        time += dt
        step += 1
        
        # Завершение при достижении всех точек
        if controller.is_finished():
            print("Траектория завершена!")
            break
    
    return np.array(trajectory), np.array(angles_history), np.array(time_points)


def visualize_trajectory(trajectory, waypoints):
    """
    Визуализация траектории полета
    
    Args:
        trajectory: История положений
        waypoints: Контрольные точки
    """
    fig = plt.figure(figsize=(15, 5))
    
    # 3D траектория
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
             'b-', linewidth=2, label='Траектория полета')
    
    # Контрольные точки
    waypoints_array = np.array(waypoints)
    ax1.scatter(waypoints_array[:, 0], waypoints_array[:, 1], waypoints_array[:, 2],
                c='red', s=100, marker='o', label='Контрольные точки')
    
    # Нумерация точек
    for i, wp in enumerate(waypoints):
        ax1.text(wp[0], wp[1], wp[2], f'  WP{i}', fontsize=10)
    
    ax1.set_xlabel('X (м)')
    ax1.set_ylabel('Y (м)')
    ax1.set_zlabel('Z (м)')
    ax1.set_title('3D Траектория полета вертолета')
    ax1.legend()
    ax1.grid(True)
    
    # Вид сверху
    ax2 = fig.add_subplot(132)
    ax2.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=2)
    ax2.scatter(waypoints_array[:, 0], waypoints_array[:, 1],
                c='red', s=100, marker='o')
    
    for i, wp in enumerate(waypoints):
        ax2.text(wp[0], wp[1], f'  WP{i}', fontsize=10)
    
    ax2.set_xlabel('X (м)')
    ax2.set_ylabel('Y (м)')
    ax2.set_title('Вид сверху')
    ax2.grid(True)
    ax2.axis('equal')
    
    # Профиль высоты
    ax3 = fig.add_subplot(133)
    distances = np.zeros(len(trajectory))
    for i in range(1, len(trajectory)):
        distances[i] = distances[i-1] + np.linalg.norm(trajectory[i] - trajectory[i-1])
    
    ax3.plot(distances, trajectory[:, 2], 'b-', linewidth=2)
    ax3.scatter([0], [waypoints[0][2]], c='red', s=100, marker='o')
    
    ax3.set_xlabel('Расстояние (м)')
    ax3.set_ylabel('Высота Z (м)')
    ax3.set_title('Профиль высоты')
    ax3.grid(True)
    
    plt.tight_layout()
    plt.savefig('helicopter_trajectory.png', dpi=150, bbox_inches='tight')
    print("\nГрафик сохранен в файл: helicopter_trajectory.png")
    plt.show()


def plot_angles(time_points, angles_history):
    """
    Визуализация углов ориентации
    
    Args:
        time_points: Временные отметки
        angles_history: История углов
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    angles_deg = np.degrees(angles_history)
    
    # Roll (крен)
    axes[0].plot(time_points, angles_deg[:, 0], 'r-', linewidth=2)
    axes[0].set_ylabel('Roll (крен), град')
    axes[0].grid(True)
    axes[0].set_title('Углы ориентации вертолета')
    
    # Pitch (тангаж)
    axes[1].plot(time_points, angles_deg[:, 1], 'g-', linewidth=2)
    axes[1].set_ylabel('Pitch (тангаж), град')
    axes[1].grid(True)
    
    # Yaw (рыскание)
    axes[2].plot(time_points, angles_deg[:, 2], 'b-', linewidth=2)
    axes[2].set_ylabel('Yaw (рыскание), град')
    axes[2].set_xlabel('Время, с')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('helicopter_angles.png', dpi=150, bbox_inches='tight')
    print("График углов сохранен в файл: helicopter_angles.png")
    plt.show()


def main():
    """Основная функция"""
    print("=" * 70)
    print("Симуляция полета вертолета с ПИД-регуляторами")
    print("=" * 70)
    
    # Заданная траектория
    waypoints = [
        (0, 0, 200),      # Стартовая точка
        (500, 0, 200),    # Точка 1
        (500, 500, 200),  # Точка 2
        (0, 500, 200)     # Точка 3
    ]
    
    print("\nКонтрольные точки траектории:")
    for i, wp in enumerate(waypoints):
        print(f"  WP{i}: {wp}")
    
    print(f"\nКрейсерская скорость: 25 м/с")
    print(f"Расстояние замедления: 50 м\n")
    
    # Запуск симуляции
    trajectory, angles_history, time_points = simulate_helicopter(
        waypoints, 
        duration=300.0,  # максимальная длительность
        dt=0.01
    )
    
    print(f"\nСимуляция завершена!")
    print(f"Общее время полета: {time_points[-1]:.1f} с")
    print(f"Конечная позиция: [{trajectory[-1, 0]:.1f}, {trajectory[-1, 1]:.1f}, {trajectory[-1, 2]:.1f}]")
    
    # Визуализация
    print("\nПостроение графиков...")
    visualize_trajectory(trajectory, waypoints)
    plot_angles(time_points, angles_history)
    
    print("\n" + "=" * 70)
    print("Готово!")
    print("=" * 70)


if __name__ == "__main__":
    main()
