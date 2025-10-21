"""
Контроллер скорости для вертолета.
Обеспечивает плавное изменение скорости и замедление у контрольных точек.
"""

import numpy as np
import math


class SpeedController:
    """
    Контроллер скорости вертолета с адаптивным управлением
    """
    
    def __init__(self, max_acceleration=5.0, max_deceleration=8.0):
        """
        Инициализация контроллера скорости
        
        Args:
            max_acceleration: Максимальное ускорение (м/с²)
            max_deceleration: Максимальное замедление (м/с²)
        """
        self.max_acceleration = max_acceleration
        self.max_deceleration = max_deceleration
        
        # Текущие параметры
        self.current_speed = 0.0
        self.target_speed = 0.0
        
        # Фильтр для сглаживания команд скорости
        self.speed_filter_alpha = 0.1  # Коэффициент фильтра (0-1)
        self.filtered_target_speed = 0.0
        
    def set_target_speed(self, target_speed):
        """Установить целевую скорость"""
        self.target_speed = max(0.0, target_speed)
        
    def update(self, current_velocity, dt):
        """
        Обновление контроллера скорости
        
        Args:
            current_velocity: Текущий вектор скорости [vx, vy, vz]
            dt: Временной шаг
            
        Returns:
            dict: Команды управления скоростью
        """
        # Вычисляем текущую скорость (модуль горизонтальной скорости)
        horizontal_velocity = np.array([current_velocity[0], current_velocity[1]])
        self.current_speed = np.linalg.norm(horizontal_velocity)
        
        # Применяем фильтр к целевой скорости для плавности
        self.filtered_target_speed = (self.speed_filter_alpha * self.target_speed + 
                                    (1 - self.speed_filter_alpha) * self.filtered_target_speed)
        
        # Вычисляем необходимое изменение скорости
        speed_error = self.filtered_target_speed - self.current_speed
        
        # Определяем максимально допустимое изменение скорости за один шаг
        if speed_error > 0:
            # Ускорение
            max_speed_change = self.max_acceleration * dt
        else:
            # Замедление
            max_speed_change = self.max_deceleration * dt
            
        # Ограничиваем изменение скорости
        speed_change = np.clip(speed_error, -max_speed_change, max_speed_change)
        desired_speed = self.current_speed + speed_change
        
        return {
            'desired_speed': desired_speed,
            'current_speed': self.current_speed,
            'target_speed': self.filtered_target_speed,
            'speed_error': speed_error,
            'acceleration': speed_change / dt if dt > 0 else 0.0
        }
        
    def calculate_stopping_distance(self, current_speed=None):
        """
        Вычислить тормозной путь для текущей скорости
        
        Args:
            current_speed: Текущая скорость (если None, используется self.current_speed)
            
        Returns:
            float: Тормозной путь в метрах
        """
        if current_speed is None:
            current_speed = self.current_speed
            
        # Тормозной путь: s = v²/(2*a)
        return (current_speed ** 2) / (2 * self.max_deceleration)
        
    def get_approach_speed(self, distance_to_target, target_approach_speed=2.0):
        """
        Вычислить оптимальную скорость приближения к цели
        
        Args:
            distance_to_target: Расстояние до цели
            target_approach_speed: Желаемая скорость при достижении цели
            
        Returns:
            float: Оптимальная скорость приближения
        """
        # Максимальная скорость, с которой можно затормозить до target_approach_speed
        # на заданном расстоянии
        max_approach_speed = math.sqrt(
            target_approach_speed ** 2 + 2 * self.max_deceleration * distance_to_target
        )
        
        return max_approach_speed


class AdaptiveSpeedController(SpeedController):
    """
    Адаптивный контроллер скорости с предиктивным управлением
    """
    
    def __init__(self, max_acceleration=5.0, max_deceleration=8.0, 
                 lookahead_distance=100.0):
        """
        Инициализация адаптивного контроллера
        
        Args:
            max_acceleration: Максимальное ускорение
            max_deceleration: Максимальное замедление  
            lookahead_distance: Дистанция предсказания для планирования скорости
        """
        super().__init__(max_acceleration, max_deceleration)
        self.lookahead_distance = lookahead_distance
        
        # История скоростей для адаптации
        self.speed_history = []
        self.max_history_length = 50
        
    def update_with_trajectory(self, current_velocity, trajectory_info, dt):
        """
        Обновление с учетом информации о траектории
        
        Args:
            current_velocity: Текущий вектор скорости
            trajectory_info: Информация от планировщика траектории
            dt: Временной шаг
            
        Returns:
            dict: Расширенные команды управления скоростью
        """
        # Базовое обновление
        speed_info = self.update(current_velocity, dt)
        
        # Добавляем информацию в историю
        self.speed_history.append(self.current_speed)
        if len(self.speed_history) > self.max_history_length:
            self.speed_history.pop(0)
            
        # Предиктивное управление скоростью
        distance_to_target = trajectory_info.get('distance_to_target', float('inf'))
        
        # Адаптивное замедление перед контрольными точками
        if distance_to_target < self.lookahead_distance:
            # Вычисляем оптимальную скорость приближения
            approach_speed = self.get_approach_speed(
                distance_to_target, 
                target_approach_speed=2.0
            )
            
            # Ограничиваем скорость для плавного приближения
            adaptive_target_speed = min(self.target_speed, approach_speed)
            
            # Обновляем целевую скорость
            self.set_target_speed(adaptive_target_speed)
            
        # Добавляем адаптивную информацию
        speed_info.update({
            'distance_to_target': distance_to_target,
            'stopping_distance': self.calculate_stopping_distance(),
            'is_approaching': distance_to_target < self.lookahead_distance,
            'average_speed': np.mean(self.speed_history) if self.speed_history else 0.0
        })
        
        return speed_info
        
    def tune_parameters(self, max_acceleration=None, max_deceleration=None, 
                       lookahead_distance=None):
        """Настройка параметров контроллера"""
        if max_acceleration is not None:
            self.max_acceleration = max_acceleration
        if max_deceleration is not None:
            self.max_deceleration = max_deceleration
        if lookahead_distance is not None:
            self.lookahead_distance = lookahead_distance


class VelocityProfileGenerator:
    """
    Генератор профилей скорости для сложных маневров
    """
    
    def __init__(self):
        """Инициализация генератора профилей скорости"""
        pass
        
    @staticmethod
    def trapezoidal_profile(distance, max_speed, acceleration, deceleration):
        """
        Генерация трапецеидального профиля скорости
        
        Args:
            distance: Общее расстояние
            max_speed: Максимальная скорость
            acceleration: Ускорение
            deceleration: Замедление
            
        Returns:
            dict: Параметры профиля скорости
        """
        # Расстояние разгона и торможения
        accel_distance = max_speed ** 2 / (2 * acceleration)
        decel_distance = max_speed ** 2 / (2 * deceleration)
        
        # Проверяем, достижима ли максимальная скорость
        if accel_distance + decel_distance > distance:
            # Треугольный профиль (не достигаем максимальной скорости)
            # Находим максимально достижимую скорость
            achievable_speed = math.sqrt(
                2 * distance * acceleration * deceleration / (acceleration + deceleration)
            )
            
            accel_distance = achievable_speed ** 2 / (2 * acceleration)
            decel_distance = achievable_speed ** 2 / (2 * deceleration)
            cruise_distance = 0.0
            actual_max_speed = achievable_speed
        else:
            # Трапецеидальный профиль
            cruise_distance = distance - accel_distance - decel_distance
            actual_max_speed = max_speed
            
        return {
            'accel_distance': accel_distance,
            'cruise_distance': cruise_distance,
            'decel_distance': decel_distance,
            'max_speed': actual_max_speed,
            'total_distance': distance
        }
        
    @staticmethod
    def get_speed_at_distance(profile, current_distance):
        """
        Получить скорость на заданном расстоянии согласно профилю
        
        Args:
            profile: Профиль скорости от trapezoidal_profile
            current_distance: Текущее пройденное расстояние
            
        Returns:
            float: Желаемая скорость
        """
        accel_dist = profile['accel_distance']
        cruise_dist = profile['cruise_distance']
        decel_dist = profile['decel_distance']
        max_speed = profile['max_speed']
        
        if current_distance <= accel_dist:
            # Фаза разгона
            # v = sqrt(2*a*s)
            acceleration = max_speed ** 2 / (2 * accel_dist)
            return math.sqrt(2 * acceleration * current_distance)
            
        elif current_distance <= accel_dist + cruise_dist:
            # Фаза крейсерской скорости
            return max_speed
            
        else:
            # Фаза торможения
            remaining_distance = profile['total_distance'] - current_distance
            if remaining_distance <= 0:
                return 0.0
                
            deceleration = max_speed ** 2 / (2 * decel_dist)
            return math.sqrt(2 * deceleration * remaining_distance)