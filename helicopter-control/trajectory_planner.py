"""
Планировщик траектории для вертолета.
Реализует полет по заданным контрольным точкам с управлением скоростью.
"""

import numpy as np
import math


class TrajectoryPlanner:
    """
    Планировщик траектории для вертолета
    """
    
    def __init__(self, waypoints, cruise_speed=25.0, approach_distance=50.0):
        """
        Инициализация планировщика траектории
        
        Args:
            waypoints: Список контрольных точек [(x, y, z), ...]
            cruise_speed: Крейсерская скорость (м/с)
            approach_distance: Расстояние начала замедления до контрольной точки (м)
        """
        self.waypoints = [np.array(wp) for wp in waypoints]
        self.cruise_speed = cruise_speed
        self.approach_distance = approach_distance
        self.min_speed = 2.0  # Минимальная скорость при подходе к точке
        
        # Текущее состояние
        self.current_waypoint_index = 0
        self.is_completed = False
        self.waypoint_tolerance = 5.0  # Допуск для достижения контрольной точки (м)
        
    def get_current_target(self):
        """Получить текущую целевую точку"""
        if self.current_waypoint_index < len(self.waypoints):
            return self.waypoints[self.current_waypoint_index]
        else:
            return self.waypoints[-1]  # Последняя точка
            
    def get_next_target(self):
        """Получить следующую целевую точку (для предиктивного планирования)"""
        next_index = self.current_waypoint_index + 1
        if next_index < len(self.waypoints):
            return self.waypoints[next_index]
        else:
            return None
            
    def update(self, current_position):
        """
        Обновление планировщика траектории
        
        Args:
            current_position: Текущая позиция вертолета [x, y, z]
            
        Returns:
            dict: Информация о текущей цели и состоянии
        """
        current_pos = np.array(current_position)
        current_target = self.get_current_target()
        
        # Расстояние до текущей цели
        distance_to_target = np.linalg.norm(current_pos - current_target)
        
        # Проверка достижения текущей контрольной точки
        if distance_to_target <= self.waypoint_tolerance:
            self.current_waypoint_index += 1
            
            # Проверка завершения маршрута
            if self.current_waypoint_index >= len(self.waypoints):
                self.is_completed = True
                self.current_waypoint_index = len(self.waypoints) - 1
                
        # Вычисление желаемой скорости
        desired_speed = self.calculate_desired_speed(current_pos)
        
        # Вычисление направления движения
        direction = self.calculate_direction(current_pos)
        
        return {
            'target_position': self.get_current_target(),
            'desired_speed': desired_speed,
            'direction': direction,
            'distance_to_target': distance_to_target,
            'waypoint_index': self.current_waypoint_index,
            'is_completed': self.is_completed,
            'progress': self.get_progress()
        }
        
    def calculate_desired_speed(self, current_position):
        """
        Вычисление желаемой скорости с учетом приближения к контрольным точкам
        
        Args:
            current_position: Текущая позиция
            
        Returns:
            float: Желаемая скорость
        """
        current_target = self.get_current_target()
        distance_to_target = np.linalg.norm(current_position - current_target)
        
        # Если близко к цели, замедляемся
        if distance_to_target <= self.approach_distance:
            # Линейное замедление от крейсерской скорости до минимальной
            speed_ratio = distance_to_target / self.approach_distance
            desired_speed = self.min_speed + (self.cruise_speed - self.min_speed) * speed_ratio
        else:
            desired_speed = self.cruise_speed
            
        return max(desired_speed, self.min_speed)
        
    def calculate_direction(self, current_position):
        """
        Вычисление направления движения
        
        Args:
            current_position: Текущая позиция
            
        Returns:
            np.array: Единичный вектор направления
        """
        current_target = self.get_current_target()
        direction_vector = current_target - current_position
        
        # Нормализация вектора направления
        distance = np.linalg.norm(direction_vector)
        if distance > 1e-6:
            return direction_vector / distance
        else:
            return np.array([0.0, 0.0, 0.0])
            
    def get_progress(self):
        """
        Получить прогресс выполнения маршрута (0.0 - 1.0)
        
        Returns:
            float: Прогресс от 0.0 до 1.0
        """
        if len(self.waypoints) <= 1:
            return 1.0
            
        return min(self.current_waypoint_index / (len(self.waypoints) - 1), 1.0)
        
    def reset(self):
        """Сброс планировщика к начальному состоянию"""
        self.current_waypoint_index = 0
        self.is_completed = False
        
    def add_waypoint(self, waypoint):
        """Добавить новую контрольную точку в конец маршрута"""
        self.waypoints.append(np.array(waypoint))
        
    def insert_waypoint(self, index, waypoint):
        """Вставить контрольную точку в указанную позицию"""
        self.waypoints.insert(index, np.array(waypoint))
        
    def get_remaining_waypoints(self):
        """Получить оставшиеся контрольные точки"""
        return self.waypoints[self.current_waypoint_index:]
        
    def get_total_distance(self):
        """Вычислить общую длину маршрута"""
        total_distance = 0.0
        for i in range(len(self.waypoints) - 1):
            total_distance += np.linalg.norm(self.waypoints[i+1] - self.waypoints[i])
        return total_distance
        
    def get_distance_to_completion(self, current_position):
        """
        Вычислить расстояние до завершения маршрута
        
        Args:
            current_position: Текущая позиция
            
        Returns:
            float: Расстояние до завершения
        """
        if self.is_completed:
            return 0.0
            
        current_pos = np.array(current_position)
        current_target = self.get_current_target()
        
        # Расстояние до текущей цели
        distance = np.linalg.norm(current_pos - current_target)
        
        # Добавляем расстояния между оставшимися контрольными точками
        for i in range(self.current_waypoint_index, len(self.waypoints) - 1):
            distance += np.linalg.norm(self.waypoints[i+1] - self.waypoints[i])
            
        return distance


class SquareTrajectory(TrajectoryPlanner):
    """
    Специализированный планировщик для квадратной траектории
    """
    
    def __init__(self, start_point=(0, 0, 200), side_length=500, cruise_speed=25.0):
        """
        Создание квадратной траектории
        
        Args:
            start_point: Начальная точка (x, y, z)
            side_length: Длина стороны квадрата
            cruise_speed: Крейсерская скорость
        """
        x0, y0, z0 = start_point
        
        # Определяем контрольные точки квадрата
        waypoints = [
            (x0, y0, z0),                    # Начальная точка
            (x0 + side_length, y0, z0),      # Правый нижний угол
            (x0 + side_length, y0 + side_length, z0),  # Правый верхний угол
            (x0, y0 + side_length, z0),      # Левый верхний угол
            (x0, y0, z0)                     # Возврат к начальной точке
        ]
        
        super().__init__(waypoints, cruise_speed)
        self.side_length = side_length
        
    def get_corner_info(self):
        """Получить информацию о текущем угле квадрата"""
        corner_names = ["Старт", "Правый нижний", "Правый верхний", "Левый верхний", "Финиш"]
        
        if self.current_waypoint_index < len(corner_names):
            return corner_names[self.current_waypoint_index]
        else:
            return "Завершено"