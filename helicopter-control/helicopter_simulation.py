"""
Основная симуляция вертолета с ПИД-управлением и следованием по траектории.
Реализует полет по квадратной траектории с визуализацией в реальном времени.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import time

from helicopter_dynamics import HelicopterDynamics
from pid_controller import HelicopterController
from trajectory_planner import SquareTrajectory
from speed_controller import AdaptiveSpeedController


class HelicopterSimulation:
    """
    Основной класс симуляции вертолета
    """
    
    def __init__(self, dt=0.02, simulation_time=300.0):
        """
        Инициализация симуляции
        
        Args:
            dt: Временной шаг симуляции (с)
            simulation_time: Общее время симуляции (с)
        """
        self.dt = dt
        self.simulation_time = simulation_time
        self.current_time = 0.0
        
        # Создание компонентов системы
        self.helicopter = HelicopterDynamics()
        self.controller = HelicopterController()
        self.trajectory = SquareTrajectory(
            start_point=(0, 0, 200), 
            side_length=500, 
            cruise_speed=25.0
        )
        self.speed_controller = AdaptiveSpeedController(
            max_acceleration=3.0,
            max_deceleration=5.0,
            lookahead_distance=75.0
        )
        
        # Установка начального состояния
        self.helicopter.set_state(x=0, y=0, z=200)
        
        # Массивы для записи данных
        self.time_history = []
        self.position_history = []
        self.velocity_history = []
        self.orientation_history = []
        self.control_history = []
        self.trajectory_history = []
        self.speed_history = []
        
        # Параметры визуализации
        self.fig = None
        self.ax = None
        self.helicopter_point = None
        self.trajectory_line = None
        self.target_point = None
        
        # Флаги состояния
        self.is_running = False
        self.show_real_time_plot = True
        
    def reset(self):
        """Сброс симуляции к начальному состоянию"""
        self.current_time = 0.0
        self.helicopter.set_state(x=0, y=0, z=200, Vx=0, Vy=0, Vz=0,
                                 theta=0, psi=0, gamma=0,
                                 omega_x=0, omega_y=0, omega_z=0)
        self.controller.reset()
        self.trajectory.reset()
        
        # Очистка истории
        self.time_history.clear()
        self.position_history.clear()
        self.velocity_history.clear()
        self.orientation_history.clear()
        self.control_history.clear()
        self.trajectory_history.clear()
        self.speed_history.clear()
        
    def step(self):
        """Выполнение одного шага симуляции"""
        # Получение информации о траектории
        current_pos = self.helicopter.get_position()
        trajectory_info = self.trajectory.update(current_pos)
        
        # Обновление контроллера скорости
        current_vel = self.helicopter.get_velocity()
        self.speed_controller.set_target_speed(trajectory_info['desired_speed'])
        speed_info = self.speed_controller.update_with_trajectory(
            current_vel, trajectory_info, self.dt
        )
        
        # Вычисление желаемой позиции с учетом скорости
        target_pos = trajectory_info['target_position']
        direction = trajectory_info['direction']
        
        # Установка целевой позиции для контроллера
        self.controller.set_desired_position(target_pos[0], target_pos[1], target_pos[2])
        
        # Вычисление управляющих воздействий
        controls = self.controller.update(self.helicopter, self.dt)
        
        # Применение управляющих воздействий к вертолету
        self.helicopter.set_controls(**controls)
        
        # Обновление динамики вертолета
        self.helicopter.update(self.dt)
        
        # Запись данных для анализа
        self.record_data(trajectory_info, speed_info, controls)
        
        # Обновление времени
        self.current_time += self.dt
        
        return trajectory_info['is_completed']
        
    def record_data(self, trajectory_info, speed_info, controls):
        """Запись данных симуляции"""
        self.time_history.append(self.current_time)
        self.position_history.append(self.helicopter.get_position().copy())
        self.velocity_history.append(self.helicopter.get_velocity().copy())
        self.orientation_history.append(self.helicopter.get_orientation().copy())
        self.control_history.append(controls.copy())
        self.trajectory_history.append(trajectory_info.copy())
        self.speed_history.append(speed_info.copy())
        
    def run_simulation(self, show_progress=True, save_data=True):
        """
        Запуск полной симуляции
        
        Args:
            show_progress: Показывать прогресс выполнения
            save_data: Сохранять данные симуляции
        """
        print("Запуск симуляции вертолета...")
        print(f"Параметры: dt={self.dt}с, время={self.simulation_time}с")
        print("Траектория: квадрат 500x500м на высоте 200м")
        print("Крейсерская скорость: 25 м/с")
        print("-" * 50)
        
        self.reset()
        self.is_running = True
        
        step_count = 0
        total_steps = int(self.simulation_time / self.dt)
        
        start_time = time.time()
        
        try:
            while self.current_time < self.simulation_time and self.is_running:
                # Выполнение шага симуляции
                is_completed = self.step()
                
                step_count += 1
                
                # Показ прогресса
                if show_progress and step_count % 100 == 0:
                    progress = (step_count / total_steps) * 100
                    current_pos = self.helicopter.get_position()
                    current_speed = np.linalg.norm(self.helicopter.get_velocity()[:2])
                    waypoint_info = self.trajectory.get_corner_info()
                    
                    print(f"Прогресс: {progress:.1f}% | "
                          f"Время: {self.current_time:.1f}с | "
                          f"Позиция: ({current_pos[0]:.1f}, {current_pos[1]:.1f}, {current_pos[2]:.1f}) | "
                          f"Скорость: {current_speed:.1f} м/с | "
                          f"Цель: {waypoint_info}")
                
                # Проверка завершения траектории
                if is_completed:
                    print("Траектория завершена!")
                    break
                    
        except KeyboardInterrupt:
            print("\\nСимуляция прервана пользователем")
            self.is_running = False
            
        end_time = time.time()
        simulation_duration = end_time - start_time
        
        print("-" * 50)
        print(f"Симуляция завершена за {simulation_duration:.2f} секунд")
        print(f"Выполнено шагов: {step_count}")
        print(f"Финальная позиция: {self.helicopter.get_position()}")
        
        if save_data:
            self.save_simulation_data()
            
        return self.get_simulation_results()
        
    def save_simulation_data(self, filename=None):
        """Сохранение данных симуляции"""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"helicopter_simulation_{timestamp}.npz"
            
        np.savez(filename,
                time=np.array(self.time_history),
                position=np.array(self.position_history),
                velocity=np.array(self.velocity_history),
                orientation=np.array(self.orientation_history),
                controls=np.array(self.control_history))
        
        print(f"Данные симуляции сохранены в {filename}")
        
    def get_simulation_results(self):
        """Получение результатов симуляции"""
        if not self.position_history:
            return None
            
        positions = np.array(self.position_history)
        velocities = np.array(self.velocity_history)
        
        # Вычисление статистики
        total_distance = 0.0
        for i in range(1, len(positions)):
            total_distance += np.linalg.norm(positions[i] - positions[i-1])
            
        speeds = [np.linalg.norm(vel[:2]) for vel in velocities]
        
        results = {
            'total_time': self.current_time,
            'total_distance': total_distance,
            'average_speed': np.mean(speeds),
            'max_speed': np.max(speeds),
            'final_position': positions[-1],
            'trajectory_completed': self.trajectory.is_completed,
            'waypoints_reached': self.trajectory.current_waypoint_index
        }
        
        return results
        
    def plot_results(self, save_plots=False):
        """Построение графиков результатов симуляции"""
        if not self.position_history:
            print("Нет данных для построения графиков")
            return
            
        # Подготовка данных
        times = np.array(self.time_history)
        positions = np.array(self.position_history)
        velocities = np.array(self.velocity_history)
        orientations = np.array(self.orientation_history)
        
        # Создание фигуры с несколькими подграфиками
        fig = plt.figure(figsize=(15, 12))
        
        # 3D траектория
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, label='Траектория')
        
        # Отметка контрольных точек
        waypoints = np.array(self.trajectory.waypoints)
        ax1.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2], 
                   c='red', s=100, marker='o', label='Контрольные точки')
        
        ax1.set_xlabel('X (м)')
        ax1.set_ylabel('Y (м)')
        ax1.set_zlabel('Z (м)')
        ax1.set_title('3D Траектория вертолета')
        ax1.legend()
        ax1.grid(True)
        
        # 2D вид сверху
        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Траектория')
        ax2.scatter(waypoints[:, 0], waypoints[:, 1], c='red', s=100, marker='o', label='Контрольные точки')
        ax2.set_xlabel('X (м)')
        ax2.set_ylabel('Y (м)')
        ax2.set_title('Вид сверху')
        ax2.legend()
        ax2.grid(True)
        ax2.axis('equal')
        
        # Скорость
        speeds = np.array([np.linalg.norm(vel[:2]) for vel in velocities])
        ax3 = fig.add_subplot(2, 3, 3)
        ax3.plot(times, speeds, 'g-', linewidth=2)
        ax3.axhline(y=25, color='r', linestyle='--', label='Крейсерская скорость')
        ax3.set_xlabel('Время (с)')
        ax3.set_ylabel('Скорость (м/с)')
        ax3.set_title('Скорость вертолета')
        ax3.legend()
        ax3.grid(True)
        
        # Высота
        ax4 = fig.add_subplot(2, 3, 4)
        ax4.plot(times, positions[:, 2], 'b-', linewidth=2)
        ax4.axhline(y=200, color='r', linestyle='--', label='Целевая высота')
        ax4.set_xlabel('Время (с)')
        ax4.set_ylabel('Высота (м)')
        ax4.set_title('Высота полета')
        ax4.legend()
        ax4.grid(True)
        
        # Углы ориентации
        ax5 = fig.add_subplot(2, 3, 5)
        ax5.plot(times, np.degrees(orientations[:, 0]), label='Тангаж (θ)')
        ax5.plot(times, np.degrees(orientations[:, 1]), label='Курс (ψ)')
        ax5.plot(times, np.degrees(orientations[:, 2]), label='Крен (γ)')
        ax5.set_xlabel('Время (с)')
        ax5.set_ylabel('Углы (градусы)')
        ax5.set_title('Углы ориентации')
        ax5.legend()
        ax5.grid(True)
        
        # Ошибки позиционирования
        ax6 = fig.add_subplot(2, 3, 6)
        position_errors = []
        for i, pos in enumerate(positions):
            if i < len(self.trajectory_history):
                target = self.trajectory_history[i]['target_position']
                error = np.linalg.norm(pos - target)
                position_errors.append(error)
        
        if position_errors:
            ax6.plot(times[:len(position_errors)], position_errors, 'r-', linewidth=2)
            ax6.set_xlabel('Время (с)')
            ax6.set_ylabel('Ошибка позиции (м)')
            ax6.set_title('Точность следования по траектории')
            ax6.grid(True)
        
        plt.tight_layout()
        
        if save_plots:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            plt.savefig(f"helicopter_results_{timestamp}.png", dpi=300, bbox_inches='tight')
            print(f"Графики сохранены в helicopter_results_{timestamp}.png")
            
        plt.show()
        
    def print_performance_analysis(self):
        """Анализ производительности системы управления"""
        if not self.position_history:
            print("Нет данных для анализа")
            return
            
        results = self.get_simulation_results()
        positions = np.array(self.position_history)
        velocities = np.array(self.velocity_history)
        
        print("\\n" + "="*60)
        print("АНАЛИЗ ПРОИЗВОДИТЕЛЬНОСТИ СИСТЕМЫ УПРАВЛЕНИЯ")
        print("="*60)
        
        print(f"Общее время полета: {results['total_time']:.1f} с")
        print(f"Пройденное расстояние: {results['total_distance']:.1f} м")
        print(f"Средняя скорость: {results['average_speed']:.1f} м/с")
        print(f"Максимальная скорость: {results['max_speed']:.1f} м/с")
        print(f"Контрольных точек достигнуто: {results['waypoints_reached']}/{len(self.trajectory.waypoints)}")
        print(f"Траектория завершена: {'Да' if results['trajectory_completed'] else 'Нет'}")
        
        # Анализ точности
        if self.trajectory_history:
            position_errors = []
            for i, pos in enumerate(positions):
                if i < len(self.trajectory_history):
                    target = self.trajectory_history[i]['target_position']
                    error = np.linalg.norm(pos - target)
                    position_errors.append(error)
            
            if position_errors:
                print(f"\\nТочность позиционирования:")
                print(f"  Средняя ошибка: {np.mean(position_errors):.2f} м")
                print(f"  Максимальная ошибка: {np.max(position_errors):.2f} м")
                print(f"  СКО ошибки: {np.std(position_errors):.2f} м")
        
        # Анализ стабильности высоты
        heights = positions[:, 2]
        target_height = 200.0
        height_errors = np.abs(heights - target_height)
        
        print(f"\\nСтабильность высоты:")
        print(f"  Средняя ошибка высоты: {np.mean(height_errors):.2f} м")
        print(f"  Максимальная ошибка высоты: {np.max(height_errors):.2f} м")
        
        print("="*60)


def main():
    """Основная функция для запуска симуляции"""
    print("Симуляция управления вертолетом с ПИД-регуляторами")
    print("Траектория: квадрат 500x500м на высоте 200м")
    print("Контрольные точки: (0,0,200) -> (500,0,200) -> (500,500,200) -> (0,500,200) -> (0,0,200)")
    
    # Создание и запуск симуляции
    sim = HelicopterSimulation(dt=0.02, simulation_time=200.0)
    
    # Настройка ПИД-регуляторов (опционально)
    sim.controller.tune_position_gains(kp_xy=1.5, ki_xy=0.05, kd_xy=0.8)
    sim.controller.tune_attitude_gains(kp=8.0, ki=0.8, kd=1.5)
    
    # Запуск симуляции
    results = sim.run_simulation(show_progress=True, save_data=True)
    
    # Анализ результатов
    sim.print_performance_analysis()
    
    # Построение графиков
    sim.plot_results(save_plots=True)
    
    return sim, results


if __name__ == "__main__":
    simulation, results = main()