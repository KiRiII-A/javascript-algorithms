"""
ПИД-регулятор для управления вертолетом.
Реализует пропорциональное, интегральное и дифференциальное управление.
"""

import numpy as np
import math


class PIDController:
    """
    Класс ПИД-регулятора для одной переменной
    """
    
    def __init__(self, kp=1.0, ki=0.0, kd=0.0, output_limits=None):
        """
        Инициализация ПИД-регулятора
        
        Args:
            kp: Пропорциональный коэффициент
            ki: Интегральный коэффициент  
            kd: Дифференциальный коэффициент
            output_limits: Кортеж (min, max) для ограничения выхода
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        
        self.output_limits = output_limits
        
        # Внутренние переменные
        self.previous_error = 0.0
        self.integral = 0.0
        self.previous_time = None
        
    def reset(self):
        """Сброс внутреннего состояния регулятора"""
        self.previous_error = 0.0
        self.integral = 0.0
        self.previous_time = None
        
    def update(self, setpoint, measurement, dt=None):
        """
        Обновление ПИД-регулятора
        
        Args:
            setpoint: Желаемое значение
            measurement: Текущее измерение
            dt: Временной шаг (если None, используется автоматический расчет)
            
        Returns:
            Управляющий сигнал
        """
        # Вычисление ошибки
        error = setpoint - measurement
        
        # Пропорциональная составляющая
        proportional = self.kp * error
        
        # Интегральная составляющая
        if dt is not None and dt > 0:
            self.integral += error * dt
            derivative = (error - self.previous_error) / dt
        else:
            # Если dt не задан, используем единичный шаг
            self.integral += error
            derivative = error - self.previous_error
            
        integral_term = self.ki * self.integral
        
        # Дифференциальная составляющая
        derivative_term = self.kd * derivative
        
        # Общий выход
        output = proportional + integral_term + derivative_term
        
        # Ограничение выхода
        if self.output_limits is not None:
            min_output, max_output = self.output_limits
            output = max(min_output, min(max_output, output))
            
            # Anti-windup: ограничиваем интеграл при насыщении
            if output == max_output or output == min_output:
                self.integral -= error * (dt if dt is not None else 1)
        
        # Сохранение для следующей итерации
        self.previous_error = error
        
        return output


class HelicopterController:
    """
    Контроллер вертолета с ПИД-регуляторами для всех каналов управления
    """
    
    def __init__(self):
        """Инициализация контроллера вертолета"""
        
        # ПИД-регуляторы для позиции
        self.pid_x = PIDController(kp=2.0, ki=0.1, kd=1.0, output_limits=(-10, 10))
        self.pid_y = PIDController(kp=2.0, ki=0.1, kd=1.0, output_limits=(-10, 10))
        self.pid_z = PIDController(kp=5.0, ki=0.5, kd=2.0, output_limits=(-50, 50))
        
        # ПИД-регуляторы для углов (внутренний контур)
        self.pid_theta = PIDController(kp=10.0, ki=1.0, kd=2.0, output_limits=(-30, 30))  # тангаж
        self.pid_psi = PIDController(kp=8.0, ki=0.5, kd=1.5, output_limits=(-20, 20))    # курс
        self.pid_gamma = PIDController(kp=10.0, ki=1.0, kd=2.0, output_limits=(-30, 30)) # крен
        
        # ПИД-регуляторы для угловых скоростей (самый внутренний контур)
        self.pid_omega_x = PIDController(kp=50.0, ki=5.0, kd=10.0, output_limits=(-1000, 1000))
        self.pid_omega_y = PIDController(kp=50.0, ki=5.0, kd=10.0, output_limits=(-1000, 1000))
        self.pid_omega_z = PIDController(kp=30.0, ki=3.0, kd=8.0, output_limits=(-500, 500))
        
        # Желаемые значения
        self.desired_position = np.array([0.0, 0.0, 0.0])
        self.desired_velocity = np.array([0.0, 0.0, 0.0])
        self.desired_yaw = 0.0
        
        # Максимальные углы наклона (радианы)
        self.max_tilt_angle = math.radians(30)  # 30 градусов
        
    def set_desired_position(self, x, y, z):
        """Установить желаемую позицию"""
        self.desired_position = np.array([x, y, z])
        
    def set_desired_velocity(self, vx, vy, vz):
        """Установить желаемую скорость"""
        self.desired_velocity = np.array([vx, vy, vz])
        
    def set_desired_yaw(self, yaw):
        """Установить желаемый курс"""
        self.desired_yaw = yaw
        
    def reset(self):
        """Сброс всех ПИД-регуляторов"""
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        self.pid_theta.reset()
        self.pid_psi.reset()
        self.pid_gamma.reset()
        self.pid_omega_x.reset()
        self.pid_omega_y.reset()
        self.pid_omega_z.reset()
        
    def update(self, helicopter, dt):
        """
        Обновление контроллера
        
        Args:
            helicopter: Объект HelicopterDynamics
            dt: Временной шаг
            
        Returns:
            Словарь управляющих воздействий
        """
        # Получение текущего состояния
        current_pos = helicopter.get_position()
        current_vel = helicopter.get_velocity()
        current_angles = helicopter.get_orientation()
        current_omega = helicopter.get_angular_velocity()
        
        # Внешний контур: позиционное управление
        # Вычисление желаемых ускорений
        desired_acc_x = self.pid_x.update(self.desired_position[0], current_pos[0], dt)
        desired_acc_y = self.pid_y.update(self.desired_position[1], current_pos[1], dt)
        desired_acc_z = self.pid_z.update(self.desired_position[2], current_pos[2], dt)
        
        # Добавляем компенсацию гравитации для вертикального канала
        desired_acc_z += helicopter.g
        
        # Преобразование желаемых ускорений в желаемые углы
        # Для малых углов: theta ≈ -ax/g, gamma ≈ ay/g
        desired_theta = -np.clip(desired_acc_x / helicopter.g, -self.max_tilt_angle, self.max_tilt_angle)
        desired_gamma = np.clip(desired_acc_y / helicopter.g, -self.max_tilt_angle, self.max_tilt_angle)
        desired_psi = self.desired_yaw
        
        # Средний контур: угловое управление
        desired_omega_x = self.pid_gamma.update(desired_gamma, current_angles[2], dt)
        desired_omega_y = self.pid_theta.update(desired_theta, current_angles[0], dt)
        desired_omega_z = self.pid_psi.update(desired_psi, current_angles[1], dt)
        
        # Внутренний контур: управление угловыми скоростями
        Mx = self.pid_omega_x.update(desired_omega_x, current_omega[0], dt)
        My = self.pid_omega_y.update(desired_omega_y, current_omega[1], dt)
        Mz = self.pid_omega_z.update(desired_omega_z, current_omega[2], dt)
        
        # Вычисление вертикальной силы
        # Базовая тяга для компенсации веса + дополнительная для управления высотой
        Fz = helicopter.mass * desired_acc_z
        
        # Горизонтальные силы (малые коррекции)
        Fx = helicopter.mass * desired_acc_x * 0.1  # Малый коэффициент для стабилизации
        Fy = helicopter.mass * desired_acc_y * 0.1
        
        return {
            'Fx': Fx,
            'Fy': Fy, 
            'Fz': Fz,
            'Mx': Mx,
            'My': My,
            'Mz': Mz
        }
    
    def tune_position_gains(self, kp_xy=None, ki_xy=None, kd_xy=None, 
                           kp_z=None, ki_z=None, kd_z=None):
        """Настройка коэффициентов позиционных ПИД-регуляторов"""
        if kp_xy is not None:
            self.pid_x.kp = kp_xy
            self.pid_y.kp = kp_xy
        if ki_xy is not None:
            self.pid_x.ki = ki_xy
            self.pid_y.ki = ki_xy
        if kd_xy is not None:
            self.pid_x.kd = kd_xy
            self.pid_y.kd = kd_xy
            
        if kp_z is not None:
            self.pid_z.kp = kp_z
        if ki_z is not None:
            self.pid_z.ki = ki_z
        if kd_z is not None:
            self.pid_z.kd = kd_z
            
    def tune_attitude_gains(self, kp=None, ki=None, kd=None):
        """Настройка коэффициентов угловых ПИД-регуляторов"""
        if kp is not None:
            self.pid_theta.kp = kp
            self.pid_psi.kp = kp
            self.pid_gamma.kp = kp
        if ki is not None:
            self.pid_theta.ki = ki
            self.pid_psi.ki = ki
            self.pid_gamma.ki = ki
        if kd is not None:
            self.pid_theta.kd = kd
            self.pid_psi.kd = kd
            self.pid_gamma.kd = kd