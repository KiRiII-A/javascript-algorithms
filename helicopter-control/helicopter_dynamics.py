"""
Класс для моделирования динамики вертолета на основе математической модели.
Реализует уравнения поступательного и вращательного движения.
"""

import numpy as np
import math


class HelicopterDynamics:
    """
    Класс для моделирования динамики вертолета.
    Основан на системе уравнений из предоставленной математической модели.
    """
    
    def __init__(self):
        # Физические параметры вертолета
        self.mass = 1500.0  # масса в кг
        
        # Моменты инерции (кг*м²)
        self.Ix = 1200.0  # момент инерции относительно оси x
        self.Iy = 1200.0  # момент инерции относительно оси y  
        self.Iz = 2000.0  # момент инерции относительно оси z
        
        # Состояние вертолета
        self.state = {
            # Позиция (м)
            'x': 0.0, 'y': 0.0, 'z': 0.0,
            
            # Линейные скорости (м/с)
            'Vx': 0.0, 'Vy': 0.0, 'Vz': 0.0,
            
            # Углы ориентации (радианы)
            'theta': 0.0,  # тангаж (pitch)
            'psi': 0.0,    # курс (yaw) 
            'gamma': 0.0,  # крен (roll)
            
            # Угловые скорости (рад/с)
            'omega_x': 0.0, 'omega_y': 0.0, 'omega_z': 0.0
        }
        
        # Управляющие воздействия (силы и моменты)
        self.controls = {
            'Fx': 0.0, 'Fy': 0.0, 'Fz': 0.0,  # силы (Н)
            'Mx': 0.0, 'My': 0.0, 'Mz': 0.0   # моменты (Н*м)
        }
        
        # Гравитация
        self.g = 9.81
        
    def set_state(self, **kwargs):
        """Установить состояние вертолета"""
        for key, value in kwargs.items():
            if key in self.state:
                self.state[key] = value
                
    def set_controls(self, **kwargs):
        """Установить управляющие воздействия"""
        for key, value in kwargs.items():
            if key in self.controls:
                self.controls[key] = value
    
    def get_state_vector(self):
        """Получить вектор состояния"""
        return np.array([
            self.state['x'], self.state['y'], self.state['z'],
            self.state['Vx'], self.state['Vy'], self.state['Vz'],
            self.state['theta'], self.state['psi'], self.state['gamma'],
            self.state['omega_x'], self.state['omega_y'], self.state['omega_z']
        ])
    
    def set_state_vector(self, state_vector):
        """Установить состояние из вектора"""
        self.state['x'] = state_vector[0]
        self.state['y'] = state_vector[1]
        self.state['z'] = state_vector[2]
        self.state['Vx'] = state_vector[3]
        self.state['Vy'] = state_vector[4]
        self.state['Vz'] = state_vector[5]
        self.state['theta'] = state_vector[6]
        self.state['psi'] = state_vector[7]
        self.state['gamma'] = state_vector[8]
        self.state['omega_x'] = state_vector[9]
        self.state['omega_y'] = state_vector[10]
        self.state['omega_z'] = state_vector[11]
    
    def dynamics(self, t, state_vector):
        """
        Вычисление производных состояния (правые части дифференциальных уравнений).
        Реализует уравнения из математической модели.
        """
        # Распаковка состояния
        x, y, z, Vx, Vy, Vz, theta, psi, gamma, omega_x, omega_y, omega_z = state_vector
        
        # Тригонометрические функции
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        cos_gamma = math.cos(gamma)
        sin_gamma = math.sin(gamma)
        tan_theta = math.tan(theta)
        
        # 1. Уравнения поступательного движения
        # dVx/dt = (1/m) * (Fx + omega_y*Vz - omega_z*Vy)
        dVx_dt = (1/self.mass) * (self.controls['Fx'] + omega_y * Vz - omega_z * Vy)
        
        # dVy/dt = (1/m) * (Fy + omega_z*Vx - omega_x*Vz)  
        dVy_dt = (1/self.mass) * (self.controls['Fy'] + omega_z * Vx - omega_x * Vz)
        
        # dVz/dt = (1/m) * (Fz + omega_x*Vy - omega_y*Vx) - g
        dVz_dt = (1/self.mass) * (self.controls['Fz'] + omega_x * Vy - omega_y * Vx) - self.g
        
        # 2. Уравнения вращательного движения
        # dωx/dt = (1/Ix) * (Mx + (Iy-Iz)*ωy*ωz)
        domega_x_dt = (1/self.Ix) * (self.controls['Mx'] + (self.Iy - self.Iz) * omega_y * omega_z)
        
        # dωy/dt = (1/Iy) * (My + (Iz-Ix)*ωz*ωx)
        domega_y_dt = (1/self.Iy) * (self.controls['My'] + (self.Iz - self.Ix) * omega_z * omega_x)
        
        # dωz/dt = (1/Iz) * (Mz + (Ix-Iy)*ωx*ωy)
        domega_z_dt = (1/self.Iz) * (self.controls['Mz'] + (self.Ix - self.Iy) * omega_x * omega_y)
        
        # 3. Уравнения ориентации
        # dθ/dt = ωy*sin(γ) + ωz*cos(γ)
        dtheta_dt = omega_y * sin_gamma + omega_z * cos_gamma
        
        # dψ/dt = (ωy*cos(γ) - ωz*sin(γ)) / cos(θ)
        if abs(cos_theta) > 1e-6:  # избегаем деления на ноль
            dpsi_dt = (omega_y * cos_gamma - omega_z * sin_gamma) / cos_theta
        else:
            dpsi_dt = 0.0
            
        # dγ/dt = ωx - tan(θ)*(ωy*cos(γ) - ωz*sin(γ))
        dgamma_dt = omega_x - tan_theta * (omega_y * cos_gamma - omega_z * sin_gamma)
        
        # 4. Уравнения положения (кинематические)
        # dx/dt = Vx*cos(θ)*cos(ψ) + Vy*(sin(γ)*sin(θ)*cos(ψ) - cos(γ)*sin(ψ)) + 
        #         Vz*(cos(γ)*sin(θ)*cos(ψ) + sin(γ)*sin(ψ))
        dx_dt = (Vx * cos_theta * cos_psi + 
                 Vy * (sin_gamma * sin_theta * cos_psi - cos_gamma * sin_psi) +
                 Vz * (cos_gamma * sin_theta * cos_psi + sin_gamma * sin_psi))
        
        # dy/dt = Vx*cos(θ)*sin(ψ) + Vy*(sin(γ)*sin(θ)*sin(ψ) + cos(γ)*cos(ψ)) +
        #         Vz*(cos(γ)*sin(θ)*sin(ψ) - sin(γ)*cos(ψ))
        dy_dt = (Vx * cos_theta * sin_psi + 
                 Vy * (sin_gamma * sin_theta * sin_psi + cos_gamma * cos_psi) +
                 Vz * (cos_gamma * sin_theta * sin_psi - sin_gamma * cos_psi))
        
        # dz/dt = -Vx*sin(θ) + Vy*sin(γ)*cos(θ) + Vz*cos(γ)*cos(θ)
        dz_dt = -Vx * sin_theta + Vy * sin_gamma * cos_theta + Vz * cos_gamma * cos_theta
        
        # Возвращаем производные
        return np.array([
            dx_dt, dy_dt, dz_dt,
            dVx_dt, dVy_dt, dVz_dt,
            dtheta_dt, dpsi_dt, dgamma_dt,
            domega_x_dt, domega_y_dt, domega_z_dt
        ])
    
    def update(self, dt):
        """
        Обновление состояния вертолета методом Рунге-Кутты 4-го порядка
        """
        state_vector = self.get_state_vector()
        
        # Метод Рунге-Кутты 4-го порядка
        k1 = self.dynamics(0, state_vector)
        k2 = self.dynamics(0, state_vector + 0.5 * dt * k1)
        k3 = self.dynamics(0, state_vector + 0.5 * dt * k2)
        k4 = self.dynamics(0, state_vector + dt * k3)
        
        new_state = state_vector + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.set_state_vector(new_state)
    
    def get_position(self):
        """Получить текущую позицию"""
        return np.array([self.state['x'], self.state['y'], self.state['z']])
    
    def get_velocity(self):
        """Получить текущую скорость"""
        return np.array([self.state['Vx'], self.state['Vy'], self.state['Vz']])
    
    def get_orientation(self):
        """Получить текущую ориентацию (углы Эйлера)"""
        return np.array([self.state['theta'], self.state['psi'], self.state['gamma']])
    
    def get_angular_velocity(self):
        """Получить текущую угловую скорость"""
        return np.array([self.state['omega_x'], self.state['omega_y'], self.state['omega_z']])