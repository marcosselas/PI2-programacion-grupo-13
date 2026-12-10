import numpy as np
import my_math as mt
import scipy as sp


GAMMA = 1.4
R_AIRE = 287.0

# 1. Calibracion del sensor: voltaje vs fuerza
voltaje_sensor = np.array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real = np.array([0.0, 15.2, 31.0, 48.5, 65.3])

# 2. Reacciones en la plataforma (3 apoyos)
matriz_estatica = np.array([
    [1.0, 1.0, 1.0],    # Suma de fuerzas Z
    [0.0, 1.5, -1.5],   # Momentos en X
    [-2.0, 1.0, 1.0]    # Momentos en Y
])
vector_cargas = np.array([25000.0, 1500.0, -800.0])  # [N, Nm, Nm]

# 3. Atmosfera estandar: altitud, temperatura, presion
h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])
P_atm = np.array([101325, 79501, 61660, 47217, 35651, 26499, 19399, 14170])

# 4. Telemetria de vuelo: tiempo y velocidad
t_vuelo = np.linspace(0, 60, 1200)  # 1200 puntos entre 0 y 60 s
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)

VEL_ASCENSO = 300.0  # m/s, ascenso lineal h(t) = 300*t
MACH_CRIT = 1.2


print(np.linalg.cond(matriz_estatica)) #1.414213562373095 (´ta bien ☻)

#APARTADO 1: Balance de masas (Sistema Lineal)
A = np.array([[1.0, 1.0, 1.0], [0.0, 1.5, -1.5], [-2.0, 1.0, 1.0]])
b = np.array([25000.0, 1500.0, -800.0])
print(mt.my_gauss(A, b)) #[8600. 8700. 7700.]
print(np.linalg.solve(A, b)) #[8600. 8700. 7700.]


#APARTADO 2: Calibración del motor (Regresión Lineal)
voltaje_sensor = np.array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real = np.array([0.0, 15.2, 31.0, 48.5, 65.3])

print(mt.my_lstsq_linear(voltaje_sensor, fuerza_real))  #(12.8, 0.0)
print(np.polyfit(voltaje_sensor, fuerza_real, 1))  #(12.8, 0.0)

# APARTADO 3: Perfil atmosferico (Interpolación 1D)
VEL_ASCENSO = 300.0 
h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])
t_vuelo = np.linspace(0, 60, 1200)
print(mt.my_interp1d(h_atm, T_atm, VEL_ASCENSO * t_vuelo))  # [288.15 288.05241868 287.95483736 ... 216.65 216.65 216.65]
print(np.interp(VEL_ASCENSO * t_vuelo, h_atm, T_atm))      # [288.15 288.05241868 287.95483736 ... 216.65 216.65 216.65]

# APARTADO 4: Regimen transonico 
def f_mach(tau):
    return np.interp(tau, t_vuelo, v_vuelo) / np.sqrt(
        GAMMA * R_AIRE * mt.my_interp1d(h_atm, T_atm, VEL_ASCENSO * tau)
    ) - 1.2
print(mt.my_bisect(f_mach, 0.0, 20.0, tol=1e-10))                   # 13.093654569238424
print(sp.optimize.brentq(f_mach, 0.0, 20.0, xtol=1e-12))            # 13.093654569226718

# APARTADO 5: Acelerometro virtual
print(mt.my_gradient_central(v_vuelo, t_vuelo[1] - t_vuelo[0]))     # [ 41.8879557 41.8039489 41.71986198 ... -12.66679529 -12.64161491 -12.61640995]
print(np.gradient(v_vuelo, t_vuelo[1] - t_vuelo[0], edge_order=2))    # [ 41.8879557 41.8039489 41.71986198 ... -12.66679529 -12.64161491 -12.61640995]

# APARTADO 6: Altitud apogeo
print(mt.my_trapz(v_vuelo, t_vuelo))                       # 17349.442907420074
print(sp.integrate.trapezoid(v_vuelo, t_vuelo))            # 17349.442907420074
print(mt.my_cumtrapz(v_vuelo, t_vuelo))                                   # [0.00000000e+00 5.23947285e-02 2.09473730e-01 ... 1.73493796e+04 1.73494271e+04 1.73494429e+04]
print(sp.integrate.cumulative_trapezoid(v_vuelo, t_vuelo, initial=0.0))   # [0.00000000e+00 5.23947285e-02 2.09473730e-01 ... 1.73493796e+04 1.73494271e+04 1.73494429e+04]

