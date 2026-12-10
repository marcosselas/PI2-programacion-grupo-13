import numpy as np
import my_math as mt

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


def temperatura_y_sonido(t):
    """Calcula altura, temperatura y velocidad del sonido en cada instante."""
    h = VEL_ASCENSO * t
    T = mt.my_interp1d(h_atm, T_atm, h)
    a = np.sqrt(GAMMA * R_AIRE * T)
    return h, T, a


# APARTADO 1: Balance de masas
def balance_de_masas(matriz, vector):
    """Resuelve A*x = b para encontrar reacciones en los 3 apoyos."""
    reacciones = mt.my_gauss(matriz.copy(), vector.copy())
    r1, r2, r3 = reacciones

    salida = "--- APARTADO 1: Balance de Masas ---\n"
    salida += "Las reacciones son: R1=" + str(round(r1, 1)) + " N, R2=" + str(round(r2, 1)) + " N, R3=" + str(round(r3, 1)) + " N.\n"
    salida += "Interpretacion: La carga se distribuye de forma asimetrica para contrarrestar los momentos del viento.\n"
    salida += "-" * 40 + "\n"

    print(salida)
    return reacciones, salida


# APARTADO 2: Calibracion del motor
def calibracion_motor(voltaje, fuerza):
    """Encuentra recta F(V) = m*V + c que mejor ajusta los datos."""
    m, c = mt.my_lstsq_linear(voltaje, fuerza)
    fuerza_ajustada = m * voltaje + c
    residuos = fuerza - fuerza_ajustada
    mse = np.mean(residuos ** 2)
    rmse = np.sqrt(mse)
    r2 = 1.0 - np.sum(residuos ** 2) / np.sum((fuerza - np.mean(fuerza)) ** 2)

    salida = "--- APARTADO 2: Calibracion del Motor ---\n"
    salida += "m (sensibilidad) = " + str(round(m, 4)) + " kN/V\n"
    salida += "c (offset)       = " + str(round(c, 4)) + " kN\n"
    salida += "MSE = " + str(round(mse, 4)) + " kN^2   RMSE = " + str(round(rmse, 3)) + " kN\n"
    salida += "R^2  = " + str(round(r2, 6)) + "\n"
    salida += "Interpretacion: Sesgo de " + str(round(c * 1000, 1)) + " N a 0V, sensibilidad " + str(round(m, 3)) + " kN/V, R^2 = " + str(round(r2, 5)) + "\n"
    salida += "-" * 40 + "\n"

    print(salida)
    return m, c, r2


# APARTADO 3: Perfil atmosferico
def perfil_atmosferico(tiempo, h_ref, T_ref, vel_ascenso=300.0):
    """Interpolacion 1D para T(t) dado h(t) = vel_ascenso * t."""
    h_vuelo = vel_ascenso * tiempo
    T_vuelo = mt.my_interp1d(h_ref, T_ref, h_vuelo)
    a_vuelo = np.sqrt(GAMMA * R_AIRE * T_vuelo)

    # Encuentra donde empieza la tropopausa (temperatura constante)
    i_trop = np.argmax(T_vuelo <= T_ref.min())
    if i_trop == 0 and T_vuelo[0] > T_ref.min():
        i_trop = len(T_vuelo) - 1

    salida = "--- APARTADO 3: Perfil Atmosferico ---\n"
    salida += "Altitud maxima estimada: " + str(round(h_vuelo[-1], 1)) + " m\n"
    salida += "Temperatura a nivel del mar (t=0): " + str(round(T_vuelo[0], 2)) + " K (" + str(round(T_vuelo[0] - 273.15, 2)) + " C)\n"
    salida += "Temperatura minima: " + str(round(np.min(T_vuelo), 2)) + " K (" + str(round(np.min(T_vuelo) - 273.15, 2)) + " C)\n"
    salida += "Interpretacion: Gradiente -6.5 K/km hasta 12 km, luego isoterma a 216.65 K\n"
    salida += "-" * 40 + "\n"

    print(salida)
    return h_vuelo, T_vuelo, a_vuelo, salida


# APARTADO 4: Regimen transonico
def regimen_transonico(t, v, h_ref, T_ref, mach_crit, vel_ascenso=300.0):
    """Busca instante t_c donde M(t) = mach_crit."""

    def M_minus_crit(tau):
        h = vel_ascenso * tau
        T = mt.my_interp1d(h_ref, T_ref, h)
        a = np.sqrt(GAMMA * R_AIRE * T)
        v_tau = np.interp(tau, t, v)
        return v_tau / a - mach_crit

    t_c, found = mt.my_find_root_bracket(M_minus_crit, t[0], t[-1], n_points=20001, target=0.0)

    if found:
        h_c = vel_ascenso * t_c
        T_c = mt.my_interp1d(h_ref, T_ref, h_c)
        a_c = np.sqrt(GAMMA * R_AIRE * T_c)
        #v_c = np.interp(t_c, t, v)
        v_c = mt.my_interp1d(t_c, t, v)

        salida = "--- APARTADO 4: Regimen Transonico ---\n"
        salida += "Mach critico  = " + str(round(mach_crit, 2)) + "\n"
        salida += "t_c           = " + str(round(t_c, 3)) + " s\n"
        salida += "h(t_c)        = " + str(round(h_c / 1000, 2)) + " km\n"
        salida += "T(t_c)        = " + str(round(T_c, 2)) + " K\n"
        salida += "a(t_c)        = " + str(round(a_c, 1)) + " m/s\n"
        salida += "v(t_c)        = " + str(round(v_c, 1)) + " m/s\n"
        salida += "Interpretacion: Cohete alcanza Mach " + str(round(mach_crit, 2)) + " en t=" + str(round(t_c, 3)) + "s a " + str(round(h_c/1000, 2)) + " km\n"
        salida += "-" * 40 + "\n"

        print(salida)
        return t_c, salida
    else:
        salida = "--- APARTADO 4: Regimen Transonico ---\n"
        salida += "Mach critico  = " + str(round(mach_crit, 2)) + "\n"
        salida += "t_c           = no alcanzado\n"
        salida += "-" * 40 + "\n"

        print(salida)
        return None, salida


# APARTADO 5: Acelerometro virtual
def acelerometro_virtual(t, v):
    """Derivada numerica a_long = dv/dt con diferencias centradas orden 2."""
    dt = t[1] - t[0]
    a_long = mt.my_gradient_central(v, dt)

    i_max = np.argmax(a_long)
    i_min = np.argmin(a_long)
    g0 = 9.80665

    # Busca donde la aceleracion cruza por cero (velocidad maxima)
    signos = np.sign(a_long)
    cruces = np.where(np.diff(signos) != 0)[0]
    if len(cruces) > 0:
        t_vmax = t[cruces[0]]
    else:
        t_vmax = t[np.argmax(v)]

    salida = "--- APARTADO 5: Acelerometro Virtual ---\n"
    salida += "dt            = " + str(round(dt, 5)) + " s\n"
    salida += "a max         = " + str(round(a_long[i_max], 2)) + " m/s^2 (" + str(round(a_long[i_max] / g0, 2)) + " g)\n"
    salida += "t(a max)      = " + str(round(t[i_max], 2)) + " s\n"
    salida += "a min         = " + str(round(a_long[i_min], 2)) + " m/s^2 (" + str(round(a_long[i_min] / g0, 2)) + " g)\n"
    salida += "t(a min)      = " + str(round(t[i_min], 2)) + " s\n"
    salida += "a(t=0)        = " + str(round(a_long[0], 2)) + " m/s^2\n"
    salida += "a = 0 (v max) = " + str(round(t_vmax, 2)) + " s\n"
    salida += "Interpretacion: Pico " + str(round(a_long[i_max], 1)) + " m/s^2 (" + str(round(a_long[i_max]/g0, 2)) + " g) en t=" + str(round(t[i_max], 2)) + "s\n"
    salida += "-" * 40 + "\n"

    print(salida)
    return a_long, salida


# APARTADO 6: Altitud apogeo
def altitud_apogeo(t, v):
    """Integracion numerica h_total = integral v dt con regla del trapecio."""
    h_total = mt.my_trapz(v, t)
    h_acum = mt.my_cumtrapz(v, t)

    # Referencia analitica exacta
    al = -0.02
    be = np.pi / 60.0
    h_exacta = 800.0 * be * (1.0 + np.exp(al * 60.0)) / (al ** 2 + be ** 2)
    err_rel = abs(h_total - h_exacta) / h_exacta * 100.0

    salida = "--- APARTADO 6: Altitud Apogeo ---\n"
    salida += "h_total (trapecio) = " + str(round(h_total, 2)) + " m (" + str(round(h_total / 1000, 3)) + " km)\n"
    salida += "h_total (analitica)= " + str(round(h_exacta, 2)) + " m\n"
    salida += "Error relativo     = " + str(round(err_rel, 4)) + " %\n"
    salida += "Interpretacion: Cohete alcanza " + str(round(h_total/1000, 2)) + " km a t=60s, error " + str(round(err_rel, 3)) + "%\n"
    salida += "-" * 40 + "\n"

    print(salida)
    return h_total, h_acum, salida