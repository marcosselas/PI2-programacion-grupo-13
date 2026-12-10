import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import textwrap
import physics as ft
import my_math as mt

# Datos y constantes (copiados de Fisica para comodidad)
GAMMA = ft.GAMMA
R_AIRE = ft.R_AIRE
voltaje_sensor = ft.voltaje_sensor
fuerza_real = ft.fuerza_real
matriz_estatica = ft.matriz_estatica
vector_cargas = ft.vector_cargas
h_atm = ft.h_atm
T_atm = ft.T_atm
t_vuelo = ft.t_vuelo
v_vuelo = ft.v_vuelo
VEL_ASCENSO = 300.0

# Pre-calculamos resultados que no cambian (apartados 1, 2, 3)
reacciones_apoyos, texto_ap1 = ft.balance_de_masas(matriz_estatica.copy(), vector_cargas.copy())
m_cal, c_cal, r2_cal = ft.calibracion_motor(voltaje_sensor, fuerza_real)
h_cohete, T_cohete, a_cohete, texto_ap3 = ft.perfil_atmosferico(t_vuelo, h_atm, T_atm, VEL_ASCENSO)


def preparar_eje_secundario(ax2):
    """Configura el eje derecho (gemelo) para que se vea bien."""
    ax2.cla()
    ax2.set_visible(True)
    ax2.patch.set_visible(False)
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    ax2.xaxis.set_visible(False)


# APARTADO 1: Grafico de barras con reacciones
def apartado_1_balance(ax, ax2, params):
    r = reacciones_apoyos
    x = np.arange(3)

    ax.bar(x, r, color=["tab:blue", "tab:orange", "tab:green"], width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(["Apoyo 1", "Apoyo 2", "Apoyo 3"])
    ax.set_ylabel("Fuerza (N)")
    ax.set_title("Apartado 1 - Balance de masas")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.15 * r.max())  # Limite fijo en Y
    ax.set_xlim(-0.5, 2.5)  # Limite fijo en X
    
    # Linea de reparto uniforme
    uniforme = vector_cargas[0] / 3
    ax.axhline(uniforme, color="k", linestyle="--", label="Uniforme = " + str(round(uniforme)) + " N")
    ax.legend()
    
    residuo = np.max(np.abs(matriz_estatica @ r - vector_cargas))
    reporte = "R1 = " + str(round(r[0], 1)) + " N\nR2 = " + str(round(r[1], 1)) + " N\nR3 = " + str(round(r[2], 1)) + " N\nSuma = " + str(round(r.sum(), 1)) + " N"
    interp1 = "Las reacciones son: " + "R1 = " + str(round(r[0], 1)) + " N, R2 = " + str(round(r[1], 1)) + " N, R3 = " + str(round(r[2], 1)) + " N. La Carga se reparte de forma asimétrica por los momentos del viento: el apoyo 2 soporta la mayor reacción y el apoyo 3 la menor."
    if params.get("imprimir", True):
        print("Interpretación apartado 1:", interp1)
    return reporte, interp1


# APARTADO 2: Regresion lineal con slider de voltaje
def apartado_2_calibracion(ax, ax2, params):
    V = voltaje_sensor
    F = fuerza_real
    m = m_cal
    c = c_cal
    r2 = r2_cal
    
    F_aj = m * V + c
    Vq = params["v_consulta"]
    Fq = m * Vq + c
    
    # Datos y recta
    ax.scatter(V, F, color="red", label="Datos")
    V_linea = np.linspace(0, 5.3, 200)
    ax.plot(V_linea, m * V_linea + c, color="blue", label="F(V) = " + str(round(m, 3)) + "*V + " + str(round(c, 3)))
    
    # Punto consultado por slider
    ax.plot([Vq, Vq], [0, Fq], ":", color="green")
    ax.plot([Vq, 0], [Fq, Fq], ":", color="green")
    ax.scatter([Vq], [Fq], color="green", s=80, label="V=" + str(round(Vq, 2)) + " -> " + str(round(Fq, 2)) + " kN")
    
    ax.set_xlabel("Voltaje (V)")
    ax.set_ylabel("Empuje (kN)")
    ax.set_title("Apartado 2 - Calibracion motor")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 5.3)  # Limite fijo en X
    ax.set_ylim(-1, 70)  # Limite fijo en Y
    ax.legend()
    
    reporte = "m = " + str(round(m, 4)) + " kN/V\nc = " + str(round(c, 4)) + " kN\nF(" + str(round(Vq, 2)) + " V) = " + str(round(Fq, 2)) + " kN"
    interp2 = "La recta de calibración indica un sesgo de " + str(round(c * 1000, 1)) + " N a 0V (≈" + str(round(abs(c) / F.max() * 100, 2)) + " % del fondo de escala) y una sensibilidad de " + str(round(m, 3)) + " kN/V; con R^2 = " + str(round(r2, 5)) + "\n"
    interp2 += "el sensor piezoeléctrico es prácticamente lineal y " + str(round(Vq, 2)) + " V equivalen a " + str(round(Fq, 2)) + " kN de empuje."
    if params.get("imprimir", True):
        print("Interpretación apartado 2: ", interp2)
    return reporte, interp2


# APARTADO 3: Temperatura vs tiempo + altitud
def apartado_3_perfil(ax, ax2, params):
    t = t_vuelo
    T = T_cohete
    h = h_cohete
    
    # Temperatura
    ax.plot(t, T, color="red", label="T(t)")
    ax.scatter(h_atm / VEL_ASCENSO, T_atm, color="black", label="Tabla")
    
    # Tropopausa
    i_trop = np.argmax(T <= T_atm.min())
    ax.scatter([t[i_trop]], [T[i_trop]], color="blue", s=80, label="Tropopausa t=" + str(round(t[i_trop], 1)) + "s")
    
    # Eje derecho: altitud
    preparar_eje_secundario(ax2)
    ax2.plot(t, h / 1000, color="gray", label="h(t) km")
    ax2.set_ylabel("Altitud (km)", color="gray")
    
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Temperatura (K)")
    ax.set_title("Apartado 3 - Perfil atmosferico")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 60)  # Limite fijo en X
    ax.set_ylim(210, 295)  # Limite fijo en Y
    ax2.set_ylim(0, 19)  # Limite fijo en eje derecho
    ax.legend()
    
    reporte = "T(0) = " + str(round(T[0], 2)) + " K\nT min = " + str(round(T.min(), 2)) + " K\nTropopausa = " + str(round(t[i_trop], 1)) + " s"
    interp3 = "Temperatura cae con el gradiente troposférico estándar desde " + str(round(T[0], 1)) + "K a nivel del mar hasta " + str(round(T.min(), 1)) + "K (tropopausa a " + str(round(t[i_trop], 1)) + "s)"
    if params.get("imprimir", True):
        print("Interpretación apartado 3:", interp3)
    return reporte, interp3


# APARTADO 4: Mach vs tiempo con slider de Mach critico
def apartado_4_regimen_transonico(ax, ax2, params):
    mc = params["mach_crit"]
    
    # Mach en malla normal
    h, T, a = ft.temperatura_y_sonido(t_vuelo)
    mach = v_vuelo / a
    
    # Malla muy fina para slider suave
    t_fino = np.linspace(0, 60, 200001)
    v_fino = mt.my_interp1d(t_vuelo, v_vuelo, t_fino)
    h_fino = VEL_ASCENSO * t_fino
    T_fino = mt.my_interp1d(h_atm, T_atm, h_fino)
    a_fino = np.sqrt(GAMMA * R_AIRE * T_fino)
    M_fino = v_fino / a_fino
    
    # Donde M >= mc
    mask = M_fino >= mc
    alcanzado = np.any(mask)
    i_max = np.argmax(M_fino)
    
    ax.plot(t_vuelo, mach, color="blue", label="M(t)")
    ax.axhline(mc, color="red", linestyle="--", label="M_crit = " + str(round(mc, 2)))
    
    preparar_eje_secundario(ax2)
    ax2.plot(t_vuelo, T, color="gray", label="T(t)")
    ax2.set_ylabel("T (K)", color="gray")
    
    if alcanzado:
        # Entrada al regimen
        i = np.argmax(mask)
        if i == 0:
            i = 1
        #t_c = mt.my_interp1d(mc, [M_fino[i-1], M_fino[i]], [t_fino[i-1], t_fino[i]])
        t_c = mt.my_interp1d(np.array([M_fino[i-1], M_fino[i]]), np.array([t_fino[i-1], t_fino[i]]), mc)

        # Salida del regimen
        j = len(mask) - 1 - np.argmax(mask[::-1])
        if j >= len(mask) - 1:
            j = len(mask) - 2
        #t_s = mt.my_interp1d(mc, [M_fino[j], M_fino[j+1]], [t_fino[j], t_fino[j+1]])
        t_s = mt.my_interp1d(np.array([M_fino[j+1], M_fino[j]]), np.array([t_fino[j+1], t_fino[j]]), mc)

        h_c = VEL_ASCENSO * t_c
        T_c = mt.my_interp1d(h_atm, T_atm, h_c)
        a_c = np.sqrt(GAMMA * R_AIRE * T_c)
        v_c = mt.my_interp1d(t_vuelo, v_vuelo, t_c)
        
        ax.plot([t_c, t_c], [0, mc], ":", color="red")
        ax.scatter([t_c], [mc], color="red", s=80, label="t_c = " + str(round(t_c, 3)) + "s")
        ax.fill_between(t_fino[::200], 0, M_fino[::200], where=mask[::200], color="red", alpha=0.1)
        
        lineas = "M_crit = " + str(round(mc, 2)) + "\nt_c = " + str(round(t_c, 3)) + "s\nh = " + str(round(h_c/1000, 2)) + " km\nT = " + str(round(T_c, 1)) + " K\na = " + str(round(a_c, 1)) + " m/s\nv = " + str(round(v_c, 1)) + " m/s\nM_max = " + str(round(M_fino[i_max], 2)) + "\nt_salida = " + str(round(t_s, 2)) + "s"
        regimen = "transonico" if mc < 1.2 else "supersonico"
        interp4 = "El cohete alcanza Mach " + str(round(mc, 2)) + " en t_c =" + str(round(t_c, 3)) + "s, a " + str(round(h_c/1000, 2)) + "km de altitud donde el aire está a " + str(round(T_c, 2)) + "K (a = " + str(round(a_c, 2)) + "m/s) y vuela a " + str(round(v_c, 2)) + "m/s; "
        interp4 += "permanece en régimen " + str(regimen) + " hasta t = " + str(round(t_s, 2)) + " s, por lo que la estructura debe soportar el pico de resistencia de onda en ese intervalo."
    else:
        lineas = "M_crit = " + str(round(mc, 2)) + "\nNo alcanzado\nM_max = " + str(round(M_fino[i_max], 2))
        interp4 = "El cohete solo llega a Mach " + str(round(M_fino[i_max], 2)) + "(t = " + str(round(M_fino[i_max], 2)) + " s), por debajo del Mach crítico " + str(round(mc, 2)) + ": con este perfil de velocidad la ecuación M(t) = " + str(round(mc, 2)) + " no tiene solución."
    
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Mach")
    ax.set_title("Apartado 4 - Regimen transonico (mueve slider Mach)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 60)  # Limite fijo en X
    ax.set_ylim(0, max(2.0, mc * 1.3))  # Limite fijo en Y, adapta a Mach critico
    ax2.set_ylim(210, 295)  # Limite fijo en eje derecho
    ax.legend()
    
    if params.get("imprimir", True):
        print("Interpretación del apartado 4:", interp4)
    return lineas, interp4


# APARTADO 5: Aceleracion vs tiempo
def apartado_5_acelerometro(ax, ax2, params):
    t = t_vuelo
    v = v_vuelo
    dt = t[1] - t[0]
    
    a_long = ft.acelerometro_virtual(t, v)[0]
    
    i_max = np.argmax(a_long)
    i_min = np.argmin(a_long)
    g0 = 9.80665
    
    signos = np.sign(a_long)
    cruces = np.where(np.diff(signos) != 0)[0]
    if len(cruces) > 0:
        t_vmax = t[cruces[0]]
    else:
        t_vmax = t[np.argmax(v)]
    
    ax.plot(t, a_long, color="green", label="a(t)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.scatter([t[i_max]], [a_long[i_max]], color="red", s=80, label="a_max = " + str(round(a_long[i_max], 1)))
    ax.scatter([t[i_min]], [a_long[i_min]], color="purple", s=80, label="a_min = " + str(round(a_long[i_min], 1)))
    
    preparar_eje_secundario(ax2)
    ax2.plot(t, v, color="gray", label="v(t)")
    ax2.set_ylabel("v (m/s)", color="gray")
    
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Aceleracion (m/s^2)")
    ax.set_title("Apartado 5 - Acelerometro virtual")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 60)  # Limite fijo en X
    ax.set_ylim(-20, 50)  # Limite fijo en Y
    ax2.set_ylim(0, 850)  # Limite fijo en eje derecho
    ax.legend()
    
    reporte = "dt = " + str(round(dt, 5)) + "s\na_max = " + str(round(a_long[i_max], 2)) + " (" + str(round(a_long[i_max]/g0, 2)) + "g)\nt_max = " + str(round(t[i_max], 2)) + "s\na_min = " + str(round(a_long[i_min], 2)) + " (" + str(round(a_long[i_min]/g0, 2)) + "g)\nt_min = " + str(round(t[i_min], 2)) + "s\na(0) = " + str(round(a_long[0], 2)) + "\na=0 en t=" + str(round(t_vmax, 2))
    interp5 = "El acelerómetro virtual registra un pico de " + str(round(a_long[i_max], 1)) + " m/s^2 (" + str(round(a_long[i_max]/g0, 2)) + "g) en t=" + str(round(t[i_max], 2)) + "s; la aceleración se anula en t ≈ " + str(round(t_vmax, 2)) + " s (velocidad máxima) y a partir de ahí el perfil decelera hasta " + str(round(a_long[i_min], 2)) + "m/s²\nen t = " + str(round(t[i_min], 2)) + " s."
    if params.get("imprimir", True):
        print("Interpretación apartado 5:", interp5)
    return reporte, interp5


# APARTADO 6: Velocidad + area + altitud acumulada
def apartado_6_apogeo(ax, ax2, params):
    t = t_vuelo
    v = v_vuelo
    h_total, h_acum, _ = ft.altitud_apogeo(t, v)
    
    ax.plot(t, v, color="blue", label="v(t)")
    ax.fill_between(t, 0, v, color="blue", alpha=0.15, label="Area = h")
    
    preparar_eje_secundario(ax2)
    ax2.plot(t, h_acum / 1000, color="orange", label="h(t) km")
    ax2.set_ylabel("Altitud (km)", color="orange")
    
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Velocidad (m/s)")
    ax.set_title("Apartado 6 - Altitud apogeo")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 60)  # Limite fijo en X
    ax.set_ylim(0, 850)  # Limite fijo en Y
    ax2.set_ylim(0, 18)  # Limite fijo en eje derecho
    ax.legend()
    
    al = -0.02
    be = np.pi / 60.0
    h_exacta = 800.0 * be * (1.0 + np.exp(al * 60.0)) / (al ** 2 + be ** 2)
    err = abs(h_total - h_exacta) / h_exacta * 100.0
    
    reporte = "h_total = " + str(round(h_total, 2)) + " m (" + str(round(h_total/1000, 3)) + " km)\nExacta = " + str(round(h_exacta, 2)) + " m\nError = " + str(round(err, 4)) + " %"
    interp6 = "Integrando la velocidad con la regla del trapecio, el cohete alcanza una altitud de " + str(round(h_total/1000, 2)) + " km a t=60s. Un error de " + str(round(err, 4)) + "% frente a la integral exacta del perfil."
    if params.get("imprimir", True):
        print("Interpretación apartado 6:", interp6)
    return reporte, interp6


# DASHBOARD PRINCIPAL
ETIQUETAS = ["1 Balance masas", "2 Calibracion motor", "3 Perfil atmosferico", 
             "4 Regimen transonico", "5 Acelerometro virtual", "6 Altitud apogeo"]

FUNCIONES = {
    1: apartado_1_balance,
    2: apartado_2_calibracion,
    3: apartado_3_perfil,
    4: apartado_4_regimen_transonico,
    5: apartado_5_acelerometro,
    6: apartado_6_apogeo
}


def construir_dashboard():
    """Crea la ventana interactiva completa."""
    params = {"mach_crit": 1.2, "v_consulta": 3.0, "imprimir": True}
    
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("Telemetria AeroPy-I", fontsize=14, fontweight="bold")
    
    # Areas de la figura: [izquierda, abajo, ancho, alto] en 0..1
    ax = fig.add_axes([0.35, 0.37, 0.57, 0.53])      # Grafico principal
    ax2 = ax.twinx()                                   # Eje derecho
    ax_radio = fig.add_axes([0.02, 0.55, 0.25, 0.35]) # Botones radio
    ax_rep = fig.add_axes([0.02, 0.05, 0.25, 0.42])   # Reporte numerico
    ax_int = fig.add_axes([0.35, 0.03, 0.61, 0.15])   # Interpretacion
    ax_sl_mach = fig.add_axes([0.44, 0.26, 0.42, 0.03]) # Slider Mach
    ax_sl_volt = fig.add_axes([0.44, 0.26, 0.42, 0.03]) # Slider Voltaje
    
    ax_radio.set_title("Apartado")
    ax_rep.set_title("Reporte")
    ax_int.set_title("Interpretacion")
    ax_rep.set_xticks([])
    ax_rep.set_yticks([])
    ax_int.set_xticks([])
    ax_int.set_yticks([])
    
    txt_rep = ax_rep.text(0.04, 0.96, "", va="top", family="monospace", fontsize=8, transform=ax_rep.transAxes)
    txt_int = ax_int.text(0.015, 0.92, "", va="top", fontsize=9, transform=ax_int.transAxes)
    
    radio = RadioButtons(ax_radio, ETIQUETAS, active=0)
    
    
    sl_mach = Slider(ax_sl_mach, "Mach critico", 0.8, 2.5, valinit=1.2, valstep=0.01)
    sl_volt = Slider(ax_sl_volt, "Voltaje (V)", 0.0, 5.3, valinit=3.0, valstep=0.05)
    
    def redibujar():
        n = ETIQUETAS.index(radio.value_selected) + 1
        
        # Muestra solo el slider correspondiente
        ax_sl_mach.set_visible(n == 4)
        ax_sl_volt.set_visible(n == 2)
        
        ax.cla()
        if n in (1, 2):
            ax2.cla()
            ax2.set_visible(False)
        else:
            preparar_eje_secundario(ax2)
        
        reporte, interp = FUNCIONES[n](ax, ax2, params)
        txt_rep.set_text(reporte)
        txt_int.set_text(textwrap.fill(interp, 100))
        fig.canvas.draw_idle()
    
    def al_elegir(_):
        params["imprimir"] = True
        redibujar()
    
    def al_mover(_):
        params["mach_crit"] = sl_mach.val
        params["v_consulta"] = sl_volt.val
        params["imprimir"] = False
        redibujar()
    
    radio.on_clicked(al_elegir)
    sl_mach.on_changed(al_mover)
    sl_volt.on_changed(al_mover)
    
    redibujar()
    return fig, (radio, sl_mach, sl_volt)

def iniciar_dashboard():
    fig_dash, widgets_dash = construir_dashboard()
    plt.show()

    return fig_dash, widgets_dash

if __name__ == "__main__":
    iniciar_dashboard()

