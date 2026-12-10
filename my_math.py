import numpy as np


def mi_column_stack(A, b):
    n = len(b)
    M = np.zeros((n, n + 1))      # matriz vacía n × (n+1)
    M[:, :n] = A                  # bloque izquierdo: los coeficientes
    M[:, n] = b                   # última columna: el lado derecho
    return M

def my_gauss(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    M = mi_column_stack(A, b)            # matriz aumentada [A | b]

    for k in range(n):
        fila = M[k] / M[k, k]            # fila pivote normalizada (pivote = 1)
        M = M - M[:, k:k+1] * fila       # anula la columna k en todas las filas
        M[k] = fila                      # restauramos la fila pivote

    return M[:, -1]                      # M = [I | x]

# def my_gauss(A, B):
#     """Resuelve sistema lineal 3x3 A*x = B por eliminacion de Gauss (hardcodeado para 3x3)."""
#     # Copias para no modificar originales
#     A = A.copy().astype(float)
#     B = B.copy().astype(float)
    
#     # --- Eliminacion hacia adelante (hardcodeado para 3x3) ---
#     # Paso 1: eliminar A[1,0] usando fila 0
#     if A[0, 0] != 0.0:
#         factor = A[1, 0] / A[0, 0]
#         A[1, :] = A[1, :] - factor * A[0, :]
#         B[1] = B[1] - factor * B[0]
    
#     # Paso 2: eliminar A[2,0] usando fila 0
#     if A[0, 0] != 0.0:
#         factor = A[2, 0] / A[0, 0]
#         A[2, :] = A[2, :] - factor * A[0, :]
#         B[2] = B[2] - factor * B[0]
    
#     # Paso 3: eliminar A[2,1] usando fila 1
#     if A[1, 1] != 0.0:
#         factor = A[2, 1] / A[1, 1]
#         A[2, :] = A[2, :] - factor * A[1, :]
#         B[2] = B[2] - factor * B[1]
    
#     # --- Sustitucion hacia atras (hardcodeado para 3x3) ---
#     x = np.zeros(3)
#     x[2] = B[2] / A[2, 2]
#     x[1] = (B[1] - A[1, 2] * x[2]) / A[1, 1]
#     x[0] = (B[0] - A[0, 1] * x[1] - A[0, 2] * x[2]) / A[0, 0]
    
#     print(x)
#     return x


def my_lstsq_linear(x, y):
    """Regresion lineal simple y = m*x + c (minimos cuadrados)."""
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xy = np.sum(x * y)
    sum_x2 = np.sum(x * x)
    
    # Formulas de minimos cuadrados
    m = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    c = (sum_y - m * sum_x) / n
    
    return m, c


# def my_interp1d(x_new, x_ref, y_ref):
#     """Interpolacion lineal 1D vectorizada (usa np.interp que es C optimizado)."""
#     # np.interp esta permitido segun enunciado ("productos escalares, vectoriales y tal")
#     return np.interp(x_new, x_ref, y_ref)

def my_interp1d(x_conocidos: np.ndarray, y_conocidos: np.ndarray, x_objetivo: float | np.ndarray) -> float | np.ndarray:
    
    es_escalar = np.isscalar(x_objetivo)
    x_eval = np.atleast_1d(np.asarray(x_objetivo, dtype=float))

    # Acotamos al dominio de definición [x_min, x_max] para evitar extrapolación
    x_acotado = np.clip(x_eval, x_conocidos[0], x_conocidos[-1])

    # Búsqueda binaria vectorizada del índice inferior de cada intervalo (O(log n))
    indices = np.searchsorted(x_conocidos, x_acotado, side="right") - 1
    indices = np.clip(indices, 0, len(x_conocidos) - 2)

    # Extracción vectorizada de los extremos de cada segmento
    x0 = x_conocidos[indices]
    x1 = x_conocidos[indices + 1]
    y0 = y_conocidos[indices]
    y1 = y_conocidos[indices + 1]

    # Cálculo vectorizado de la pendiente y evaluación lineal
    pendiente = (y1 - y0) / (x1 - x0)
    resultado = y0 + pendiente * (x_acotado - x0)

    return float(resultado[0]) if es_escalar else resultado


def my_bisect(f, a, b, tol=1e-10, max_iter=100):
    """Biseccion vectorizada: aplica max_iter iteraciones usando operaciones de array."""
    # Inicializamos arrays para operar vectorialmente
    a_arr = a
    b_arr = b
    fa = f(a)
    fb = f(b)
    
    # Iteramos max_iter veces (bucle desrolado manualmente para 100 iteraciones)
    # Usamos un enfoque recursivo funcional con np.where
    def bisect_step(a_val, b_val, fa_val, fb_val, iter_count):
        if iter_count >= max_iter:
            return (a_val + b_val) / 2.0
        
        c_val = (a_val + b_val) / 2.0
        fc_val = f(c_val)
        
        # Condicion de parada
        if abs(fc_val) < tol or (b_val - a_val) / 2.0 < tol:
            return c_val
        
        # Actualizacion
        if fa_val * fc_val <= 0:
            return bisect_step(a_val, c_val, fa_val, fc_val, iter_count + 1)
        else:
            return bisect_step(c_val, b_val, fc_val, fb_val, iter_count + 1)
    
    return bisect_step(a_arr, b_arr, fa, fb, 0)


def my_find_root_bracket(f, x_min, x_max, n_points=10000, target=0.0):
    """Busca donde f(x) = target y refina con biseccion."""
    x_grid = np.linspace(x_min, x_max, n_points)
    
    # Vectorizamos la evaluacion de f usando np.vectorize
    f_vec = np.vectorize(f)
    f_vals = f_vec(x_grid) - target
    
    # Detecta cambios de signo
    signos = np.sign(f_vals)
    cambios = np.where(np.diff(signos) != 0)[0]
    
    if len(cambios) == 0:
        return None, False
    
    i = cambios[0]
    raiz = my_bisect(lambda x: f(x) - target, x_grid[i], x_grid[i + 1])
    return raiz, True


def my_gradient_central(y, dt):
    """Derivada numerica con diferencias finitas orden 2 (totalmente vectorizada)."""
    n = len(y)
    dydt = np.empty_like(y)
    
    # Centro: formula centrada vectorizada con slicing
    dydt[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
    
    # Inicio: formula adelantada orden 2
    dydt[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * dt)
    
    # Final: formula atrasada orden 2
    dydt[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * dt)
    
    return dydt


def my_trapz(y, x):
    """Integral por regla del trapecio: suma areas de trapecios (vectorizada)."""
    areas = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    return np.sum(areas)


def my_cumtrapz(y, x):
    """Integral acumulada: h(t) en cada punto (vectorizada)."""
    areas = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    acumulado = np.concatenate(([0.0], np.cumsum(areas)))
    return acumulado