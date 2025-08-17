import numpy as np
import matplotlib.pyplot as plt

# 1. Definición de la geometría y propiedades
nodes = np.array([
    [0.0,   0.0],    # 1: L0
    [15.0,  0.0],    # 2: L1
    [30.0,  0.0],    # 3: L2
    [45.0,  0.0],    # 4: L3
    [60.0,  0.0],    # 5: L4
    [15.0,  7.5],    # 6: U1
    [30.0, 15.0],    # 7: U2
    [45.0,  7.5]     # 8: U3
])

# Conectividad de los 13 elementos (índices base 1 en MATLAB, base 0 en Python)
elems = np.array([
    [0,1], [1,2], [2,3], [3,4],    # bottom chord
    [5,6], [6,7],                  # top chord
    [1,5], [2,6], [3,7],           # verticales
    [0,5], [5,2], [2,7], [4,7]     # diagonales
])

n = nodes.shape[0]   # nodos
m = elems.shape[0]   # elementos

E = 200e6 * np.ones(m)
A = 0.01 * np.ones(m)

# 2. Vector de fuerzas nodales [klb]
F = np.zeros(2*n)
F[2*1+1] = -40    # -40 klb en uy de L1 (nodo 2)
F[2*2+1] = -50    # -50 klb en uy de L2 (nodo 3)
F[2*7+1] = -60    # -60 klb en uy de U3 (nodo 8)
F[2*0+1] =  70    # +70 klb en uy de L0 (nodo 1)
F[2*4+1] =  80    # +80 klb en uy de L4 (nodo 5)

# 3. Apoyos
pinDofs    = [0,1]        # L0 en ux1, uy1 (nodo 1)
rollerDofs = [9]          # L4 en uy5 (nodo 5)
fixedDof   = pinDofs + rollerDofs
freeDof    = [i for i in range(2*n) if i not in fixedDof]

# 4. Ensamble de la matriz global de rigidez Kg
Kg = np.zeros((2*n, 2*n))
for i in range(m):
    ni, nj = elems[i]     # ya en base 0
    xi, yi = nodes[ni]
    xj, yj = nodes[nj]
    L = np.hypot(xj-xi, yj-yi)
    c = (xj-xi)/L
    s = (yj-yi)/L
    k_loc = (E[i]*A[i]/L) * np.array([
        [ c**2,  c*s, -c**2, -c*s],
        [ c*s,  s**2, -c*s, -s**2],
        [-c**2, -c*s,  c**2,  c*s],
        [-c*s, -s**2,  c*s,  s**2]
    ])
    dof = [2*ni, 2*ni+1, 2*nj, 2*nj+1]
    Kg[np.ix_(dof, dof)] += k_loc

# 5. Solución de desplazamientos
Kff = Kg[np.ix_(freeDof, freeDof)]
Ff  = F[freeDof]
uf  = np.linalg.solve(Kff, Ff)
u   = np.zeros(2*n)
u[freeDof] = uf

# 6. Cálculo e impresión de fuerzas internas
print('\n----- CARGAS INTERNAS -----')
internal_forces = np.zeros(m)
for i in range(m):
    ni, nj = elems[i]
    xi, yi = nodes[ni]
    xj, yj = nodes[nj]
    L = np.hypot(xj-xi, yj-yi)
    c = (xj-xi)/L
    s = (yj-yi)/L
    dof = [2*ni, 2*ni+1, 2*nj, 2*nj+1]
    T = np.array([-c, -s, c, s])
    Fi = (E[i]*A[i]/L) * T @ u[dof]
    internal_forces[i] = Fi
    if Fi > 0:
        state = 'Tensión'
    elif Fi < 0:
        state = 'Compresión'
    else:
        state = 'Neutro'
    print(f'Elemento {i+1:2d} ({ni+1}–{nj+1}): {Fi:8.2f} klb → {state}')

# 7. Visualización de la armadura antes y después
X = nodes[:,0]
Y = nodes[:,1]
Uxy = np.column_stack((u[0::2], u[1::2]))
dim = max(np.ptp(X), np.ptp(Y))
scale = 0.05 * dim / np.max(np.abs(Uxy))
Xd = X + scale * Uxy[:,0]
Yd = Y + scale * Uxy[:,1]

plt.figure()
plt.title('Armadura 2D: original y deformada')
plt.xlabel('x')
plt.ylabel('y')
plt.axis('equal')
plt.grid(True)

for e in range(m):
    # Barras originales y deformadas
    plt.plot([X[elems[e,0]], X[elems[e,1]]], [Y[elems[e,0]], Y[elems[e,1]]], 'k-')
    plt.plot([Xd[elems[e,0]], Xd[elems[e,1]]], [Yd[elems[e,0]], Yd[elems[e,1]]], 'r-', linewidth=2)
    # Etiqueta con el número de elemento en el punto medio original
    xm = (X[elems[e,0]] + X[elems[e,1]]) / 2
    ym = (Y[elems[e,0]] + Y[elems[e,1]]) / 2
    plt.text(xm, ym, str(e+1), color='blue', fontsize=10, ha='center', va='center', fontweight='bold')

plt.plot(X, Y, 'ko', markersize=5, linewidth=1)
plt.plot(Xd, Yd, 'ro', markersize=5, linewidth=1)
plt.legend(['Original', 'Deformada'])
plt.show()

# 8. Impresión de desplazamientos nodales
print('\n--- DESPLAZAMIENTOS NODALES ---')
for i in range(n):
    ux = u[2*i]
    uy = u[2*i+1]
    print(f'Nodo {i+1:2d} : ux = {ux:+10.6e} ft, uy = {uy:+10.6e} ft')