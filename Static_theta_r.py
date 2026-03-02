import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.optimize import fsolve
matplotlib.use('TkAgg')


colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

def isco_equation(r, M, P):
    return M * r**3 - 6*M**2 * r**2 + 9*M * P**2 * r - 4*P**2

def isco_radius(M, P):
    initial_guess = 5 * M
    sol, infodict, ier, msg = fsolve(isco_equation, initial_guess, args=(M, P), full_output=True)
    if ier == 1 and sol[0] > M:
        return sol[0]

M = 1
P_values = [0.2, 0.4, 0.6, 0.8, 1] # magnetic charge

qm=1

for i, p in enumerate(P_values):
    r_pr = (3*M + np.sqrt(9*M**2 - 8*p**2)) / 2
    r_isco = isco_radius(M, p)
    rs1 = np.logspace(np.log10(r_pr), np.log10(r_isco), 60)
    rs2 = np.logspace(np.log10(r_isco), 2.4, 160)
    thetas1 = []
    thetas2 = []
    for r in rs1:
        theta = np.atan(r / qm / p * np.sqrt((M/r - p**2/r**2)/(1 - 3*M/r + 2*p**2/r**2)))
        thetas1.append(theta)
    for r in rs2:
        theta = np.atan(r / qm / p * np.sqrt((M/r - p**2/r**2)/(1 - 3*M/r + 2*p**2/r**2)))
        thetas2.append(theta)

    color = colors[i]
    plt.plot(rs1, thetas1, color=color, linestyle = '--', linewidth = 2)
    plt.plot(rs2, thetas2, color=color, linewidth = 2, label=f'P/M={p}')

    theta_max = np.atan(r_isco / qm / p * np.sqrt((M/r_isco - p**2/r_isco**2)/(1 - 3*M/r_isco + 2*p**2/r_isco**2)))
    plt.scatter([r_isco], [theta_max], marker='^', color=color, s=60)

plt.xlabel('r/M', fontsize=20)
plt.xlim([1.5, 250])
plt.xscale('log')
plt.ylabel(r'$\theta_+$', fontsize=20)
plt.yticks([np.pi*3/8, np.pi*7/16, np.pi/2], [r'$\frac{3}{8}\pi$', r'$\frac{7}{16}\pi$', r'$\frac{\pi}{2}$'], fontsize=20)
plt.xticks(fontsize=16)

plt.gca().invert_yaxis()
plt.tick_params(axis='y', direction='in', width=1.5, length=6)
plt.tick_params(axis='x', direction='in', width=1.5, length=6)

plt.legend(frameon=False, fontsize=16)
plt.grid(True)
plt.show()
