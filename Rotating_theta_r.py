import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, root
from scipy.interpolate import CubicSpline

import matplotlib

matplotlib.use('TkAgg')

prograde = 0

SOLVER_METHOD = 'fsolve'


def photon_ring_equation(r, M, P, a, prograde=True):
    first_half = r ** 2 - 3 * M * r + 2 * P ** 2
    if prograde:
        second_half = 2 * a * np.sqrt(M * r - P ** 2)
    else:
        second_half = -2 * a * np.sqrt(M * r - P ** 2)
    return first_half + second_half


def photon_ring(M, P, a, prograde=True):
    initial_guess = 2 * M
    if prograde and P ** 2 + a ** 2 > 0.9999999 * M ** 2:
        return M
    else:
        sol, infodict, ier, msg = fsolve(photon_ring_equation, initial_guess, args=(M, P, a, prograde),
                                         full_output=True)
        if ier == 1 and sol[0] > M:
            return sol[0]


def ddR(theta, omega, r, M, P, a, qm):
    sin = np.sin(theta)
    cos = np.cos(theta)
    sin2 = sin ** 2
    cos2 = cos ** 2
    r2 = r ** 2
    a2 = a ** 2
    P2 = P ** 2
    o2 = omega ** 2
    Mr = M * r
    rho2 = r2 + a2 * cos2
    Delta = a2 + P2 + r2 - 2 * Mr

    sqrt_term = np.sqrt((a2 * (2 * Mr - P2) ** 2 * o2 * sin2 ** 2) / rho2 ** 2 + (Delta - sin2 * a2) * (
                ((a2 + r2) ** 2 * sin2 - a2 * Delta * sin2 ** 2) * o2 / rho2 + 1) / rho2)

    term1_n = (
            (a2 + P2 + r * (r - 2 * M)) * o2 * (((M - r) * sin2 * a2 ** 2 + 2 * r * (a2 + r2) * a2) * cos2 +
                                                r * (-a2 ** 2 + (a2 + P2 - Mr) * sin2 * a2 + r2 ** 2)) * sin2
    )
    term1 = term1_n / rho2 ** 3

    term2_n = 2 * a * (a2 + P2 + r * (r - 2 * M)) * omega * (a2 * M * cos2 + r * (P2 - Mr)) * (
                sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2) * sin2
    term2_d = rho2 ** 2 * (Delta - sin2 * a2)
    term2 = term2_n / term2_d

    term3_n = (a2 + P2 + r * (r - 2 * M)) * 2 * (M * a2 * cos2 + r * (P2 - Mr)) * (
                sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2) ** 2
    term3_d = 2 * rho2 * (Delta - sin2 * a2) ** 2
    term3 = term3_n / term3_d

    qm_term1 = (
                       a * (2 * Mr - P2) * omega * (-2 * P * r * (P2 - 2 * Mr) * Delta * cos * sin2 * a ** 3 / (
                           a2 + P2 + r * (r - 2 * M)) / rho2 ** 4 -
                                                    2 * P * r * Delta * cos * (
                                                                (a2 + r2) ** 2 - a2 * Delta * sin2) * a / (
                                                                a2 + P2 + r * (r - 2 * M)) / rho2 ** 4)
               ) * sin2 / rho2

    qm_term2 = a * (2 * Mr - P2) * (
            2 * a2 * P * r * (P2 - 2 * Mr) * Delta * cos / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4 -
            2 * a2 * P * r * Delta * cos * (Delta - sin2 * a2) / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
    ) * (sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2) * sin2 / (Delta - sin2 * a2)

    qm_term3 = omega * (
            2 * a2 * P * r * (P2 - 2 * Mr) * Delta * cos / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4 -
            2 * a2 * P * r * Delta * cos * (Delta - sin2 * a2) / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
    ) * ((a2 + r2) ** 2 * sin2 - a2 * Delta * sin2 ** 2) / rho2

    qm_term4 = (
                       - 2 * P * r * (P2 - 2 * Mr) * Delta * cos * sin2 * a ** 3 / (
                           a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
                       - 2 * P * r * Delta * cos * ((a2 + r2) ** 2 - a2 * Delta * sin2) * a / (
                                   a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
               ) * (sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2)

    return term1 - term2 + term3 + qm * (qm_term1 + qm_term2 - qm_term3 + qm_term4)


def ddTheta(theta, omega, r, M, P, a, qm):
    sin = np.sin(theta)
    cos = np.cos(theta)
    sin2 = sin ** 2
    cos2 = cos ** 2
    r2 = r ** 2
    a2 = a ** 2
    P2 = P ** 2
    o2 = omega ** 2
    Mr = M * r
    rho2 = r2 + a2 * cos2
    Delta = a2 + P2 + r2 - 2 * Mr

    sqrt_term = np.sqrt((a2 * (2 * Mr - P2) ** 2 * o2 * sin2 ** 2) / rho2 ** 2 + (Delta - sin2 * a2) * (
                ((a2 + r2) ** 2 * sin2 - a2 * Delta * sin2 ** 2) * o2 / rho2 + 1) / rho2)

    term1_n = (a2 * cos * sin ** 3 * (a2 * Delta * sin2 - (a2 + r2) ** 2) - rho2 * (
                (a2 + r2) ** 2 - 2 * a2 * Delta * sin2) * sin * cos) * o2
    term1 = term1_n / rho2 ** 3

    term2_n = 2 * a * (P2 - 2 * Mr) * (a2 + r2) * sin * cos * (
                sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2) * omega
    term2_d = rho2 ** 2 * (Delta - sin2 * a2)
    term2 = term2_n / term2_d

    term3_n = a2 * (P2 - 2 * Mr) * sin * cos * (sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2) ** 2
    term3_d = rho2 * (Delta - sin2 * a2) ** 2
    term3 = term3_n / term3_d

    qm_term1 = (
                       a * (2 * Mr - P2) * omega * (
                           - P * a * (r2 - a2 * cos2) * ((a2 + r2) ** 2 - a2 * Delta * sin2) * sin / (
                               a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
                           - P * a * (P2 - 2 * Mr) * (a2 + r2) * (r2 - a2 * cos2) * sin / (
                                       a2 + P2 + r * (r - 2 * M)) / rho2 ** 4)
               ) * sin2 / rho2

    qm_term2 = a * (2 * Mr - P2) * (
            a2 * P * (P2 - 2 * Mr) * (r2 - a2 * cos2) * sin / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4 -
            P * (r2 + a2) * (r2 - a2 * cos2) * (Delta - sin2 * a2) / sin / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
    ) * (sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2) * sin2 / (Delta - sin2 * a2)

    qm_term3 = omega * (
            a2 * P * (P2 - 2 * Mr) * (r2 - a2 * cos2) * sin / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4 -
            P * (r2 + a2) * (r2 - a2 * cos2) * (Delta - sin2 * a2) / sin / (a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
    ) * ((a2 + r2) ** 2 * sin2 - a2 * Delta * sin2 ** 2) / rho2

    qm_term4 = (
                       - P * a * (r2 - a2 * cos2) * ((a2 + r2) ** 2 - a2 * Delta * sin2) * sin / (
                           a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
                       - P * a * (P2 - 2 * Mr) * (a2 + r2) * (r2 - a2 * cos2) * sin / (
                                   a2 + P2 + r * (r - 2 * M)) / rho2 ** 4
               ) * (sqrt_term - (a * (2 * Mr - P2) * omega * sin2) / rho2)

    return -term1 + term2 - term3 + qm * (qm_term1 + qm_term2 - qm_term3 + qm_term4)


def system(vars, r, M, P, a, qm):
    theta, omega = vars
    return [ddR(theta, omega, r, M, P, a, qm),
            ddTheta(theta, omega, r, M, P, a, qm)]


def find_solution(params, r_val, M_value, initial_guess, prograde, method='fsolve'):
    """
    Solve the system using specified method.
    Returns raw solution - no modification except the pi-theta transform.
    """
    args = (r_val, M_value, params['P'], params['a'], params['qm'])

    if method == 'fsolve':
        sol, infodict, ier, msg = fsolve(system, initial_guess, args=args, full_output=True)
        success = (ier == 1)
        x = sol
    else:
        # Use scipy.optimize.root with specified method
        result = root(system, initial_guess, args=args, method=method)
        success = result.success
        x = result.x

    # Validate solution
    if success and 0 < x[0] < np.pi:
        if (prograde and x[1] > 0) or (not prograde and x[1] < 0):
            return [np.pi - x[0], x[1]]

    return [np.nan, np.nan]


# ============== Main ==============

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

param_sets = [
    {'P': 0.6, 'a': 0., 'qm': 1},
    {'P': 0.6, 'a': 0.2, 'qm': 1},
    {'P': 0.6, 'a': 0.4, 'qm': 1},
    {'P': 0.6, 'a': 0.6, 'qm': 1},
    {'P': 0.6, 'a': 0.8, 'qm': 1}
]

M_value = 1


for idx, params in enumerate(param_sets):
    color = colors[idx]

    r_pr = photon_ring(M_value, params['P'], params['a'], prograde)
    rs = np.logspace(np.log10(r_pr), 2.4, 180)

    results = []

    # Start from large r
    if prograde:
        initial_guess = [np.pi / 2, 0.1]
    else:
        initial_guess = [np.pi / 2, -0.1]

    theta_val, omega_val = find_solution(params, rs[-1], M_value, initial_guess, prograde, SOLVER_METHOD)
    results.append(theta_val)

    # Work backwards with continuation
    for r_val in rs[:-1][::-1]:
        if not np.isnan(theta_val):
            initial_guess = [np.pi - theta_val, omega_val]
        else:
            # Reset to default guess if previous failed
            if prograde:
                initial_guess = [np.pi / 2, 0.1]
            else:
                initial_guess = [np.pi / 2, -0.1]

        theta_val, omega_val = find_solution(params, r_val, M_value, initial_guess, prograde, SOLVER_METHOD)
        results = [theta_val] + results

    results = np.array(results)

    # Count failures
    nan_count = np.sum(np.isnan(results))
    print(f"a={params['a']}: {nan_count}/{len(results)} failed near r_pr={r_pr:.4f}")

    # Plotting - RAW results only, no interpolation except for idx==4 case you had
    if prograde:
        valid_mask = ~np.isnan(results)

        if np.any(valid_mask):
            min_r_index = np.argmin(results[valid_mask])
            # Map back to original indices
            valid_indices = np.where(valid_mask)[0]
            min_r_index_orig = valid_indices[min_r_index]
            min_r = rs[min_r_index_orig]

            # Plot with gaps where NaN
            plt.plot(rs[valid_mask][min_r_index:], results[valid_mask][min_r_index:],
                         color=color, linewidth=2, label=f"P/M={params['P']}, a/M={params['a']}")
            plt.plot(rs[valid_mask][:min_r_index], results[valid_mask][:min_r_index],
                         color=color, linewidth=2, linestyle='--')

            theta_min = results[valid_mask][min_r_index]
            plt.scatter([min_r], [theta_min], marker='|', color=color, s=400)
    else:
        valid_mask = ~np.isnan(results)

        if np.any(valid_mask):
            max_r_index = np.argmax(results[valid_mask])
            valid_indices = np.where(valid_mask)[0]
            max_r_index_orig = valid_indices[max_r_index]
            max_r = rs[max_r_index_orig]

            plt.plot(rs[valid_mask][max_r_index:], results[valid_mask][max_r_index:],
                     color=color, linewidth=2, label=f"P/M={params['P']}, a/M={params['a']}")
            plt.plot(rs[valid_mask][:max_r_index], results[valid_mask][:max_r_index],
                     color=color, linewidth=2, linestyle='--')

            theta_max = results[valid_mask][max_r_index]
            plt.scatter([max_r], [theta_max], marker='|', color=color, s=400)

plt.xlabel('r/M', fontsize=20)
plt.xscale('log')
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
if prograde:
    plt.xlim([0.9, 250])
    plt.ylabel(r'$\theta_\text{pro}$', fontsize=20)
    plt.legend(frameon=False, fontsize=16, loc='upper right')
else:
    plt.xlim([2.4, 250])
    plt.ylabel(r'$\theta_\text{retro}$', fontsize=20)
    plt.legend(frameon=False, fontsize=16, loc='lower right')

plt.gca().invert_yaxis()
plt.tick_params(axis='y', direction='in', width=1.5, length=6)
plt.tick_params(axis='x', direction='in', width=1.5, length=6)
plt.grid(True)
plt.show()
