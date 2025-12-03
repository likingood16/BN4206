"""
Comprehensive Numerics Toolkit - Organized by Week
A modular Python library for numerical methods with problem-solver pattern.
Save as numericstoolkit.py and import in separate files.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Callable, Tuple, List, Optional, Dict
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from blosum_62 import blosum_62


# =============================================================================
# WEEK 2: Signal Processing (Oscillometry)
# =============================================================================

class SignalProcessingProblem:
    """
    Wraps a raw signal for filtering and oscillometry analysis.

    HOW TO USE:
    - signal : 1D numpy array of your raw pressure/oscillometric waveform.
    - dt     : sampling interval (seconds per sample).
    - metadata (kwargs) : anything you want to tag (e.g. subject ID).

    Example:
        time = np.arange(0, 10, 0.01)
        signal = np.sin(2*np.pi*1.2*time) + 0.1*np.random.randn(len(time))
        prob = SignalProcessingProblem(signal, dt=0.01, name="BP_trial_1")
    """
    def __init__(self, signal: np.ndarray, dt: float, **kwargs):
        self.signal = signal
        self.dt = dt
        self.metadata = kwargs


class OscillometrySignalProcessor:
    """
    BP signal processing: filtering, oscillogram, SBP/DBP extraction.

    HOW TO USE (theoretical meaning):
    - Input: a SignalProcessingProblem containing your cuff/pressure signal.
    - Output: dictionary with:
        * 'bpm'       : heart rate from peak-to-peak period.
        * 'sbp_der'   : systolic pressure via derivative method.
        * 'dbp_der'   : diastolic pressure via derivative method.
        * 'sbp_fixed' : systolic pressure via fixed-ratio method.
        * 'dbp_fixed' : diastolic pressure via fixed-ratio method.

    Steps conceptually:
    1) Detect peaks in the raw signal -> estimate average period -> compute BPM.
    2) Apply simple baseline correction around each beat -> "filtered" waveform.
    3) Build oscillogram: for each beat, get oscillation amplitude vs cuff pressure.
    4) Use:
       - derivative of amplitude-pressure curve to estimate SBP/DBP,
       - fixed-ratio of max amplitude to estimate SBP/DBP again.

    Example:
        time = np.arange(0, 10, 0.01)
        signal = np.sin(2*np.pi*1.2*time) + 0.1*np.random.randn(len(time))
        prob = SignalProcessingProblem(signal, dt=0.01)
        proc = OscillometrySignalProcessor()
        res = proc.solve(prob)
        print(res['bpm'], res['sbp_der'], res['dbp_der'])
    """
    def solve(self, problem: SignalProcessingProblem) -> Dict:
        signal = problem.signal
        dt = problem.dt
        time = np.arange(0, len(signal)*dt, dt)
        peaks, _ = find_peaks(signal)
        if len(peaks) < 2:
            raise ValueError("Insufficient peaks in signal")

        sum_periods = 0
        for i in range(1, len(peaks)):
            sum_periods += (time[peaks[i]] - time[peaks[i-1]])
        period = sum_periods / (len(peaks) - 1)
        bpm = 60.0 / period

        # Simple filtering (baseline correction near last beat)
        filtered = np.zeros_like(signal)
        for i in range(len(signal)):
            if time[i] % period < 0.5 and time[i] > time[-1] - period * 0.5:
                lower_idx = int(i - round(period * 0.5 / dt))
                upper_idx = int(i + round(period * 0.5 / dt))
                filtered[i] = signal[i] - np.mean(signal[lower_idx:upper_idx])
            else:
                filtered[i] = signal[i]

        peaks_pos, _ = find_peaks(filtered)
        peaks_neg, _ = find_peaks(-filtered)
        osc_press, osc_ampl = [], []
        for j in range(min(len(peaks_pos), len(peaks_neg))):
            if peaks_pos[j] < len(signal) and peaks_neg[j] < len(signal):
                amp = abs(filtered[peaks_pos[j]] - filtered[peaks_neg[j]])
                pres = 0.5 * (signal[peaks_pos[j]] + signal[peaks_neg[j]])
                osc_press.append(pres)
                osc_ampl.append(amp)

        osc_press = np.array(osc_press)
        osc_ampl = np.array(osc_ampl)

        # Derivative method
        max_der = -1e10
        min_der = 1e10
        sbp = 0.0
        dbp = 0.0
        max_amp = -1e10
        mean_ap = 0.0
        for i in range(1, len(osc_press)):
            derivative = (osc_ampl[i] - osc_ampl[i-1]) / (osc_press[i] - osc_press[i-1])
            if derivative > max_der:
                dbp = osc_press[i]
                max_der = derivative
            if derivative < min_der:
                sbp = osc_press[i]
                min_der = derivative
            if osc_ampl[i] >= max_amp:
                max_amp = osc_ampl[i]
                mean_ap = osc_press[i]

        # Fixed-ratio method
        F_s = 0.45
        F_d = 0.85
        target_sys = F_s * max_amp
        target_dia = F_d * max_amp
        dbp_fixed = 0.0
        sbp_fixed = 0.0
        delta_d = 1e10
        delta_s = 1e10
        for i in range(len(osc_press)):
            if (abs(osc_ampl[i] - target_dia) < delta_d) and (osc_press[i] < mean_ap):
                dbp_fixed = osc_press[i]
                delta_d = abs(osc_ampl[i] - target_dia)
            if (abs(osc_ampl[i] - target_sys) < delta_s) and (osc_press[i] > mean_ap):
                sbp_fixed = osc_press[i]
                delta_s = abs(osc_ampl[i] - target_sys)

        return {
            'bpm': bpm,
            'sbp_der': sbp,
            'dbp_der': dbp,
            'sbp_fixed': sbp_fixed,
            'dbp_fixed': dbp_fixed
        }


# =============================================================================
# WEEK 3: 1D Newton-Raphson Optimization
# =============================================================================

class OptimizationProblem:
    """
    Wraps an optimization task: minimize f(x).

    HOW TO USE:
    - objfunc f(x): scalar objective to minimize (or whose derivative root we want).
    - x0          : initial guess (scalar or vector).
    - grad, hess  : optional gradient and Hessian (for ND methods; Newton1D uses
                    its own fprime, fsecond arguments instead).

    Example (scalar):
        def f(x): return (x-2)**2
        prob = OptimizationProblem(f, x0=0.0)
    """
    def __init__(self, objfunc: Callable, x0, grad=None, hess=None):
        self.objfunc = objfunc
        self.grad = grad
        self.hess = hess
        self.x0 = np.array(x0, dtype=float)


class Newton1D:
    """
    Newton-Raphson for 1D scalar optimization (finds df/dx = 0).

    HOW TO USE (theoretical meaning):
    - Goal: Find x* such that f'(x*) = 0 (stationary point of f).
    - You must provide:
        * fprime(x)  : first derivative df/dx
        * fsecond(x) : second derivative d²f/dx²
        * x0         : initial guess

    Example:
        def f(x): return (x-2)**2
        def f1(x): return 2*(x-2)
        def f2(x): return 2
        prob = OptimizationProblem(f, x0=0.0)
        newton = Newton1D()
        xopt, info = newton.solve(prob, fprime=f1, fsecond=f2)
    """
    def solve(self, problem: OptimizationProblem, maxiter: int = 1000,
              tol: float = 1e-9, fprime: Callable = None,
              fsecond: Callable = None) -> Tuple[float, Dict]:
        if fprime is None or fsecond is None:
            raise ValueError("1D Newton needs fprime and fsecond")

        x_prev = float(problem.x0) if hasattr(problem.x0, '__len__') else problem.x0
        for it in range(maxiter):
            x_next = x_prev - fprime(x_prev) / fsecond(x_prev)
            if abs(fprime(x_next)) < tol:
                break
            x_prev = x_next

        return x_next, {'iterations': it + 1, 'final_grad': float(fprime(x_next))}


# =============================================================================
# WEEK 4: Steepest Descent (ND Optimization)
# =============================================================================

class GoldenSectionLineSearch:
    """
    1D minimization via golden section search along a given direction.

    HOW TO USE:
    - Used internally by SteepestDescent to choose step size alpha.
    - Given:
        * f   : objective f(x)
        * xk  : current point
        * d   : descent direction
      it finds alpha in [a,b] minimizing f(xk - alpha*d).
    """
    def __init__(self, tol: float = 1e-9, maxiter: int = 10000):
        self.tol = tol
        self.maxiter = maxiter
        self.r = (np.sqrt(5.0) - 1.0) / 2.0

    def search(self, f: Callable, xk: np.ndarray, d: np.ndarray,
               a: float = 0.0, b: float = 3.0) -> float:
        def phi(alpha): return f(xk - alpha * d)
        r, tol = self.r, self.tol
        x1 = a + (1 - r) * (b - a)
        x2 = a + r * (b - a)
        f1 = phi(x1)
        f2 = phi(x2)

        for _ in range(self.maxiter):
            if abs(b - a) < tol:
                break
            if f1 <= f2:
                b = x2
                x2 = x1
                f2 = f1
                x1 = a + (1 - r) * (b - a)
                f1 = phi(x1)
            else:
                a = x1
                x1 = x2
                f1 = f2
                x2 = a + r * (b - a)
                f2 = phi(x2)
        return 0.5 * (a + b)


class SteepestDescent:
    """
    Steepest descent with golden section line search (ND).

    HOW TO USE:
    - Goal: minimize f(x) in R^n using gradient-based descent.
    - Inputs:
        * objfunc f(x): scalar objective (e.g. MSE over parameters).
        * grad(x)     : analytic gradient (optional). If None or use_exact_grad=False,
                        numerical finite-difference gradient is used.
        * x0          : initial parameter vector.
    - Steps:
        1) prob = OptimizationProblem(f, x0, grad=gradf)
        2) solver = SteepestDescent(use_exact_grad=True)
        3) xopt, info = solver.solve(prob, maxiter=..., tol=...)

    Example:
        def f(x):
            return (x[0]-1)**2 + 100*(x[1]-x[0]**2)**2

        def gradf(x):
            return np.array([
                2*(x[0]-1) - 400*x[0]*(x[1] - x[0]**2),
                200*(x[1] - x[0]**2)
            ])

        prob = OptimizationProblem(f, x0=[0.0, 0.0], grad=gradf)
        solver = SteepestDescent(use_exact_grad=True)
        xopt, info = solver.solve(prob, maxiter=5000, tol=1e-6)
    """
    def __init__(self, use_exact_grad: bool = True,
                 linesearch: Optional[GoldenSectionLineSearch] = None):
        self.use_exact_grad = use_exact_grad
        self.linesearch = linesearch or GoldenSectionLineSearch()

    def grad_finite_diff(self, f: Callable, x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        g = np.zeros_like(x)
        for i in range(len(x)):
            xp = x.copy(); xp[i] += eps
            xm = x.copy(); xm[i] -= eps
            g[i] = (f(xp) - f(xm)) / (2 * eps)
        return g

    def solve(self, problem: OptimizationProblem, maxiter: int = 5000,
              tol: float = 1e-6, linesearch_interval: Tuple[float, float] = (0.0, 3.0)) \
            -> Tuple[np.ndarray, Dict]:
        x = problem.x0.copy()
        history = [x.copy()]

        for it in range(maxiter):
            if problem.grad is not None and self.use_exact_grad:
                g = problem.grad(x)
            else:
                g = self.grad_finite_diff(problem.objfunc, x)

            ng = np.linalg.norm(g)
            if ng < tol:
                break
            d = -g / ng
            alpha = self.linesearch.search(problem.objfunc, x, -d, *linesearch_interval)
            x += alpha * d
            history.append(x.copy())

        return (x, {'iterations': it + 1,
                    'history': np.array(history),
                    'final_grad_norm': float(np.linalg.norm(g))})


# =============================================================================
# WEEK 5: Nelder-Mead Simplex (Derivative-Free ND Optimization)
# =============================================================================

class NelderMeadSimplex:
    """
    Custom Nelder-Mead simplex for ND optimization.

    HOW TO USE (conceptual + practical):
    - Goal:
        Minimize a scalar cost f(x), e.g. MSE(theta) over parameters theta,
        without needing gradients.

    - 1) Define parameter vector and objective:
        # x is a 1D numpy array of parameters, any dimension.
        def f(x):
            # example: Rosenbrock
            return (x[0] - 1)**2 + 100*(x[1] - x[0]**2)**2

    - 2) Choose initial guess x0:
        x0 = np.array([0.0, 0.0])

    - 3) Wrap into OptimizationProblem:
        prob = OptimizationProblem(objfunc=f, x0=x0)

    - 4) Create solver and run:
        nm = NelderMeadSimplex()
        xopt, info = nm.solve(prob, maxiter=10000, tol=1e-7, verbose=False)

      Outputs:
        * xopt          : best parameter vector found.
        * info['f_best']: f(xopt)
        * info['ops_log']: sequence of operations performed.

    Notes:
    - Works for any number of variables.
    - Good for black-box or noisy objectives (e.g. MSE from simulation).
    """
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0,
                 rho: float = 0.5, sigma: float = 0.5):
        self.alpha, self.gamma, self.rho, self.sigma = alpha, gamma, rho, sigma

    def init_simplex(self, x0: np.ndarray) -> np.ndarray:
        n = len(x0)
        simplex = np.tile(x0, (n + 1, 1))
        for i in range(n):
            step = 0.05 * (1.0 + abs(x0[i])) if x0[i] != 0 else 0.00025
            simplex[i + 1, i] += step
        return simplex

    def solve(self, problem: OptimizationProblem, maxiter: int = 10000,
              tol: float = 1e-7, verbose: bool = False) -> Tuple[np.ndarray, Dict]:
        f = problem.objfunc
        simplex = self.init_simplex(problem.x0)
        values = np.array([f(v) for v in simplex])
        ops_log = []

        for it in range(maxiter):
            idx = np.argsort(values)
            simplex = simplex[idx]
            values = values[idx]

            if np.linalg.norm(simplex[-1] - simplex[-2]) < tol:
                if verbose: print(f"Converged (geometric) at iter {it}")
                break
            if np.std(values) < tol:
                if verbose: print(f"Converged (cost) at iter {it}")
                break

            x_best = simplex[0]
            x_worst = simplex[-1]
            x_centroid = np.mean(simplex[:-1], axis=0)

            # Reflection
            x_r = x_centroid + self.alpha * (x_centroid - x_worst)
            f_r = f(x_r)
            if f_r < values[0]:
                # Extension
                x_e = x_centroid + self.gamma * (x_r - x_centroid)
                f_e = f(x_e)
                if f_e < f_r:
                    simplex[-1], values[-1] = x_e, f_e
                    ops_log.append("extension")
                else:
                    simplex[-1], values[-1] = x_r, f_r
                    ops_log.append("reflection+expand")
            elif f_r < values[-2]:
                simplex[-1], values[-1] = x_r, f_r
                ops_log.append("reflection")
            else:
                # Contraction
                if f_r < values[-1]:
                    x_c = x_centroid + self.rho * (x_r - x_centroid)
                    f_c = f(x_c)
                    if f_c < f_r:
                        simplex[-1], values[-1] = x_c, f_c
                        ops_log.append("contract-out")
                    else:
                        ops_log.append("shrink-after-reject-cout")
                        for j in range(1, len(simplex)):
                            simplex[j] = x_best + self.sigma * (simplex[j] - x_best)
                            values[j] = f(simplex[j])
                else:
                    x_c = x_centroid + self.rho * (x_worst - x_centroid)
                    f_c = f(x_c)
                    if f_c < values[-1]:
                        simplex[-1], values[-1] = x_c, f_c
                        ops_log.append("contract-in")
                    else:
                        ops_log.append("shrink-after-reject-cin")
                        for j in range(1, len(simplex)):
                            simplex[j] = x_best + self.sigma * (simplex[j] - x_best)
                            values[j] = f(simplex[j])

        best_idx = np.argmin(values)
        return (simplex[best_idx],
                {'iterations': it + 1,
                 'f_best': float(values[best_idx]),
                 'ops_log': ops_log})


# =============================================================================
# WEEK 6+: ODE Solvers (Euler, RK2, RK4, Backward Euler)
# =============================================================================

class ODEProblem:
    """
    Wraps an ODE initial-value problem: dy/dt = f(t, y, params), y(t0)=y0.

    HOW TO USE:
    - You have an ODE system:
          dy/dt = f(t, y, params)
      where y can be scalar or vector.

    - Define f(t, y, params):
        def f(t, y, params):
            k = params.get('k', 1.0)
            return np.array([-k * y[0]])

    - Define:
        tspan = (t0, tf)     # e.g. (0.0, 10.0)
        y0    = [1.0]        # initial condition

    - Pack into ODEProblem:
        prob = ODEProblem(f, tspan, y0, params={'k': 1.0})

    This prob can be passed to ForwardEuler, Heun, Midpoint, RK4, BackwardEuler.
    """
    def __init__(self, f: Callable, tspan: Tuple[float, float], y0, params: Optional[Dict] = None):
        self.f = f
        self.tspan = tspan
        self.y0 = np.array(y0, dtype=float)
        self.params = {} if params is None else params


class ForwardEuler:
    """
    Explicit forward Euler for dy/dt = f(t, y).

    HOW TO USE:
    1) Define RHS and ODEProblem (see ODEProblem).
    2) solver = ForwardEuler()
    3) t, y = solver.solve(prob, dt=0.1)

    Meaning:
    - First-order, explicit, simple method.
    - Good for non-stiff problems and quick tests.
    """
    def solve(self, problem: ODEProblem, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = problem.tspan
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(problem.y0)))
        y[0] = problem.y0
        for i in range(len(t) - 1):
            y[i + 1] = y[i] + dt * problem.f(t[i], y[i], problem.params)
        return t, y


class Heun:
    """
    Heun's method (improved Euler, 2nd order).

    HOW TO USE:
    - Same problem setup as ForwardEuler.
    - solver = Heun()
    - t, y = solver.solve(prob, dt=0.01)

    Theory:
    - Takes an Euler predictor then corrects using slope at the end of the step.
    - Approximate trapezoidal rule for ODE; better accuracy than plain Euler.
    """
    def solve(self, problem: ODEProblem, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = problem.tspan
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(problem.y0)))
        y[0] = problem.y0
        f, p = problem.f, problem.params
        for i in range(len(t) - 1):
            ti, yi = t[i], y[i]
            k1 = f(ti, yi, p)
            y_pred = yi + dt * k1
            k2 = f(ti + dt, y_pred, p)
            y[i + 1] = yi + 0.5 * dt * (k1 + k2)
        return t, y


class Midpoint:
    """
    Midpoint RK2 method (2nd order explicit).

    HOW TO USE:
    - Same ODEProblem as for Euler.
    - solver = Midpoint()
    - t, y = solver.solve(prob, dt=0.1)

    Theory:
    - Uses slope evaluated at the middle of the step (t + dt/2, y + dt/2 * k1).
    - Second-order accurate, cheaper than RK4, better than Euler.
    """
    def solve(self, problem: ODEProblem, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = problem.tspan
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(problem.y0)))
        y[0] = problem.y0
        f, p = problem.f, problem.params
        for i in range(len(t) - 1):
            ti, yi = t[i], y[i]
            k1 = f(ti, yi, p)
            y_mid = yi + 0.5 * dt * k1
            k2 = f(ti + 0.5 * dt, y_mid, p)
            y[i + 1] = yi + dt * k2
        return t, y


class RK4:
    """
    Classical 4-stage Runge-Kutta (4th order explicit).

    HOW TO USE:
    - Same ODEProblem as Euler.
    - solver = RK4()
    - t, y = solver.solve(prob, dt=0.1)

    Theory:
    - Combines four slope evaluations (k1..k4) into a 4th-order accurate step.
    - Good default choice for non-stiff ODEs when accuracy is important.
    """
    def solve(self, problem: ODEProblem, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = problem.tspan
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(problem.y0)))
        y[0] = problem.y0
        f = problem.f
        p = problem.params
        for i in range(len(t) - 1):
            ti, yi = t[i], y[i]
            k1 = f(ti, yi, p)
            k2 = f(ti + 0.5*dt, yi + 0.5*dt*k1, p)
            k3 = f(ti + 0.5*dt, yi + 0.5*dt*k2, p)
            k4 = f(ti + dt,    yi + dt*k3,      p)
            y[i + 1] = yi + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return t, y


class BackwardEuler:
    """
    Implicit backward Euler (good for stiff ODEs) with Newton iterations.

    HOW TO USE:
    1) Define stiff RHS f(t, y, params), e.g. dy/dt = -1000 y.
    2) prob = ODEProblem(f, (0.0, 1.0), y0=[1.0])
    3) solver = BackwardEuler(newton_tol=1e-10, newton_maxiter=50)
    4) t, y = solver.solve(prob, dt=0.01)

    Theory:
    - Solves y_{n+1} = y_n + dt * f(t_{n+1}, y_{n+1}) via Newton iterations.
    - Implicit and A-stable; can take larger dt for stiff problems.
    """
    def __init__(self, newton_tol: float = 1e-10, newton_maxiter: int = 50):
        self.newton_tol = newton_tol
        self.newton_maxiter = newton_maxiter

    def approx_jac(self, f: Callable, t: float, y: np.ndarray, params: Dict,
                   eps: float = 1e-8) -> np.ndarray:
        y = y.astype(float)
        n = len(y)
        J = np.zeros((n, n))
        f0 = f(t, y, params)
        for j in range(n):
            ypert = y.copy(); ypert[j] += eps
            J[:, j] = (f(t, ypert, params) - f0) / eps
        return J

    def solve(self, problem: ODEProblem, dt: float = 0.01,
              jac: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray]:
        t0, tf = problem.tspan
        t = np.arange(t0, tf, dt)
        y = np.zeros((len(t), len(problem.y0)))
        y[0] = problem.y0
        f = problem.f
        p = problem.params

        for i in range(len(t) - 1):
            ti1 = t[i + 1]
            yi = y[i].copy()
            x = yi.copy()

            for _ in range(self.newton_maxiter):
                g = x - yi - dt * f(ti1, x, p)
                if np.linalg.norm(g) < self.newton_tol:
                    break
                Jf = jac(ti1, x) if jac else self.approx_jac(f, ti1, x, p)
                A = np.eye(len(x)) - dt * Jf
                try:
                    dx = np.linalg.solve(A, -g)
                except np.linalg.LinAlgError:
                    break
                x += dx
                if np.linalg.norm(dx) < self.newton_tol:
                    break
            y[i + 1] = x
        return t, y


# =============================================================================
# WEEK 9: BVP Solvers (Shooting & Equilibrium Methods)
# =============================================================================

class BVProblem:
    """
    2nd-order BVP: y'' = g(x, y, y'), with boundary conditions y(a)=ya, y(b)=yb.

    HOW TO USE:
    - You want to solve:
          y''(x) = g(x, y, y')
      with BCs:
          y(a) = ya, y(b) = yb

    1) Define g(x, y, yp, params...):
        def g(x, y, yp, alpha=1.0):
            return -alpha * yp - y - alpha * x

    2) Choose domain and BCs:
        a, b  = 0.0, 1.0
        ya, yb = 1.0, 0.0

    3) Create BVProblem:
        prob = BVProblem(g, a, b, ya, yb, params={'alpha': 1.0})
    """
    def __init__(self, g: Callable, a: float, b: float, ya: float, yb: float,
                 params: Optional[Dict] = None):
        self.g = g
        self.a, self.b = a, b
        self.ya, self.yb = ya, yb
        self.params = {} if params is None else params


class ShootingMethodBVP:
    """
    Shooting method for 2nd-order BVPs (unknown initial slope).

    HOW TO USE:
    - Goal: Solve y'' = g(x, y, y') on [a,b], y(a)=ya, y(b)=yb,
            by guessing the missing initial slope y'(a).

    1) Define BVProblem as above:
        prob = BVProblem(g, 0.0, 1.0, ya=1.0, yb=0.0, params={'alpha': 1.0})

    2) Choose TWO guesses for y'(a):
        initial_guesses = (beta0, beta1)  # e.g. (0.0, 1.0)

    3) Choose an IVP solver (RK4 is a good default):
        shooter = ShootingMethodBVP()
        x, y = shooter.solve(prob,
                             initial_guesses=(0.0, 1.0),
                             odesolver=RK4(),
                             dt=0.1)

    Theory:
    - Convert 2nd-order BVP to a 1st-order system:
          y1' = y2
          y2' = g(x, y1, y2)
      with y1(a) = ya, y2(a) = beta (unknown).
    - Integrate for two beta guesses, observe y1(b),
      then update beta by linear interpolation until y1(b) ≈ yb.
    """
    def solve(self, problem: BVProblem, initial_guesses: Tuple[float, float],
              odesolver=None, dt: float = 0.1, tol: float = 1e-6,
              maxiter: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        if odesolver is None:
            odesolver = ForwardEuler()

        a, b = problem.a, problem.b
        ya, yb = problem.ya, problem.yb
        g = problem.g
        params = problem.params
        xeval = np.arange(a, b, dt)

        beta_prev, beta_curr = initial_guesses

        # First shot
        odeprob_prev = ODEProblem(
            lambda t, y: np.array([y[1], g(t, y[0], y[1], **params)]),
            (a, b), np.array([ya, beta_prev])
        )
        _, Yprev = odesolver.solve(odeprob_prev, dt)
        Bprev = Yprev[-1, 0]

        # Second shot
        odeprob_curr = ODEProblem(
            lambda t, y: np.array([y[1], g(t, y[0], y[1], **params)]),
            (a, b), np.array([ya, beta_curr])
        )
        _, Ycurr = odesolver.solve(odeprob_curr, dt)
        Bcurr = Ycurr[-1, 0]

        for _ in range(maxiter):
            if abs(Bcurr - yb) < tol:
                return xeval, Ycurr[:len(xeval), 0]

            slope = (Bcurr - Bprev) / (beta_curr - beta_prev)
            beta_next = beta_curr + (yb - Bcurr) / slope

            odeprob_next = ODEProblem(
                lambda t, y: np.array([y[1], g(t, y[0], y[1], **params)]),
                (a, b), np.array([ya, beta_next])
            )
            _, Ynext = odesolver.solve(odeprob_next, dt)
            Bnext = Ynext[-1, 0]

            beta_prev, beta_curr = beta_curr, beta_next
            Bprev, Bcurr = Bcurr, Bnext
            Yprev, Ycurr = Ycurr, Ynext

        return xeval, Ycurr[:len(xeval), 0]


class EquilibriumMethodBVP:
    """
    Equilibrium (finite-difference) method for linear 2nd-order BVP.

    HOW TO USE:
    - Same BVProblem definition as ShootingMethodBVP.
    - Use when BVP is linear and can be discretized with constant coefficients.

    Steps:
    1) prob = BVProblem(g, a, b, ya, yb, params={'alpha': 1.0})
    2) eqmethod = EquilibriumMethodBVP()
    3) x, y = eqmethod.solve(prob, dx=0.1)

    Theory:
    - Discretizes y'' using central differences.
    - Builds a tridiagonal linear system A y = rhs for interior nodes.
    - Enforces y(a)=ya, y(b)=yb in rhs.
    """
    def solve(self, problem: BVProblem, dx: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        a, b = problem.a, problem.b
        ya, yb = problem.ya, problem.yb
        x = np.arange(a, b, dx)
        n = len(x) - 2
        alpha = problem.params.get('alpha', 1.0)

        main_diag = -2 * alpha / (dx * dx)
        upper_diag = np.ones(n - 1)
        lower_diag = np.ones(n - 1)
        A_matrix = (np.diag(main_diag * np.ones(n), 0) +
                    np.diag(upper_diag, 1) +
                    np.diag(lower_diag, -1))

        rhs = np.zeros(n)
        for i in range(n):
            xi = x[i + 1]
            rhs[i] = dx * dx * problem.g(xi, 0, 0, **problem.params)
        rhs[0] -= ya
        rhs[-1] -= yb

        interior = np.linalg.solve(A_matrix, rhs)
        y = np.concatenate(([ya], interior, [yb]))
        return x, y


# =============================================================================
# WEEK 11: Sequence Alignment (Global & Local)
# =============================================================================

class AlignmentProblem:
    """
    Sequence alignment task definition.

    HOW TO USE:
    - seq1, seq2  : strings (DNA/RNA/protein sequences).
    - gappenalty  : negative score for inserting a gap.
    - use_blosum  : if True, use BLOSUM62 scoring for matches/mismatches.
    - blosum      : optional custom BLOSUM dict.

    Example:
        prob = AlignmentProblem("ACGTACGT", "ACGTGGT", gappenalty=-4.0)
    """
    def __init__(self, seq1: str, seq2: str, gappenalty: float = -4.0,
                 use_blosum: bool = False, blosum: Optional[Dict] = None):
        self.seq1 = seq1
        self.seq2 = seq2
        self.gappenalty = gappenalty
        self.use_blosum = use_blosum
        self.blosum = blosum or blosum_62


class BioSequenceScoring:
    """
    Match bonus and gap penalty scoring.

    HOW TO USE:
    - gap penalty: negative number (cost of introducing a gap).
    - use_blosum: if True, use BLOSUM62 for amino acids; otherwise,
                  use +1 for match, -1 for mismatch.

    Example:
        scoring = BioSequenceScoring(gappenalty=-4.0, use_blosum=False)
    """
    def __init__(self, gappenalty: float = -4.0, use_blosum: bool = False,
                 blosum: Optional[Dict] = None):
        self.gap = gappenalty
        self.use_blosum = use_blosum
        self.blosum = blosum or blosum_62

    def match_bonus(self, a: str, b: str) -> float:
        if self.use_blosum and self.blosum:
            if a in self.blosum and isinstance(self.blosum[a], dict):
                return self.blosum[a].get(b, 0)
            if (a, b) in self.blosum:
                return self.blosum[(a, b)]
            if (b, a) in self.blosum:
                return self.blosum[(b, a)]
        return 1.0 if a == b else -1.0


class GlobalAlignment:
    """
    Needleman-Wunsch global alignment.

    HOW TO USE:
    1) scoring = BioSequenceScoring(gappenalty=-4.0, use_blosum=False)
    2) ga = GlobalAlignment(scoring)
    3) prob = AlignmentProblem("ACGTACGT", "ACGTGGT", gappenalty=-4.0)
    4) a1, a2, score = ga.solve(prob)

    Theory:
    - Aligns entire sequences end-to-end.
    - Penalizes gaps anywhere; good for sequences of similar length
      where full-length alignment is desired.
    """
    def __init__(self, scoring: BioSequenceScoring):
        self.sc = scoring

    def solve(self, problem: AlignmentProblem) -> Tuple[str, str, float]:
        s1, s2 = problem.seq1, problem.seq2
        g = problem.gappenalty
        len1, len2 = len(s1), len(s2)
        scores = np.zeros((len1 + 1, len2 + 1))
        dirs = np.zeros((len1 + 1, len2 + 1), dtype=int)

        for j in range(1, len2 + 1):
            scores[0, j] = j * g
            dirs[0, j] = 1  # left
        for i in range(1, len1 + 1):
            scores[i, 0] = i * g
            dirs[i, 0] = 2  # up

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                match = scores[i-1, j-1] + self.sc.match_bonus(s1[i-1], s2[j-1])
                horiz = scores[i, j-1] + g
                vert = scores[i-1, j] + g
                cells = [horiz, vert, match]
                dirs[i, j] = int(np.argmax(cells)) + 1
                scores[i, j] = float(np.max(cells))

        a1, a2 = [], []
        i, j = len1, len2
        while i > 0 or j > 0:
            d = int(dirs[i, j])
            if d == 3:  # diag
                a1.append(s1[i-1]); a2.append(s2[j-1]); i -= 1; j -= 1
            elif d == 2:  # up
                a1.append(s1[i-1]); a2.append('-'); i -= 1
            else:  # left
                a1.append('-'); a2.append(s2[j-1]); j -= 1
        return ''.join(reversed(a1)), ''.join(reversed(a2)), float(scores[len1, len2])


class LocalAlignment:
    """
    Smith-Waterman local alignment.

    HOW TO USE:
    1) scoring = BioSequenceScoring(gappenalty=-4.0, use_blosum=False)
    2) la = LocalAlignment(scoring)
    3) prob = AlignmentProblem("ACGTACGT", "ACGTGGT", gappenalty=-4.0)
    4) a1, a2, score = la.solve(prob)

    Theory:
    - Finds the best matching subsequences within the two sequences.
    - Good when sequences share only local similarity (e.g. domains).
    """
    def __init__(self, scoring: BioSequenceScoring):
        self.sc = scoring

    def solve(self, problem: AlignmentProblem) -> Tuple[str, str, float]:
        s1, s2 = problem.seq1, problem.seq2
        g = problem.gappenalty
        len1, len2 = len(s1), len(s2)
        scores = np.zeros((len1 + 1, len2 + 1))
        dirs = np.zeros((len1 + 1, len2 + 1), dtype=int)

        max_score = 0.0
        max_pos = (0, 0)

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                match = scores[i-1, j-1] + self.sc.match_bonus(s1[i-1], s2[j-1])
                horiz = scores[i, j-1] + g
                vert = scores[i-1, j] + g
                cells = [0.0, horiz, vert, match]  # 0 for reset
                dirs[i, j] = int(np.argmax(cells))
                scores[i, j] = float(np.max(cells))

                if scores[i, j] > max_score:
                    max_score = scores[i, j]
                    max_pos = (i, j)

        a1, a2 = [], []
        i, j = max_pos
        while scores[i, j] > 0:
            d = int(dirs[i, j])
            if d == 3:
                a1.append(s1[i-1]); a2.append(s2[j-1]); i -= 1; j -= 1
            elif d == 2:
                a1.append(s1[i-1]); a2.append('-'); i -= 1
            elif d == 1:
                a1.append('-'); a2.append(s2[j-1]); j -= 1
            else:
                break

        return ''.join(reversed(a1)), ''.join(reversed(a2)), float(max_score)
import numpy as np
import random
import matplotlib.pyplot as plt
from blosum_62 import blosum_62


# =============================================================================
# Sequence Database & Visualization
# =============================================================================

class SequenceDatabase:
    """
    Handles loading and storing a set of sequences from a text file.

    HOW TO USE:
    - File format: one sequence per line (e.g. class_database.txt).
    - Use this to access all sequences and pick any by index.

    Example:
        db = SequenceDatabase("class_database.txt")
        all_seqs = db.sequences
        seq_2 = db.get_sequence(18)
    """
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.sequences = self._load_sequences()

    def _load_sequences(self):
        seqs = []
        with open(self.filepath, "r") as f:
            for line in f:
                seqs.append(line.strip())
        return seqs

    def get_sequence(self, idx: int) -> str:
        return self.sequences[idx]


class SequenceMatchMatrix:
    """
    Builds and visualizes a simple match matrix between two sequences.

    Theory:
    - Creates a 2D matrix M[i,j] = 255 if seq1[i] == seq2[j], else 0.
      This is a very simple "dotplot-style" visualization of shared letters.

    HOW TO USE:
        seq1 = "EYFQDVWECLHWWQYANRPHDIV"
        seq2 = db.get_sequence(18)

        matcher = SequenceMatchMatrix(seq1, seq2)
        M = matcher.build_matrix()
        matcher.plot_matrix()
    """
    def __init__(self, seq1: str, seq2: str):
        self.seq1 = seq1
        self.seq2 = seq2
        self.matrix = None

    def build_matrix(self) -> np.ndarray:
        display_mat = np.zeros((len(self.seq1), len(self.seq2)))
        for i in range(len(self.seq1)):
            for j in range(len(self.seq2)):
                if self.seq1[i] == self.seq2[j]:
                    display_mat[i, j] = 255
        self.matrix = display_mat
        return display_mat

    def plot_matrix(self):
        if self.matrix is None:
            self.build_matrix()
        plt.figure(1)
        plt.matshow(self.matrix, fignum=1)
        plt.xticks(range(len(self.seq2)), list(self.seq2))
        plt.yticks(range(len(self.seq1)), list(self.seq1))
        plt.show()


# =============================================================================
# Word Extraction and Scoring (BLAST-style seeds)
# =============================================================================

class WordScorer:
    """
    Extracts fixed-length words (k-mers) from a sequence and scores them.

    Theory:
    - Sliding window of length k across seq:
        seq[i:i+k]
      Each word is scored here as sum of BLOSUM62 self-scores (aa vs aa),
      which approximates a measure of how 'conserved' / 'favorable' the word is.

    HOW TO USE:
        ws = WordScorer(word_size=5)
        words, scores = ws.extract_words(seq)

        # highest scoring word:
        hs_word, hs_score = ws.get_highest_scoring_word(seq)
    """
    def __init__(self, word_size: int):
        self.word_size = word_size

    def extract_words(self, seq: str):
        words = []
        scores = []
        start = 0
        end = self.word_size
        while end <= len(seq):
            word = seq[start:end]
            words.append(word)
            # Score word via BLOSUM62 self matches
            word_score = 0
            for aa in word:
                word_score += blosum_62[aa][aa]
            scores.append(word_score)
            start += 1
            end += 1
        return words, scores

    def get_highest_scoring_word(self, seq: str):
        words, scores = self.extract_words(seq)
        if not words:
            return None, None
        max_idx = int(np.argmax(scores))
        return words[max_idx], scores[max_idx]


class WordSearcher:
    """
    Searches for a given word across a sequence database.

    HOW TO USE:
        db = SequenceDatabase("class_database.txt")
        ws = WordScorer(word_size=5)
        hs_word, hs_score = ws.get_highest_scoring_word(seq_1)

        searcher = WordSearcher(db)
        hits = searcher.find_word(hs_word)

        for seq_idx, pos in hits:
            print(f"{hs_word} found in sequence {seq_idx} at position {pos}")

    Theory:
    - Simple exact substring search using Python's str.find.
    """
    def __init__(self, database: SequenceDatabase):
        self.db = database

    def find_word(self, word: str):
        hits = []
        for i, s in enumerate(self.db.sequences):
            idx = s.find(word)
            if idx > -1:
                hits.append((i, idx))
        return hits


# =============================================================================
# BLAST Statistic Helpers (Bit score & E-value)
# =============================================================================

class BlastStats:
    """
    Helper for verifying BLAST-style statistics: bit score and E-value.

    Theory:
    - Bit score:
          S' = (λ * raw_score - ln K) / ln 2
      where λ (lambda) and K are statistical parameters from the scoring system.

    - E-value:
          E = K * m * n * exp(-λ * raw_score)
      where:
          m, n : effective lengths of database and query
          raw_score : alignment raw score.

    This class just wraps those formulas so you can reuse them.

    HOW TO USE:
        bs = BlastStats(lamb=0.267, K=0.041)
        bit = bs.bit_score(raw_score=175)
        E   = bs.e_value(raw_score=175, m_eff=m, n_eff=n)
    """
    def __init__(self, lamb: float, K: float):
        self.lamb = lamb
        self.K = K

    def bit_score(self, raw_score: float) -> float:
        return (self.lamb * raw_score - np.log(self.K)) / np.log(2)

    def e_value(self, raw_score: float, m_eff: float, n_eff: float) -> float:
        return self.K * m_eff * n_eff * np.exp(-self.lamb * raw_score)


# =============================================================================
# Random Sequence Generator
# =============================================================================

class RandomSequenceGenerator:
    """
    Generates random amino acid sequences.

    Theory:
    - Samples amino acids uniformly from the keys of BLOSUM62.
      Useful for null models or random controls.

    HOW TO USE:
        gen = RandomSequenceGenerator()
        rand_seq = gen.generate(length=74)
    """
    def __init__(self, alphabet=None):
        # default: BLOSUM62 keys (amino acids)
        self.alphabet = alphabet or list(blosum_62.keys())

    def generate(self, length: int) -> str:
        seq = ''
        for _ in range(length):
            idx = random.randint(0, len(self.alphabet) - 1)
            seq += self.alphabet[idx]
        return seq


# =============================================================================
# Example usage (can be moved to a separate script/notebook)
# =============================================================================
if __name__ == "__main__":
    # Load database
    db = SequenceDatabase("class_database.txt")

    # Task 1: visualization of matches between seq_1 and one database sequence
    seq_1 = 'EYFQDVWECLHWWQYANRPHDIV'
    seq_2 = db.get_sequence(18)
    matcher = SequenceMatchMatrix(seq_1, seq_2)
    matcher.build_matrix()
    matcher.plot_matrix()

    # Task 3 & 4: extract words, score, and search highest-scoring word
    ws = WordScorer(word_size=5)
    hs_word, hs_score = ws.get_highest_scoring_word(seq_1)
    print("Highest-scoring word:", hs_word, "score:", hs_score)

    searcher = WordSearcher(db)
    hits = searcher.find_word(hs_word)
    for seq_idx, pos in hits:
        print(f"{hs_word} was found in sequence number {seq_idx} at position {pos}")

    # Verification of BLAST report stats (you can adjust these)
    seq = 'EIFKTCCFKKDLVPYSQNWFHSRSSEAPSYDSEPMAESCHKWWQYEPEYFKTPQRK'
    raw_score = 175
    lamb = 0.267
    K = 0.041
    bs = BlastStats(lamb=lamb, K=K)
    bit_score = bs.bit_score(raw_score)
    print("Bit score:", bit_score)

    # Example placeholders for effective lengths:
    m_r = 366336838421  # database length
    n_r = len(seq)      # query length
    L_correction = 55.99968
    # You can define effective m_eff, n_eff however your assignment specifies:
    # m_eff = ...
    # n_eff = ...
    # e_val = bs.e_value(raw_score, m_eff, n_eff)

    # Additional final task: random sequence
    gen = RandomSequenceGenerator()
    random_seq = gen.generate(length=74)
    print("Random sequence:", random_seq)
