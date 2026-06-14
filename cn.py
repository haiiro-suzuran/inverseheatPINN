"""
forward_model_fgm.py
--------------------
Forward model for a functionally graded material (FGM) rod.
Representative of a ceramic-to-metal gradient (e.g. ZrO2/Al2O3 -> SS304 type).

PDE:   rho_cp(x) * dT/dt = d/dx[k(x) * dT/dx] + g(x)
BCs:   T(0,t) = T1 = 25C,  T(L,t) = T2 = 25C   (fixed-temp heat sinks)
IC:    T(x,0) = 25C                              (flat, since T1=T2)

Material profiles (both functions of position x, NO algebraic relation):
  k(x)     : Voigt linear mixing rule         k(0)=10,  k(L)=50  W/m/K
  rho_e(x) : Power-law (percolation) mixing   rho_e(0)=1e-3, rho_e(L)=1e-5 Ohm*m
  g(x)     = I^2 * rho_e(x) / A^2            g(0)=2.5e6, g(L)=2.5e4  W/m^3

k increases left->right (more metal = better conductor)
g decreases left->right (more metal = lower resistivity = less Joule heat)
Both vary by different amounts and with different functional forms.

Peak steady-state temperature: ~53C at x/L ~ 0.24  (rise of 28C above T1)
Diffusion timescale: tau ~ 3800s  =>  t_end = 12000s covers ~3 tau
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# ── Geometry ────────────────────────────────────────────────────────────────
L    = 0.10      # rod length [m]
A_cs = 4e-6      # cross-section 2mm x 2mm [m^2]

# ── Material endpoints ───────────────────────────────────────────────────────
k_0   = 10.0     # thermal conductivity at x=0 (ceramic end) [W/m/K]
k_L   = 50.0     # thermal conductivity at x=L (metal end)   [W/m/K]

rho_e_0 = 1e-3   # electrical resistivity at x=0 [Ohm*m]
rho_e_L = 1e-5   # electrical resistivity at x=L [Ohm*m]

rho_cp_0 = 3.8e6  # volumetric heat capacity at x=0 [J/m^3/K]
rho_cp_L = 4.0e6  # volumetric heat capacity at x=L [J/m^3/K]

# ── Operating conditions ─────────────────────────────────────────────────────
I_current = 0.20   # electric current [A]
T1 = 25.0          # left  BC [C]
T2 = 25.0          # right BC [C]

# ── Material profile functions ───────────────────────────────────────────────
def k_func(x):
    """Thermal conductivity: Voigt (linear) mixing rule [W/m/K]"""
    return k_0 + (k_L - k_0) * x / L

def rho_e_func(x):
    """Electrical resistivity: power-law mixing rule [Ohm*m]
    rho_e(x) = rho_e_0 * (rho_e_L/rho_e_0)^(x/L)
    Follows a geometric/logarithmic interpolation — standard for
    electrically heterogeneous composites (percolation regime).
    Completely different functional form from k(x). No algebraic relation.
    """
    return rho_e_0 * (rho_e_L / rho_e_0) ** (x / L)

def rho_cp_func(x):
    """Volumetric heat capacity: linear mixing rule [J/m^3/K]"""
    return rho_cp_0 + (rho_cp_L - rho_cp_0) * x / L

def g_func(x):
    """Volumetric heat generation [W/m^3]"""
    return I_current**2 * rho_e_func(x) / A_cs**2

def T_init(x):
    """Initial condition: flat at T1 (since T1=T2=25C)"""
    return np.full_like(np.asarray(x, dtype=float), T1)

# ── Crank-Nicolson solver with variable k(x) ────────────────────────────────
def crank_nicolson(Nx=101, dt=5.0, t_end=12000.0):
    """
    Variable-k CN solver for the FGM rod.

    Spatial operator:  d/dx[k(x) dT/dx]
    Discretised using harmonic-mean interface conductivities:
        k_{i+1/2} = 2*k_i*k_{i+1} / (k_i + k_{i+1})
    This satisfies flux continuity at cell interfaces exactly.

    Returns:
        x : (Nx,)     spatial grid [m]
        t : (Nt,)     time grid    [s]
        T : (Nt, Nx)  temperature  [C]
    """
    x  = np.linspace(0, L, Nx)
    dx = x[1] - x[0]
    Nt = int(round(t_end / dt)) + 1
    t  = np.linspace(0, t_end, Nt)
    Ni = Nx - 2

    # material properties at nodes
    k_n    = k_func(x)
    rcp_n  = rho_cp_func(x)
    g_n    = g_func(x)

    # harmonic-mean interface conductivities
    k_half  = 2.0 * k_n[:-1] * k_n[1:] / (k_n[:-1] + k_n[1:])
    k_left  = k_half[:-1]    # k_{i-1/2},  shape (Ni,)
    k_right = k_half[1:]     # k_{i+1/2},  shape (Ni,)

    rcp_i = rcp_n[1:-1]      # rho*cp at interior nodes
    g_i   = g_n[1:-1]        # heat gen at interior nodes

    # CN coefficients
    al = k_left  / (rcp_i * dx**2)   # lower influence
    be = k_right / (rcp_i * dx**2)   # upper influence
    s  = g_i     /  rcp_i            # source in K/s

    # LHS matrix  A:  (1 + dt/2*(al+be)) diagonal, -dt/2*al sub, -dt/2*be super
    main_l = 1.0 + 0.5 * dt * (al + be)
    low_l  = -0.5 * dt * al[1:]
    up_l   = -0.5 * dt * be[:-1]
    A_lhs  = sparse.diags([low_l, main_l, up_l], [-1, 0, 1], format="csc")

    # RHS matrix B:  (1 - dt/2*(al+be)) diagonal, +dt/2*al sub, +dt/2*be super
    main_r = 1.0 - 0.5 * dt * (al + be)
    low_r  =  0.5 * dt * al[1:]
    up_r   =  0.5 * dt * be[:-1]
    A_rhs  = sparse.diags([low_r, main_r, up_r], [-1, 0, 1], format="csc")

    T = np.zeros((Nt, Nx))
    T[0, :]  = T_init(x)
    T[:, 0]  = T1
    T[:, -1] = T2

    for n in range(Nt - 1):
        b = A_rhs.dot(T[n, 1:-1]) + dt * s
        b[0]  += 0.5 * dt * al[0]  * T1 * 2
        b[-1] += 0.5 * dt * be[-1] * T2 * 2
        T[n + 1, 1:-1] = spsolve(A_lhs, b)

    return x, t, T

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.integrate import cumulative_trapezoid

    print("Running CN solver (Nx=201, dt=5s, t_end=12000s) ...")
    x, t, T = crank_nicolson(Nx=201, dt=5.0, t_end=12000.0)

    # ── Calculate Voltage Profile V(x) ───────────────────────────────────────
    # dV/dx = - I * rho_e(x) / A_cs
    E_field = I_current * rho_e_func(x) / A_cs
    
    # Integrate to find the voltage drop from x=0
    V_drop = cumulative_trapezoid(E_field, x, initial=0)
    
    # Ground the right side (V(L) = 0), making the left side the max voltage
    V_total = V_drop[-1]
    V_x = V_total - V_drop

    print(f"Total Voltage Drop across rod: {V_total:.3f} V")
    print(f"Max Heat Generation (x=0): {g_func(0)/1e3:.2f} kW/m^3")

    # ── Exporting Multi-Physics Sensor Data ─────────────────────────────────
    # To mimic real-world data, we won't give the PINN every single mesh point.
    # We will "sample" sensors at 11 spatial points and a few time snapshots.
    sensor_x_indices = np.linspace(0, len(x)-1, 11).astype(int)
    time_snapshots   = [0, 500, 1000, 3000, 6000, 12000]

    data_records = []
    for ts in time_snapshots:
        # Find the closest time index in our numerical simulation
        t_idx = np.argmin(np.abs(t - ts))
        
        for x_idx in sensor_x_indices:
            data_records.append({
                "t_s": t[t_idx],
                "x_m": x[x_idx],
                "x_over_L": x[x_idx] / L,
                "T_C": T[t_idx, x_idx],
                "V_volts": V_x[x_idx]  # Voltage doesn't change with time here
            })

    df_sensors = pd.DataFrame(data_records)
    csv_filename = "fgm_multiphysics_sensors.csv"
    df_sensors.to_csv(csv_filename, index=False)
    print(f"Saved {len(df_sensors)} coupled electro-thermal sensor points to {csv_filename}")

    # ── Quick Verification Plot ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot 1: Temperature Data
    ax = axes[0]
    for ts in time_snapshots:
        subset = df_sensors[df_sensors["t_s"] == ts]
        ax.plot(subset["x_over_L"], subset["T_C"], marker='o', label=f"t={ts}s")
    ax.set_xlabel("x / L")
    ax.set_ylabel("Temperature [°C]")
    ax.set_title("Generated Temperature Sensor Data")
    ax.legend()

    # Plot 2: Voltage Data
    ax = axes[1]
    ax.plot(x / L, V_x, 'k-', lw=2, label="True V(x)")
    subset = df_sensors[df_sensors["t_s"] == 12000] # V is same for all t
    ax.plot(subset["x_over_L"], subset["V_volts"], 'ro', markersize=6, label="Sensor Placements")
    ax.set_xlabel("x / L")
    ax.set_ylabel("Voltage [V]")
    ax.set_title("Generated Voltage Sensor Data")
    ax.legend()

    plt.tight_layout()
    plt.savefig("multiphysics_data_verification.png", dpi=140)
    print("Verification plot saved to multiphysics_data_verification.png")