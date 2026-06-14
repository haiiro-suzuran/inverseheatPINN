import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.manual_seed(42)

# ── 1. Physical Constants & True Targets ─────────────────────────────────────
L = 0.10; A_cs = 4e-6; I_cur = 0.20
T1 = 25.0; T2 = 25.0
rho_cp_0 = 3.8e6; rho_cp_L = 4.0e6

# The answers we want the PINN to discover:
k_0_true = 10.0;   k_L_true = 50.0      
rho_e_0_true = 1e-3; rho_e_L_true = 1e-5

T_MID = 39.0; T_SCALE = 15.0    
def norm_x(x): return x / L
def norm_t(t, t_ref): return t / t_ref
def norm_T(T): return (T - T_MID) / T_SCALE
def rho_cp(x_n): return rho_cp_0 + (rho_cp_L - rho_cp_0) * x_n   

# ── 2. Architectures ─────────────────────────────────────────────────────────
class TNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    def forward(self, x_n, t_n): return self.net(torch.cat([x_n, t_n], dim=1))

class VNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    def forward(self, x_n): return self.net(x_n)

class FGMParamNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Terrible initial guesses (we want to see them move!)
        self.k_0 = nn.Parameter(torch.tensor([20.0])) 
        self.k_L = nn.Parameter(torch.tensor([20.0])) 
        self.rho_0_scaled = nn.Parameter(torch.tensor([3.0])) 
        self.rho_L_scaled = nn.Parameter(torch.tensor([3.0])) 

    def forward_k(self, x_n):
        return torch.abs(self.k_0) + (torch.abs(self.k_L) - torch.abs(self.k_0)) * x_n

    def forward_rho(self, x_n):
        r_0 = torch.abs(self.rho_0_scaled) * 1e-3
        r_L = torch.abs(self.rho_L_scaled) * 1e-5
        return r_0 * (r_L / r_0) ** x_n

# ── 3. Physics Equations ─────────────────────────────────────────────────────
def pde_electrical(V_net, param_net, x_phys):
    x_n = norm_x(x_phys).requires_grad_(True)
    V_val = V_net(x_n)
    dV_dx = torch.autograd.grad(V_val, x_n, torch.ones_like(V_val), create_graph=True)[0] / L
    return dV_dx + (I_cur / A_cs) * param_net.forward_rho(x_n)

def pde_thermal(T_net, param_net, x_phys, t_phys, t_ref):
    x_n = norm_x(x_phys).requires_grad_(True)
    t_n = norm_t(t_phys, t_ref).requires_grad_(True)
    T_n = T_net(x_n, t_n)              

    dT_dt = torch.autograd.grad(T_n, t_n, torch.ones_like(T_n), create_graph=True)[0] * (T_SCALE / t_ref)   
    dT_dx = torch.autograd.grad(T_n, x_n, torch.ones_like(T_n), create_graph=True)[0] * (T_SCALE / L)        
    d2T_dx2 = torch.autograd.grad(dT_dx, x_n, torch.ones_like(dT_dx), create_graph=True)[0] / L

    k_val = param_net.forward_k(x_n)            
    rho_e = param_net.forward_rho(x_n)
    dk_dx = (torch.abs(param_net.k_L) - torch.abs(param_net.k_0)) / L 
    
    g_val = I_cur**2 * rho_e / A_cs**2
    return rho_cp(x_n.detach()) * dT_dt - k_val * d2T_dx2 - dk_dx * dT_dx - g_val

# ── 4. The Master Training Loop ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load your Multi-Physics CSV
df = pd.read_csv("fgm_multiphysics_sensors.csv")
x_data = torch.tensor(df["x_m"].values, dtype=torch.float32).unsqueeze(1).to(device)
t_data = torch.tensor(df["t_s"].values, dtype=torch.float32).unsqueeze(1).to(device)
T_meas_n = norm_T(torch.tensor(df["T_C"].values, dtype=torch.float32).unsqueeze(1)).to(device)

df_v = df[df["t_s"] == df["t_s"].max()].drop_duplicates(subset=["x_m"])
x_v_data = torch.tensor(df_v["x_m"].values, dtype=torch.float32).unsqueeze(1).to(device)
V_meas = torch.tensor(df_v["V_volts"].values, dtype=torch.float32).unsqueeze(1).to(device)
t_ref = float(df["t_s"].max())

T_net = TNet().to(device)
V_net = VNet().to(device)
param_net = FGMParamNet().to(device)

# SPLIT OPTIMIZER: Give the physics parameters a 10x caffeine boost
optimizer = torch.optim.Adam([
    {'params': T_net.parameters(), 'lr': 0.001},
    {'params': V_net.parameters(), 'lr': 0.001},
    {'params': param_net.parameters(), 'lr': 0.01} # 10x faster!
])

# Initialize frozen
for p in param_net.parameters(): p.requires_grad = False

print("\n=== PHASE 1: Warming up Data Networks ===")
for epoch in range(1, 20001):
    optimizer.zero_grad()

    # --- CURRICULUM TRIGGERS ---
    if epoch == 5000:
        print("\n=== PHASE 2: Unfreezing Electrical Physics (ρ) ===")
        param_net.rho_0_scaled.requires_grad = True
        param_net.rho_L_scaled.requires_grad = True
        
    if epoch == 10000:
        print("\n=== PHASE 3: Unfreezing Thermal Physics (k) ===")
        param_net.k_0.requires_grad = True
        param_net.k_L.requires_grad = True

    # 1. Data Losses
    Ld_T = torch.mean((T_net(norm_x(x_data), norm_t(t_data, t_ref)) - T_meas_n)**2)
    Ld_V = torch.mean((V_net(norm_x(x_v_data)) - V_meas)**2)

    # 2. Physics Losses (with Dynamic Multipliers)
    x_col = (torch.rand(2000, 1) * L).to(device)
    t_col = (torch.rand(2000, 1) * t_ref).to(device)
    
    Lpde_V = torch.tensor(0.0, device=device)
    Lpde_T = torch.tensor(0.0, device=device)

    if epoch >= 5000:
        # Electrical PDE is active. Multiply by 100 to force exact resistance match.
        Lpde_V = 100.0 * torch.mean((pde_electrical(V_net, param_net, x_col) / 50.0)**2)
        
    if epoch >= 10000:
        # Thermal PDE is active. 
        Lpde_T = 10.0 * torch.mean((pde_thermal(T_net, param_net, x_col, t_col, t_ref) / 2.5e6)**2)

    Loss = Ld_T + Ld_V + Lpde_T + Lpde_V
    Loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        k0_v = abs(param_net.k_0.item())
        kL_v = abs(param_net.k_L.item())
        r0_v = abs(param_net.rho_0_scaled.item()) * 1e-3
        rL_v = abs(param_net.rho_L_scaled.item()) * 1e-5
        print(f"Ep {epoch:5d} | k:[{k0_v:.1f}, {kL_v:.1f}] | rho:[{r0_v:.2e}, {rL_v:.2e}]")

print("\n=== BOOM. FGM INVERSION COMPLETE. ===")