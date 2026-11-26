"""Unsteady 4D Incompressible Navier-Stokes Equations for Cardiovascular Hemodynamics.

Solves the conservation of mass (continuity) and conservation of linear momentum:
    Continuity:
        nabla . u = du/dx + dv/dy + dw/dz = 0

    Momentum:
        rho * (du/dt + (u . nabla)u) = -nabla p + nabla . tau

Where:
    - u = (u, v, w) is the 3D velocity vector [m/s]
    - p is the scalar pressure field [Pa]
    - rho is the blood density [kg/m^3] (typically 1060 kg/m^3)
    - tau is the deviatoric stress tensor: tau_ij = 2 * mu(gamma_dot) * D_ij
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn

from src.physics.rheology import (
    BloodRheology,
    NewtonianRheology,
    CarreauYasudaRheology,
    compute_shear_rate,
)


@dataclass
class NavierStokesResiduals:
    """Container for computed Navier-Stokes residuals and diagnostic metrics."""

    continuity: torch.Tensor          # [B, 1] Mass conservation residual
    momentum_x: torch.Tensor          # [B, 1] X-momentum residual
    momentum_y: torch.Tensor          # [B, 1] Y-momentum residual
    momentum_z: torch.Tensor          # [B, 1] Z-momentum residual
    shear_rate: torch.Tensor          # [B, 1] Local shear rate magnitude [s^-1]
    viscosity: torch.Tensor           # [B, 1] Local dynamic viscosity [Pa*s]

    @property
    def momentum_vector(self) -> torch.Tensor:
        """Concatenated momentum residuals of shape [B, 3]."""
        return torch.cat([self.momentum_x, self.momentum_y, self.momentum_z], dim=-1)

    def total_loss(
        self,
        w_cont: float = 1.0,
        w_mom: float = 1.0,
    ) -> torch.Tensor:
        """Mean squared physics residual loss for PINN backpropagation."""
        l_cont = torch.mean(self.continuity ** 2)
        l_mom = torch.mean(
            self.momentum_x ** 2 + self.momentum_y ** 2 + self.momentum_z ** 2
        )
        return w_cont * l_cont + w_mom * l_mom

    def to_metrics_dict(self) -> Dict[str, float]:
        """Detach residuals and export scalar summary statistics for monitoring."""
        with torch.no_grad():
            cont_rmse = torch.sqrt(torch.mean(self.continuity ** 2)).item()
            mom_x_rmse = torch.sqrt(torch.mean(self.momentum_x ** 2)).item()
            mom_y_rmse = torch.sqrt(torch.mean(self.momentum_y ** 2)).item()
            mom_z_rmse = torch.sqrt(torch.mean(self.momentum_z ** 2)).item()
            total_mom_rmse = torch.sqrt(
                torch.mean(self.momentum_x ** 2 + self.momentum_y ** 2 + self.momentum_z ** 2)
            ).item()
            max_cont = torch.max(torch.abs(self.continuity)).item()
            max_mom = torch.max(
                torch.sqrt(self.momentum_x ** 2 + self.momentum_y ** 2 + self.momentum_z ** 2)
            ).item()
            mean_shear = torch.mean(self.shear_rate).item()
            mean_visc = torch.mean(self.viscosity).item()

        return {
            "res_continuity_rmse": cont_rmse,
            "res_continuity_max": max_cont,
            "res_momentum_x_rmse": mom_x_rmse,
            "res_momentum_y_rmse": mom_y_rmse,
            "res_momentum_z_rmse": mom_z_rmse,
            "res_momentum_total_rmse": total_mom_rmse,
            "res_momentum_max": max_mom,
            "mean_shear_rate": mean_shear,
            "mean_viscosity": mean_visc,
        }


def compute_navier_stokes_residuals(
    coords: torch.Tensor,
    fields: torch.Tensor,
    rho: float = 1060.0,
    rheology: Optional[BloodRheology] = None,
    create_graph: bool = True,
) -> NavierStokesResiduals:
    """Computes exact automatic differentiation residuals of the 4D Navier-Stokes equations.

    Args:
        coords: Tensor of space-time coordinates of shape [B, 4] with columns [x, y, z, t].
                Must have requires_grad=True.
        fields: Predicted fluid fields of shape [B, 4] with columns [u, v, w, p].
                - u, v, w: Velocity components [m/s]
                - p: Scalar pressure field [Pa]
        rho: Blood density in kg/m^3 (default: 1060.0).
        rheology: BloodRheology instance (defaults to Newtonian 3.5 cP if None).
        create_graph: Set True during model training for higher-order backpropagation,
                      or False during verification / testing to save memory.

    Returns:
        NavierStokesResiduals object containing individual and combined residuals.
    """
    if not coords.requires_grad:
        raise ValueError("coords tensor must have requires_grad=True to compute Navier-Stokes residuals.")

    if rheology is None:
        rheology = NewtonianRheology(mu0=0.0035)

    u = fields[:, 0:1]
    v = fields[:, 1:2]
    w = fields[:, 2:3]
    p = fields[:, 3:4]

    ones = torch.ones_like(u)

    # First derivatives with respect to coords = [x, y, z, t]
    # Note: create_graph=True is mandatory here so the computational graph for
    # second-order spatial derivatives (viscous diffusion) exists.
    grad_u = torch.autograd.grad(
        outputs=u,
        inputs=coords,
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )[0]
    u_x = grad_u[:, 0:1]
    u_y = grad_u[:, 1:2]
    u_z = grad_u[:, 2:3]
    u_t = grad_u[:, 3:4]

    grad_v = torch.autograd.grad(
        outputs=v,
        inputs=coords,
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )[0]
    v_x = grad_v[:, 0:1]
    v_y = grad_v[:, 1:2]
    v_z = grad_v[:, 2:3]
    v_t = grad_v[:, 3:4]

    grad_w = torch.autograd.grad(
        outputs=w,
        inputs=coords,
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )[0]
    w_x = grad_w[:, 0:1]
    w_y = grad_w[:, 1:2]
    w_z = grad_w[:, 2:3]
    w_t = grad_w[:, 3:4]

    grad_p = torch.autograd.grad(
        outputs=p,
        inputs=coords,
        grad_outputs=ones,
        create_graph=create_graph,
        retain_graph=True,
    )[0]
    p_x = grad_p[:, 0:1]
    p_y = grad_p[:, 1:2]
    p_z = grad_p[:, 2:3]

    # 1. Incompressible Continuity Residual: nabla . u = u_x + v_y + w_z
    res_continuity = u_x + v_y + w_z

    # 2. Convective acceleration terms: (u . nabla) u
    conv_u = u * u_x + v * u_y + w * u_z
    conv_v = u * v_x + v * v_y + w * v_z
    conv_w = u * w_x + v * w_y + w * w_z

    # 3. Viscous diffusion terms
    gamma_dot = compute_shear_rate(u_x, u_y, u_z, v_x, v_y, v_z, w_x, w_y, w_z)
    mu = rheology.dynamic_viscosity(gamma_dot)

    if isinstance(rheology, NewtonianRheology):
        # Constant viscosity: nabla . tau = mu * nabla^2 u
        grad_u_x = torch.autograd.grad(u_x, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_u_y = torch.autograd.grad(u_y, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_u_z = torch.autograd.grad(u_z, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        laplacian_u = grad_u_x[:, 0:1] + grad_u_y[:, 1:2] + grad_u_z[:, 2:3]

        grad_v_x = torch.autograd.grad(v_x, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_v_y = torch.autograd.grad(v_y, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_v_z = torch.autograd.grad(v_z, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        laplacian_v = grad_v_x[:, 0:1] + grad_v_y[:, 1:2] + grad_v_z[:, 2:3]

        grad_w_x = torch.autograd.grad(w_x, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_w_y = torch.autograd.grad(w_y, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_w_z = torch.autograd.grad(w_z, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        laplacian_w = grad_w_x[:, 0:1] + grad_w_y[:, 1:2] + grad_w_z[:, 2:3]

        diff_u = rheology.mu0 * laplacian_u
        diff_v = rheology.mu0 * laplacian_v
        diff_w = rheology.mu0 * laplacian_w
    else:
        # Non-Newtonian Carreau-Yasuda: tau_ij = 2 * mu * D_ij
        tau_11 = 2.0 * mu * u_x
        tau_22 = 2.0 * mu * v_y
        tau_33 = 2.0 * mu * w_z
        tau_12 = mu * (u_y + v_x)
        tau_13 = mu * (u_z + w_x)
        tau_23 = mu * (v_z + w_y)

        # Div tau_x = d(tau_11)/dx + d(tau_12)/dy + d(tau_13)/dz
        grad_tau_11 = torch.autograd.grad(tau_11, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_tau_12 = torch.autograd.grad(tau_12, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_tau_13 = torch.autograd.grad(tau_13, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        diff_u = grad_tau_11[:, 0:1] + grad_tau_12[:, 1:2] + grad_tau_13[:, 2:3]

        # Div tau_y = d(tau_12)/dx + d(tau_22)/dy + d(tau_23)/dz
        grad_tau_22 = torch.autograd.grad(tau_22, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        grad_tau_23 = torch.autograd.grad(tau_23, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        diff_v = grad_tau_12[:, 0:1] + grad_tau_22[:, 1:2] + grad_tau_23[:, 2:3]

        # Div tau_z = d(tau_13)/dx + d(tau_23)/dy + d(tau_33)/dz
        grad_tau_33 = torch.autograd.grad(tau_33, coords, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        diff_w = grad_tau_13[:, 0:1] + grad_tau_23[:, 1:2] + grad_tau_33[:, 2:3]

    # 4. Momentum Residuals: rho * (u_t + (u . nabla)u) + nabla p - diff
    res_mom_x = rho * (u_t + conv_u) + p_x - diff_u
    res_mom_y = rho * (v_t + conv_v) + p_y - diff_v
    res_mom_z = rho * (w_t + conv_w) + p_z - diff_w

    return NavierStokesResiduals(
        continuity=res_continuity,
        momentum_x=res_mom_x,
        momentum_y=res_mom_y,
        momentum_z=res_mom_z,
        shear_rate=gamma_dot,
        viscosity=mu,
    )
