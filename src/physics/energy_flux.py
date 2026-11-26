"""Mechanical energy flux and viscous dissipation rate for hemodynamic efficiency.

Quantifies the rate of mechanical work done across vascular boundaries and the
irreversible viscous dissipation rate inside stenosis and aneurysm zones:
    H = p + 0.5 * rho * |u|^2  (Total energy head [Pa])
    E_dot_flux = integral_A H * (u . n) dA [Watts]
    Phi_viscous = 2 * mu * (D : D) = mu * gamma_dot^2 [Watts/m^3]
"""

from __future__ import annotations

import torch


def compute_total_energy_head(
    p: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    rho: float = 1060.0,
) -> torch.Tensor:
    """Computes total fluid mechanical energy head H = p + 0.5 * rho * |u|^2 [Pa].

    Args:
        p: Pressure tensor [B, 1] in Pascals.
        u, v, w: Velocity components [B, 1] in m/s.
        rho: Blood density in kg/m^3.

    Returns:
        H: Total mechanical energy head in Pascals (J/m^3).
    """
    kinetic_energy = 0.5 * rho * (u ** 2 + v ** 2 + w ** 2)
    return p + kinetic_energy


def compute_viscous_dissipation_rate(
    shear_rate: torch.Tensor,
    dynamic_viscosity: torch.Tensor,
) -> torch.Tensor:
    """Computes local viscous dissipation rate per unit volume Phi = mu * gamma_dot^2 [W/m^3].

    Args:
        shear_rate: Equivalent scalar shear rate [s^-1].
        dynamic_viscosity: Dynamic viscosity mu [Pa*s].

    Returns:
        Phi: Viscous dissipation rate density in Watts/m^3.
    """
    return dynamic_viscosity * (shear_rate ** 2)


def compute_boundary_energy_flux(
    p: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    normals: torch.Tensor,
    areas: torch.Tensor,
    rho: float = 1060.0,
) -> torch.Tensor:
    """Computes net mechanical energy flux through a cross-sectional boundary [Watts].

    Args:
        p: Pressure [B, 1] [Pa].
        u, v, w: Velocity components [B, 1] [m/s].
        normals: Unit outward normal vectors [B, 3].
        areas: Differential surface area weights [B, 1] [m^2].
        rho: Blood density [kg/m^3].

    Returns:
        Scalar total energy flux in Watts (positive for outflow, negative for inflow).
    """
    H = compute_total_energy_head(p, u, v, w, rho=rho)
    vel_dot_n = u * normals[:, 0:1] + v * normals[:, 1:2] + w * normals[:, 2:3]
    flux_elements = H * vel_dot_n * areas
    return torch.sum(flux_elements)
