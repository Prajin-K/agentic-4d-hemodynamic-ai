"""Blood rheology models: Newtonian and Carreau-Yasuda shear-thinning.

In large arteries at high shear rates (gamma_dot > 100 s^-1), blood acts as a Newtonian fluid
(mu ~ 0.0035 Pa*s). However, in post-stenotic recirculations, aneurysm sacs, and near-wall
stagnation regions (gamma_dot < 50 s^-1), red blood cell rouleaux formation elevates viscosity
up to an order of magnitude higher. The Carreau-Yasuda model captures this non-Newtonian behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from abc import ABC, abstractmethod
import torch


class BloodRheology(ABC):
    """Abstract base class for blood rheology models."""

    @abstractmethod
    def dynamic_viscosity(self, gamma_dot: torch.Tensor) -> torch.Tensor:
        """Compute dynamic viscosity mu [Pa*s] given shear rate gamma_dot [s^-1]."""
        pass

    @abstractmethod
    def kinematic_viscosity(self, gamma_dot: torch.Tensor, rho: float = 1060.0) -> torch.Tensor:
        """Compute kinematic viscosity nu = mu / rho [m^2/s]."""
        pass


@dataclass
class NewtonianRheology(BloodRheology):
    """Standard Newtonian fluid model with constant dynamic viscosity.

    Attributes:
        mu0: Dynamic viscosity in Pa*s (default 0.0035 Pa*s = 3.5 cP).
    """

    mu0: float = 0.0035

    def dynamic_viscosity(self, gamma_dot: torch.Tensor) -> torch.Tensor:
        """Returns constant dynamic viscosity tensor matching the input shape."""
        return torch.full_like(gamma_dot, fill_value=self.mu0)

    def kinematic_viscosity(self, gamma_dot: torch.Tensor, rho: float = 1060.0) -> torch.Tensor:
        return torch.full_like(gamma_dot, fill_value=self.mu0 / rho)


@dataclass
class CarreauYasudaRheology(BloodRheology):
    """Carreau-Yasuda generalized non-Newtonian shear-thinning model.

    Constitutive equation:
        mu(gamma_dot) = mu_inf + (mu_0 - mu_inf) * [1 + (lambda * gamma_dot)^a]^((n - 1) / a)

    Default parameters (Cho & Kensey, 1991):
        - mu_0: Zero-shear dynamic viscosity = 0.0560 Pa*s (56.0 cP)
        - mu_inf: Infinite-shear dynamic viscosity = 0.00345 Pa*s (3.45 cP)
        - lambda_time: Relaxation time constant = 3.313 s
        - a: Yasuda parameter transition sharpness = 2.0
        - n: Power-law index = 0.3568 (< 1 indicates shear-thinning)
    """

    mu0: float = 0.0560
    mu_inf: float = 0.00345
    lambda_time: float = 3.313
    a: float = 2.0
    n: float = 0.3568
    eps: float = 1e-8  # Numerical stabilizer to prevent NaN derivatives at zero shear

    def dynamic_viscosity(self, gamma_dot: torch.Tensor) -> torch.Tensor:
        """Compute non-Newtonian dynamic viscosity for a tensor of shear rates."""
        # Ensure non-negative shear rate with epsilon guard for stable backpropagation
        g = torch.clamp(gamma_dot, min=0.0)
        inner = 1.0 + torch.pow(self.lambda_time * g + self.eps, self.a)
        exponent = (self.n - 1.0) / self.a
        mu = self.mu_inf + (self.mu0 - self.mu_inf) * torch.pow(inner, exponent)
        return mu

    def kinematic_viscosity(self, gamma_dot: torch.Tensor, rho: float = 1060.0) -> torch.Tensor:
        return self.dynamic_viscosity(gamma_dot) / rho


def compute_shear_rate(
    u_x: torch.Tensor, u_y: torch.Tensor, u_z: torch.Tensor,
    v_x: torch.Tensor, v_y: torch.Tensor, v_z: torch.Tensor,
    w_x: torch.Tensor, w_y: torch.Tensor, w_z: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Computes the scalar shear rate gamma_dot = sqrt(2 * D : D) from spatial velocity derivatives.

    D_ij = 0.5 * (du_i/dx_j + du_j/dx_i)

    Args:
        Spatial gradients du/dx, du/dy, du/dz, dv/dx, etc.
        eps: Small stabilizer to avoid division by zero in square root gradient.

    Returns:
        gamma_dot: Equivalent shear rate magnitude [s^-1].
    """
    # Rate of deformation tensor components
    d11 = u_x
    d22 = v_y
    d33 = w_z
    d12 = 0.5 * (u_y + v_x)
    d13 = 0.5 * (u_z + w_x)
    d23 = 0.5 * (v_z + w_y)

    # 2 * D : D = 2 * (D11^2 + D22^2 + D33^2 + 2*D12^2 + 2*D13^2 + 2*D23^2)
    two_d_colon_d = 2.0 * (
        d11 ** 2 + d22 ** 2 + d33 ** 2 +
        2.0 * (d12 ** 2 + d13 ** 2 + d23 ** 2)
    )

    gamma_dot = torch.sqrt(two_d_colon_d + eps)
    return gamma_dot
