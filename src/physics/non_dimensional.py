"""Non-dimensional scaling system for cardiovascular 4D hemodynamics.

Maps dimensional physical quantities (SI units) to normalized, dimensionless variables
suitable for stable Physics-Informed Neural Network (PINN) optimization, and maps
network predictions back to physical units for clinical interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union
import torch
import numpy as np


@dataclass
class DimensionalScales:
    """Characteristic dimensional scaling parameters for hemodynamics.

    Default values correspond to human thoracic aorta physiology:
        - L0: Characteristic diameter (m) ~ 0.02 m (20 mm)
        - U0: Characteristic mean velocity (m/s) ~ 0.8 m/s
        - rho0: Blood density (kg/m^3) ~ 1060 kg/m^3
        - mu0: Asymptotic high-shear dynamic viscosity (Pa*s) ~ 0.0035 Pa*s
        - T0: Characteristic temporal scale (s), defaults to L0 / U0
    """

    L0: float = 0.020        # 20 mm aorta inlet diameter
    U0: float = 0.800        # 0.8 m/s peak-systolic mean velocity
    rho0: float = 1060.0     # 1060 kg/m^3 blood density
    mu0: float = 0.0035      # 3.5 cP dynamic viscosity
    T_cardiac: float = 0.80  # 800 ms cardiac cycle duration (75 bpm)

    @property
    def T0(self) -> float:
        """Convective time scale L0 / U0 (seconds)."""
        return self.L0 / self.U0

    @property
    def P0(self) -> float:
        """Dynamic pressure scale rho0 * U0^2 (Pascals)."""
        return self.rho0 * (self.U0 ** 2)

    @property
    def reynolds_number(self) -> float:
        """Reynolds number Re = rho0 * U0 * L0 / mu0."""
        return (self.rho0 * self.U0 * self.L0) / self.mu0

    @property
    def strouhal_number(self) -> float:
        """Strouhal number St = L0 / (U0 * T_cardiac) = T0 / T_cardiac."""
        return self.L0 / (self.U0 * self.T_cardiac)

    @property
    def womersley_number(self) -> float:
        """Womersley parameter alpha = (L0 / 2) * sqrt(omega * rho0 / mu0)."""
        omega = 2.0 * np.pi / self.T_cardiac
        radius = self.L0 / 2.0
        return float(radius * np.sqrt(omega * self.rho0 / self.mu0))

    @classmethod
    def for_anatomy(cls, anatomy: str) -> "DimensionalScales":
        """Pre-configured scales tailored to target vascular territories.

        Args:
            anatomy: One of 'aorta', 'coronary', or 'pulmonary'.
        """
        anatomy_lower = anatomy.lower().strip()
        if anatomy_lower in ("aorta", "aortic"):
            return cls(
                L0=0.025,       # 25 mm ascending aorta
                U0=0.85,        # 0.85 m/s mean systolic velocity
                rho0=1060.0,
                mu0=0.0035,
                T_cardiac=0.85,
            )
        elif anatomy_lower in ("coronary", "coronaries", "lad"):
            return cls(
                L0=0.0035,      # 3.5 mm left anterior descending artery
                U0=0.30,        # 0.30 m/s coronary mean velocity
                rho0=1060.0,
                mu0=0.0035,
                T_cardiac=0.85,
            )
        elif anatomy_lower in ("pulmonary", "mpa"):
            return cls(
                L0=0.022,       # 22 mm main pulmonary artery
                U0=0.65,        # 0.65 m/s mean pulmonary flow
                rho0=1060.0,
                mu0=0.0035,
                T_cardiac=0.85,
            )
        else:
            raise ValueError(f"Unknown anatomy '{anatomy}'. Choose 'aorta', 'coronary', or 'pulmonary'.")


class NonDimensionalScaler:
    """Transforms dimensional space-time coordinates and flow variables to/from dimensionless space."""

    def __init__(self, scales: DimensionalScales | None = None):
        self.scales = scales if scales is not None else DimensionalScales()

    def to_dimensionless_coords(
        self,
        x: Union[torch.Tensor, np.ndarray],
        y: Union[torch.Tensor, np.ndarray],
        z: Union[torch.Tensor, np.ndarray],
        t: Union[torch.Tensor, np.ndarray],
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Scale spatial coordinates by L0 and time by T_cardiac."""
        x_dim = x / self.scales.L0
        y_dim = y / self.scales.L0
        z_dim = z / self.scales.L0
        t_dim = t / self.scales.T_cardiac
        return x_dim, y_dim, z_dim, t_dim

    def to_dimensional_coords(
        self,
        x_hat: Union[torch.Tensor, np.ndarray],
        y_hat: Union[torch.Tensor, np.ndarray],
        z_hat: Union[torch.Tensor, np.ndarray],
        t_hat: Union[torch.Tensor, np.ndarray],
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Restore physical SI coordinates from dimensionless coordinates."""
        x = x_hat * self.scales.L0
        y = y_hat * self.scales.L0
        z = z_hat * self.scales.L0
        t = t_hat * self.scales.T_cardiac
        return x, y, z, t

    def to_dimensionless_fields(
        self,
        u: Union[torch.Tensor, np.ndarray],
        v: Union[torch.Tensor, np.ndarray],
        w: Union[torch.Tensor, np.ndarray],
        p: Union[torch.Tensor, np.ndarray],
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Scale velocity components by U0 and pressure by rho0 * U0^2."""
        u_dim = u / self.scales.U0
        v_dim = v / self.scales.U0
        w_dim = w / self.scales.U0
        p_dim = p / self.scales.P0
        return u_dim, v_dim, w_dim, p_dim

    def to_dimensional_fields(
        self,
        u_hat: Union[torch.Tensor, np.ndarray],
        v_hat: Union[torch.Tensor, np.ndarray],
        w_hat: Union[torch.Tensor, np.ndarray],
        p_hat: Union[torch.Tensor, np.ndarray],
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Convert dimensionless velocity and pressure back to SI units (m/s, Pa)."""
        u = u_hat * self.scales.U0
        v = v_hat * self.scales.U0
        w = w_hat * self.scales.U0
        p = p_hat * self.scales.P0
        return u, v, w, p

    def pa_to_mmhg(self, p_pa: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Convert pressure from Pascals to clinical mmHg (1 mmHg = 133.322 Pa)."""
        return p_pa / 133.322387415

    def mmhg_to_pa(self, p_mmhg: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Convert clinical pressure from mmHg to Pascals."""
        return p_mmhg * 133.322387415
