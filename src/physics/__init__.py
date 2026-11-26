"""Physics engine for 4D cardiovascular hemodynamics."""

from src.physics.non_dimensional import (
    DimensionalScales,
    NonDimensionalScaler,
)
from src.physics.rheology import (
    BloodRheology,
    NewtonianRheology,
    CarreauYasudaRheology,
    compute_shear_rate,
)
from src.physics.time_embedding import CircularFourierTimeEmbedding
from src.physics.navier_stokes import (
    NavierStokesResiduals,
    compute_navier_stokes_residuals,
)
from src.physics.energy_flux import (
    compute_total_energy_head,
    compute_viscous_dissipation_rate,
    compute_boundary_energy_flux,
)

__all__ = [
    "DimensionalScales",
    "NonDimensionalScaler",
    "BloodRheology",
    "NewtonianRheology",
    "CarreauYasudaRheology",
    "compute_shear_rate",
    "CircularFourierTimeEmbedding",
    "NavierStokesResiduals",
    "compute_navier_stokes_residuals",
    "compute_total_energy_head",
    "compute_viscous_dissipation_rate",
    "compute_boundary_energy_flux",
]
