"""3D Vascular Mesh and Boundary Processing Tools for Cardiovascular Hemodynamics.

Provides robust utilities to:
1. Load vascular surface (.vtp, .stl) and volume (.vtu) meshes using PyVista and VTK.
2. Extract and classify boundary surfaces: Inlet cap (Gamma_in), Outlet cap(s) (Gamma_out),
   and vessel Wall (Gamma_wall) using either SimVascular face IDs or algorithmic cap detection.
3. Normalize coordinates into a canonical [-1, 1] bounding box for stable PINN optimization.
4. Sample interior space-time collocation points (x, y, z, t) and boundary points with normals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pyvista as pv
import torch


@dataclass
class NormalizationParams:
    """Affine coordinate normalization parameters mapping physical space to [-1, 1].

    Formula:
        x_norm = (x - center) / scale
        x_orig = x_norm * scale + center
    """

    center: np.ndarray      # Shape (3,) physical centroid
    scale: float           # Scalar bounding radius or half-extent
    spatial_bounds: np.ndarray  # Shape (6,): [xmin, xmax, ymin, ymax, zmin, zmax]

    def transform(self, points: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Maps physical coordinates to normalized [-1, 1] domain."""
        if isinstance(points, torch.Tensor):
            center_t = torch.as_tensor(self.center, dtype=points.dtype, device=points.device)
            scale_t = float(self.scale)
            return (points - center_t) / scale_t
        return (points - self.center) / self.scale

    def inverse_transform(self, points: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Restores physical coordinates from normalized [-1, 1] domain."""
        if isinstance(points, torch.Tensor):
            center_t = torch.as_tensor(self.center, dtype=points.dtype, device=points.device)
            scale_t = float(self.scale)
            return points * scale_t + center_t
        return points * self.scale + self.center


@dataclass
class BoundarySurfaces:
    """Classified vascular boundaries with coordinates, cell connectivity, and outward unit normals."""

    inlet_mesh: pv.PolyData
    outlet_meshes: List[pv.PolyData]
    wall_mesh: pv.PolyData
    all_surface_mesh: pv.PolyData

    @property
    def num_outlets(self) -> int:
        return len(self.outlet_meshes)

    def summary(self) -> Dict[str, int]:
        return {
            "inlet_points": self.inlet_mesh.n_points,
            "num_outlets": self.num_outlets,
            "total_outlet_points": sum(m.n_points for m in self.outlet_meshes),
            "wall_points": self.wall_mesh.n_points,
            "total_surface_points": self.all_surface_mesh.n_points,
        }


class VascularMeshProcessor:
    """Loads, inspects, segments, and normalizes 3D patient-specific vascular meshes."""

    def __init__(self, filepath_or_mesh: Union[str, pv.PolyData, pv.UnstructuredGrid]):
        if isinstance(filepath_or_mesh, str):
            self.filepath = filepath_or_mesh
            self.mesh = pv.read(filepath_or_mesh)
        else:
            self.filepath = None
            self.mesh = filepath_or_mesh

        # If volumetric unstructured grid (.vtu), extract external surface
        if isinstance(self.mesh, pv.UnstructuredGrid):
            self.surface_mesh = self.mesh.extract_surface()
            self.volume_mesh = self.mesh
        else:
            self.surface_mesh = self.mesh
            self.volume_mesh = None

        self.normalization_params = self._compute_normalization_params()

    def _compute_normalization_params(self) -> NormalizationParams:
        """Computes isotropic scaling to map the geometry comfortably within [-1, 1]."""
        bounds = np.array(self.surface_mesh.bounds)  # [xmin, xmax, ymin, ymax, zmin, zmax]
        center = np.array([
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[4] + bounds[5]),
        ])
        extents = np.array([
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4],
        ])
        # Use half of the maximum bounding box dimension as scale
        scale = float(0.5 * np.max(extents))
        if scale < 1e-12:
            scale = 1.0

        return NormalizationParams(
            center=center,
            scale=scale,
            spatial_bounds=bounds,
        )

    def extract_boundaries_by_face_id(
        self,
        face_array_name: str = "ModelFaceID",
        inlet_id: int = 1,
        wall_id: int = 2,
        outlet_ids: Optional[List[int]] = None,
    ) -> BoundarySurfaces:
        """Extracts boundary surfaces using pre-tagged SimVascular face IDs."""
        if face_array_name not in self.surface_mesh.cell_data:
            raise KeyError(
                f"Array '{face_array_name}' not found in cell_data. "
                f"Available arrays: {list(self.surface_mesh.cell_data.keys())}"
            )

        cell_face_ids = self.surface_mesh.cell_data[face_array_name]
        unique_ids = np.unique(cell_face_ids)

        if outlet_ids is None:
            outlet_ids = [int(fid) for fid in unique_ids if fid not in (inlet_id, wall_id)]

        inlet_mesh = self.surface_mesh.extract_cells(cell_face_ids == inlet_id).extract_surface()
        wall_mesh = self.surface_mesh.extract_cells(cell_face_ids == wall_id).extract_surface()

        outlet_meshes = []
        for out_id in outlet_ids:
            out_m = self.surface_mesh.extract_cells(cell_face_ids == out_id).extract_surface()
            outlet_meshes.append(out_m)

        # Compute point normals for each surface
        inlet_mesh.compute_normals(inplace=True, point_normals=True, cell_normals=False)
        wall_mesh.compute_normals(inplace=True, point_normals=True, cell_normals=False)
        for om in outlet_meshes:
            om.compute_normals(inplace=True, point_normals=True, cell_normals=False)

        return BoundarySurfaces(
            inlet_mesh=inlet_mesh,
            outlet_meshes=outlet_meshes,
            wall_mesh=wall_mesh,
            all_surface_mesh=self.surface_mesh,
        )

    def extract_boundaries_geometrically(
        self,
        inlet_center: Optional[Tuple[float, float, float]] = None,
        feature_angle: float = 45.0,
    ) -> BoundarySurfaces:
        """Extracts planar boundary caps algorithmically using feature edge detection.

        Useful when CAD/STL meshes lack explicit face ID tags.
        Identifies flat boundary caps (inlets and outlets) by feature edge angle splitting.
        """
        # Split surface along sharp boundary feature edges (cap rims)
        clean_mesh = self.surface_mesh.clean()
        edges = clean_mesh.extract_feature_edges(
            feature_angle=feature_angle,
            boundary_edges=True,
            non_manifold_edges=False,
            feature_edges=True,
            manifold_edges=False,
        )

        # Split disconnected boundary surfaces
        split_surfaces = clean_mesh.split_bodies()

        if len(split_surfaces) < 2:
            # Fallback: estimate boundaries based on longitudinal Z extents
            pts = clean_mesh.points
            z = pts[:, 2]
            z_min, z_max = z.min(), z.max()
            dz = z_max - z_min

            inlet_mask = z <= (z_min + 0.05 * dz)
            outlet_mask = z >= (z_max - 0.05 * dz)
            wall_mask = (~inlet_mask) & (~outlet_mask)

            inlet_mesh = clean_mesh.extract_points(inlet_mask).extract_surface()
            outlet_mesh = clean_mesh.extract_points(outlet_mask).extract_surface()
            wall_mesh = clean_mesh.extract_points(wall_mask).extract_surface()
            outlet_meshes = [outlet_mesh]
        else:
            # The largest surface component by area is the vessel wall
            areas = [s.area for s in split_surfaces]
            wall_idx = int(np.argmax(areas))
            wall_mesh = split_surfaces[wall_idx]

            cap_meshes = [s for i, s in enumerate(split_surfaces) if i != wall_idx]

            # Classify caps into inlet and outlets based on proximity to inlet_center or z_min
            if inlet_center is not None:
                inlet_c = np.array(inlet_center)
                dists = [np.linalg.norm(np.mean(c.points, axis=0) - inlet_c) for c in cap_meshes]
                inlet_idx = int(np.argmin(dists))
            else:
                # Default: lowest Z centroid is the inlet
                z_centers = [np.mean(c.points[:, 2]) for c in cap_meshes]
                inlet_idx = int(np.argmin(z_centers))

            inlet_mesh = cap_meshes[inlet_idx]
            outlet_meshes = [c for i, c in enumerate(cap_meshes) if i != inlet_idx]

        return BoundarySurfaces(
            inlet_mesh=inlet_mesh,
            outlet_meshes=outlet_meshes,
            wall_mesh=wall_mesh,
            all_surface_mesh=clean_mesh,
        )

    def sample_interior_points(
        self,
        num_points: int = 4096,
        normalize: bool = True,
        oversample_ratio: int = 4,
    ) -> np.ndarray:
        """Samples uniform spatial coordinates (x, y, z) strictly inside the closed vessel lumen.

        Uses rejection sampling against the closed surface mesh.

        Args:
            num_points: Desired number of internal points.
            normalize: If True, maps points into [-1, 1] normalized space.
            oversample_ratio: Multiplier for bounding box candidate generation.

        Returns:
            points: Array of shape (num_points, 3).
        """
        bounds = self.surface_mesh.bounds
        x_min, x_max = bounds[0], bounds[1]
        y_min, y_max = bounds[2], bounds[3]
        z_min, z_max = bounds[4], bounds[5]

        accepted = []
        batch_size = num_points * oversample_ratio

        while len(accepted) < num_points:
            cand_x = np.random.uniform(x_min, x_max, size=(batch_size, 1))
            cand_y = np.random.uniform(y_min, y_max, size=(batch_size, 1))
            cand_z = np.random.uniform(z_min, z_max, size=(batch_size, 1))
            candidates = np.hstack([cand_x, cand_y, cand_z])

            pv_cloud = pv.PolyData(candidates)
            selection = pv_cloud.select_interior_points(self.surface_mesh, check_surface=False)
            inside_mask = selection["selected_points"].astype(bool)

            valid = candidates[inside_mask]
            if len(valid) > 0:
                accepted.append(valid)
            if sum(len(a) for a in accepted) >= num_points:
                break

        pts_all = np.vstack(accepted)[:num_points]

        if normalize:
            return self.normalization_params.transform(pts_all)
        return pts_all

    def sample_boundary_points(
        self,
        surface_mesh: pv.PolyData,
        num_points: int = 1024,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Samples points on a boundary surface along with their outward unit normal vectors.

        Returns:
            points: Coordinates of shape (num_points, 3).
            normals: Unit outward normal vectors of shape (num_points, 3).
        """
        # Ensure surface has point normals
        if "Normals" not in surface_mesh.point_data:
            surface_mesh = surface_mesh.compute_normals(point_normals=True, cell_normals=False)

        pts = surface_mesh.points
        normals = surface_mesh.point_data["Normals"]

        # Random sample with replacement if surface has fewer vertices
        replace = len(pts) < num_points
        indices = np.random.choice(len(pts), size=num_points, replace=replace)

        sampled_pts = pts[indices]
        sampled_normals = normals[indices]

        # Unit normal vectors remain unchanged under isotropic translation and scaling
        if normalize:
            sampled_pts = self.normalization_params.transform(sampled_pts)

        return sampled_pts, sampled_normals
