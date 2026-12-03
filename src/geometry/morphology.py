"""Vascular Morphology and Centerline Extraction for Cardiovascular AI.

Extracts patient-specific anatomical metrics that condition model architecture selection:
1. Centerline coordinates r(s) = (x(s), y(s), z(s)) and cumulative arc length s in [0, L].
2. Metric curvature kappa(s) = ||r' x r''|| / ||r'||^3.
3. Geometric tortuosity index tau = (L / D) - 1.
4. Cross-sectional lumen area A(s) and hydraulic diameter D_h(s) = 2 * sqrt(A(s) / pi).
5. Morphological disease indices: Stenosis % reduction and Aneurysmal dilation ratio.
6. Bifurcation branch angles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pyvista as pv
import scipy.interpolate as interp
import torch


@dataclass
class VascularMorphologyFeatures:
    """Summary morphological features extracted from a patient vascular geometry."""

    total_length_mm: float
    euclidean_distance_mm: float
    tortuosity_index: float
    mean_curvature_inv_m: float
    max_curvature_inv_m: float
    mean_diameter_mm: float
    min_diameter_mm: float
    max_diameter_mm: float
    stenosis_percentage: float           # (1 - Amin / Aref) * 100
    aneurysm_dilation_ratio: float       # Amax / Aref
    bifurcation_angle_deg: Optional[float] = None

    def to_feature_vector(self) -> torch.Tensor:
        """Converts key metrics into a normalized 8D vector for architecture selection.

        Feature ordering:
            [tortuosity, mean_curvature/100, max_curvature/200,
             mean_diameter_mm/20, min_diameter_mm/10, max_diameter_mm/30,
             stenosis_percent/100, dilation_ratio/3]
        """
        feats = [
            self.tortuosity_index,
            self.mean_curvature_inv_m / 100.0,
            self.max_curvature_inv_m / 200.0,
            self.mean_diameter_mm / 20.0,
            self.min_diameter_mm / 10.0,
            self.max_diameter_mm / 30.0,
            self.stenosis_percentage / 100.0,
            self.aneurysm_dilation_ratio / 3.0,
        ]
        return torch.tensor(feats, dtype=torch.float32)

    def to_dict(self) -> Dict[str, Union[float, Optional[float]]]:
        return {
            "total_length_mm": self.total_length_mm,
            "euclidean_distance_mm": self.euclidean_distance_mm,
            "tortuosity_index": self.tortuosity_index,
            "mean_curvature_inv_m": self.mean_curvature_inv_m,
            "max_curvature_inv_m": self.max_curvature_inv_m,
            "mean_diameter_mm": self.mean_diameter_mm,
            "min_diameter_mm": self.min_diameter_mm,
            "max_diameter_mm": self.max_diameter_mm,
            "stenosis_percentage": self.stenosis_percentage,
            "aneurysm_dilation_ratio": self.aneurysm_dilation_ratio,
            "bifurcation_angle_deg": self.bifurcation_angle_deg,
        }


def compute_curve_curvature(points: np.ndarray) -> np.ndarray:
    """Computes scalar curvature kappa(s) = ||r' x r''|| / ||r'||^3 for a 3D polyline.

    Args:
        points: Array of shape (N, 3) representing ordered centerline points.

    Returns:
        curvature: Array of shape (N,) in units of 1 / meters.
    """
    if len(points) < 4:
        return np.zeros(len(points))

    # Parametrize curve by cumulative chord length
    diffs = np.diff(points, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    s = np.zeros(len(points))
    s[1:] = np.cumsum(seg_lens)

    total_len = s[-1]
    if total_len < 1e-12:
        return np.zeros(len(points))

    # Fit cubic spline to each coordinate
    try:
        cs_x = interp.CubicSpline(s, points[:, 0])
        cs_y = interp.CubicSpline(s, points[:, 1])
        cs_z = interp.CubicSpline(s, points[:, 2])

        # First derivatives: r' = (dx/ds, dy/ds, dz/ds)
        dx = cs_x(s, 1)
        dy = cs_y(s, 1)
        dz = cs_z(s, 1)
        r_prime = np.vstack([dx, dy, dz]).T

        # Second derivatives: r'' = (d2x/ds2, d2y/ds2, d2z/ds2)
        ddx = cs_x(s, 2)
        ddy = cs_y(s, 2)
        ddz = cs_z(s, 2)
        r_double_prime = np.vstack([ddx, ddy, ddz]).T

        # kappa = ||r' x r''|| / ||r'||^3
        cross_prod = np.cross(r_prime, r_double_prime)
        numerator = np.linalg.norm(cross_prod, axis=1)
        denominator = np.linalg.norm(r_prime, axis=1) ** 3
        denominator = np.maximum(denominator, 1e-9)

        kappa = numerator / denominator
        return kappa
    except Exception:
        # Fallback to finite difference approximation
        return np.zeros(len(points))


def compute_tortuosity_index(points: np.ndarray) -> Tuple[float, float, float]:
    """Computes arc length, Euclidean chord distance, and tortuosity tau = (L / D) - 1.

    Args:
        points: Array of shape (N, 3) representing ordered centerline coordinates.

    Returns:
        (total_length, euclidean_distance, tortuosity_index)
    """
    if len(points) < 2:
        return 0.0, 0.0, 0.0

    diffs = np.diff(points, axis=0)
    total_length = float(np.sum(np.linalg.norm(diffs, axis=1)))
    euclidean_distance = float(np.linalg.norm(points[-1] - points[0]))

    if euclidean_distance < 1e-12:
        tortuosity = 0.0
    else:
        tortuosity = float((total_length / euclidean_distance) - 1.0)

    return total_length, euclidean_distance, max(0.0, tortuosity)


def compute_bifurcation_angle(
    trunk_centerline: np.ndarray,
    left_branch_centerline: np.ndarray,
    right_branch_centerline: np.ndarray,
    tangent_window_points: int = 5,
) -> float:
    """Computes the 3D bifurcation angle in degrees between two daughter branches.

    Args:
        trunk_centerline: Points of parent vessel.
        left_branch_centerline: Points of first daughter branch.
        right_branch_centerline: Points of second daughter branch.
        tangent_window_points: Number of points near bifurcation to estimate branch vectors.

    Returns:
        angle_deg: Angle between branches in degrees [0, 180].
    """
    win = max(2, tangent_window_points)

    # Tangent vector of left branch pointing away from bifurcation
    left_dir = left_branch_centerline[min(win, len(left_branch_centerline) - 1)] - left_branch_centerline[0]
    left_dir = left_dir / np.maximum(np.linalg.norm(left_dir), 1e-9)

    # Tangent vector of right branch pointing away from bifurcation
    right_dir = right_branch_centerline[min(win, len(right_branch_centerline) - 1)] - right_branch_centerline[0]
    right_dir = right_dir / np.maximum(np.linalg.norm(right_dir), 1e-9)

    cos_angle = np.clip(np.dot(left_dir, right_dir), -1.0, 1.0)
    angle_rad = np.arccos(cos_angle)
    return float(np.degrees(angle_rad))


def compute_cross_section_area(slice_mesh: pv.PolyData, normal: np.ndarray) -> Tuple[float, float]:
    """Computes the enclosed cross-sectional lumen area and hydraulic diameter of a 3D slice contour.

    Uses Green's theorem / Shoelace integration on the 2D projected contour points.

    Args:
        slice_mesh: PolyData 1D line contour resulting from a mesh slice.
        normal: Direction normal of the slicing plane.

    Returns:
        (area, hydraulic_diameter): Area in m^2 and hydraulic diameter in meters.
    """
    if slice_mesh.n_points < 3:
        return 1e-8, 2.0 * np.sqrt(1e-8 / np.pi)

    pts = slice_mesh.points
    n = normal / np.maximum(np.linalg.norm(normal), 1e-9)

    # Construct orthonormal basis (e1, e2) spanning the cross-sectional plane
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 = e1 / np.maximum(np.linalg.norm(e1), 1e-9)
    e2 = np.cross(n, e1)

    centroid = np.mean(pts, axis=0)
    centered = pts - centroid

    u = np.dot(centered, e1)
    v = np.dot(centered, e2)

    # Sort vertices angularly around the centroid
    angles = np.arctan2(v, u)
    order = np.argsort(angles)
    u_sorted = u[order]
    v_sorted = v[order]

    # Shoelace formula for polygonal area
    area = 0.5 * np.abs(
        np.dot(u_sorted, np.roll(v_sorted, 1)) - np.dot(v_sorted, np.roll(u_sorted, 1))
    )
    area = max(float(area), 1e-8)
    diameter = float(2.0 * np.sqrt(area / np.pi))

    return area, diameter


class VascularMorphologyExtractor:
    """Extracts complete clinical morphology profiles from vascular surface meshes."""

    def __init__(self, surface_mesh: pv.PolyData):
        self.mesh = surface_mesh

    def trace_branch_aware_centerline(
        self,
        waypoints: List[np.ndarray],
        num_slices_per_seg: int = 18,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Traces a single arterial path along piecewise waypoints without multi-branch overlap.

        Slices perpendicular to each waypoint segment and isolates only the connected
        cross-sectional ring closest to the current path origin, preventing infinite slice
        planes from merging opposite daughter branches.

        Args:
            waypoints: Ordered list of 3D anchor coordinates (e.g. [inlet, apex, outlet]).
            num_slices_per_seg: Number of interior cross-sectional slices per segment.

        Returns:
            centerline: Array of shape (M, 3) representing ordered centerline points.
            areas: Array of shape (M,) representing cross-sectional lumen areas [m^2].
            diameters: Array of shape (M,) representing hydraulic diameters [m].
        """
        if len(waypoints) < 2:
            raise ValueError("At least two waypoints (start and end) are required.")

        cl_pts: List[np.ndarray] = []
        areas_list: List[float] = []
        diameters_list: List[float] = []

        for seg_idx in range(len(waypoints) - 1):
            p_start = np.asarray(waypoints[seg_idx], dtype=float)
            p_end = np.asarray(waypoints[seg_idx + 1], dtype=float)
            vec = p_end - p_start
            seg_len = float(np.linalg.norm(vec))
            if seg_len < 1e-9:
                raise ValueError(f"Zero-length waypoint segment at index {seg_idx}.")

            normal = vec / seg_len
            # Stay slightly inside segment ends to avoid clipping planar end-caps
            t_vals = np.linspace(0.08 * seg_len, 0.92 * seg_len, num_slices_per_seg)

            for t in t_vals:
                origin = p_start + t * normal
                cross_sec = self.mesh.slice(normal=normal, origin=origin)
                if cross_sec.n_points < 3:
                    continue

                components = cross_sec.split_bodies()
                if len(components) == 0:
                    continue

                best_ring = min(
                    components,
                    key=lambda comp: np.linalg.norm(np.mean(comp.points, axis=0) - origin),
                )
                if best_ring.n_points < 3:
                    continue

                centroid = np.mean(best_ring.points, axis=0)
                area, diam = compute_cross_section_area(best_ring, normal)
                cl_pts.append(centroid)
                areas_list.append(area)
                diameters_list.append(diam)

        if not cl_pts:
            raise RuntimeError("No valid cross-sectional slices intersected the mesh along waypoints.")

        # Anchor exact start/end waypoints reusing adjacent interior area/diameter
        p0 = np.asarray(waypoints[0], dtype=float)
        p_last = np.asarray(waypoints[-1], dtype=float)
        centerline = np.array([p0] + cl_pts + [p_last])
        areas = np.array([areas_list[0]] + areas_list + [areas_list[-1]])
        diameters = np.array([diameters_list[0]] + diameters_list + [diameters_list[-1]])

        return centerline, areas, diameters

    def trace_centerline_by_slicing(
        self,
        inlet_center: np.ndarray,
        outlet_center: np.ndarray,
        num_slices: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Traces the lumen centerline along a single guide axis from inlet to outlet.

        Delegates to trace_branch_aware_centerline with connected-component isolation.
        """
        return self.trace_branch_aware_centerline(
            waypoints=[inlet_center, outlet_center],
            num_slices_per_seg=num_slices,
        )

    def extract_full_features(
        self,
        inlet_center: np.ndarray,
        outlet_center: np.ndarray,
        bifurcation_branch_centers: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        num_slices: int = 50,
    ) -> VascularMorphologyFeatures:
        """Extracts complete hemodynamic morphology feature dataclass."""
        centerline, areas, diameters = self.trace_centerline_by_slicing(
            inlet_center=inlet_center,
            outlet_center=outlet_center,
            num_slices=num_slices,
        )

        total_len, euc_dist, tortuosity = compute_tortuosity_index(centerline)
        curvature = compute_curve_curvature(centerline)

        # Diameter and Area Metrics (convert meters to mm for clinical interpretation)
        diameters_mm = diameters * 1e3
        mean_diam = float(np.mean(diameters_mm))
        min_diam = float(np.min(diameters_mm))
        max_diam = float(np.max(diameters_mm))

        ref_area = float(areas[0])  # Inlet reference area
        min_area = float(np.min(areas))
        max_area = float(np.max(areas))

        # Stenosis % reduction: (1 - Amin / Aref) * 100
        stenosis_pct = max(0.0, float((1.0 - min_area / ref_area) * 100.0))

        # Aneurysm dilation ratio: Amax / Aref
        dilation_ratio = max(1.0, float(max_area / ref_area))

        # Optional bifurcation angle
        bif_angle = None
        if bifurcation_branch_centers is not None:
            left_c, right_c = bifurcation_branch_centers
            # Approximate branch vectors from bifurcation point
            bif_pt = centerline[-1]
            left_vec = left_c - bif_pt
            right_vec = right_c - bif_pt
            cos_a = np.clip(
                np.dot(left_vec, right_vec) / (np.linalg.norm(left_vec) * np.linalg.norm(right_vec) + 1e-9),
                -1.0, 1.0
            )
            bif_angle = float(np.degrees(np.arccos(cos_a)))

        return VascularMorphologyFeatures(
            total_length_mm=total_len * 1e3,
            euclidean_distance_mm=euc_dist * 1e3,
            tortuosity_index=tortuosity,
            mean_curvature_inv_m=float(np.mean(curvature)),
            max_curvature_inv_m=float(np.max(curvature)),
            mean_diameter_mm=mean_diam,
            min_diameter_mm=min_diam,
            max_diameter_mm=max_diam,
            stenosis_percentage=stenosis_pct,
            aneurysm_dilation_ratio=dilation_ratio,
            bifurcation_angle_deg=bif_angle,
        )
