#!/usr/bin/env python3
"""
GMM Comparison Analysis

This script compares point clouds reconstructed from two GMMs:
1. Reference GMM (ground truth)
2. Measured GMM (created during exploration)

Both GMMs are loaded from text files with the format:
mean: x y z
cov: c11 c12 c13
cov: c21 c22 c23
cov: c31 c32 c33

The script computes various metrics to evaluate the similarity between
the reconstructed point clouds.
"""

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import argparse
import os
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import copy

# Import SOGMM utilities
try:
    from sogmm_py.utils import calculate_depth_metrics, calculate_color_metrics, np_to_o3d
except ImportError:
    print("Warning: Could not import sogmm_py utilities. Some metrics may not be available.")
    calculate_depth_metrics = None
    calculate_color_metrics = None
    np_to_o3d = None


@dataclass
class GMMComponent:
    """Represents a single GMM component"""
    mean: np.ndarray  # (3,) or (4,) for xyz or xyzi
    covariance: np.ndarray  # (3,3) or (4,4)
    weight: float = 1.0


class GMMModel:
    """Represents a complete GMM model"""
    
    def __init__(self):
        self.components: List[GMMComponent] = []
        self.n_components = 0
        self.dimension = 3  # Default to 3D
    
    def add_component(self, mean: np.ndarray, covariance: np.ndarray, weight: float = 1.0):
        """Add a component to the GMM"""
        component = GMMComponent(mean=mean, covariance=covariance, weight=weight)
        self.components.append(component)
        self.n_components += 1
        self.dimension = len(mean)
    
    def normalize_weights(self):
        """Normalize component weights to sum to 1"""
        total_weight = sum(c.weight for c in self.components)
        if total_weight > 0:
            for component in self.components:
                component.weight /= total_weight
    
    def sample(self, n_samples: int) -> np.ndarray:
        """Sample points from the GMM"""
        if self.n_components == 0:
            raise ValueError("Cannot sample from empty GMM")
        
        # Determine number of samples per component
        weights = np.array([c.weight for c in self.components])
        n_per_component = np.random.multinomial(n_samples, weights)
        
        samples = []
        for i, component in enumerate(self.components):
            if n_per_component[i] > 0:
                # Sample from multivariate normal
                component_samples = np.random.multivariate_normal(
                    component.mean,
                    component.covariance,
                    size=n_per_component[i]
                )
                samples.append(component_samples)
        
        return np.vstack(samples)
    
    def get_means(self) -> np.ndarray:
        """Get all component means as an array"""
        return np.array([c.mean for c in self.components])
    
    def get_covariances(self) -> np.ndarray:
        """Get all component covariances as an array"""
        return np.array([c.covariance for c in self.components])
    
    def get_weights(self) -> np.ndarray:
        """Get all component weights as an array"""
        return np.array([c.weight for c in self.components])


def parse_gmm_from_file(filepath: str) -> GMMModel:
    """
    Parse GMM from text file with format:
    mean: x y z [intensity]
    cov: c11 c12 c13 [c14]
    cov: c21 c22 c23 [c24]
    cov: c31 c32 c33 [c34]
    [cov: c41 c42 c43 c44]
    
    Args:
        filepath: Path to the GMM text file
        
    Returns:
        GMMModel object
    """
    gmm = GMMModel()
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        if line.startswith('mean:'):
            # Parse mean
            mean_values = [float(x) for x in line.split()[1:]]
            mean = np.array(mean_values)
            dimension = len(mean)
            
            # Parse covariance matrix
            cov_rows = []
            for j in range(dimension):
                i += 1
                if i >= len(lines):
                    raise ValueError(f"Incomplete covariance matrix at line {i}")
                cov_line = lines[i].strip()
                if not cov_line.startswith('cov:'):
                    raise ValueError(f"Expected 'cov:' at line {i}, got: {cov_line}")
                cov_values = [float(x) for x in cov_line.split()[1:]]
                cov_rows.append(cov_values)
            
            covariance = np.array(cov_rows)
            
            # Add component (equal weights, will normalize later)
            gmm.add_component(mean, covariance, weight=1.0)
        
        i += 1
    
    # Normalize weights
    gmm.normalize_weights()
    
    print(f"Loaded GMM with {gmm.n_components} components (dimension: {gmm.dimension})")
    
    return gmm


class GMMComparator:
    """Compares two GMMs by sampling and computing metrics"""
    
    def __init__(self, reference_gmm: GMMModel, measured_gmm: GMMModel, 
                 align: bool = True, use_planes: bool = True):
        """
        Initialize comparator
        
        Args:
            reference_gmm: Ground truth GMM
            measured_gmm: GMM to evaluate
            align: Whether to align the GMMs before comparison
            use_planes: Whether to use plane-based alignment (walls) for initial alignment
        """
        self.reference_gmm = reference_gmm
        self.measured_gmm = measured_gmm
        self.align = align
        self.use_planes = use_planes
        
        if reference_gmm.dimension != measured_gmm.dimension:
            raise ValueError(
                f"GMM dimensions don't match: reference={reference_gmm.dimension}, "
                f"measured={measured_gmm.dimension}"
            )
        
        self.dimension = reference_gmm.dimension
        self.results = {}
        self.alignment_transform = None
        self.measured_gmm_aligned = None
    
    def compare(self, n_samples: int = 100000) -> Dict:
        """
        Compare the two GMMs
        
        Args:
            n_samples: Number of points to sample from each GMM
            
        Returns:
            Dictionary of comparison metrics
        """
        print(f"\nComparing GMMs by sampling {n_samples} points...")
        
        # Sample from both GMMs
        ref_samples = self.reference_gmm.sample(n_samples)
        meas_samples = self.measured_gmm.sample(n_samples)
        
        # Align the measured GMM to reference if requested
        if self.align:
            print("  Aligning measured GMM to reference...")
            meas_samples, transform = self._align_point_clouds(
                ref_samples[:, :3], 
                meas_samples[:, :3],
                use_planes=self.use_planes,
                icp_threshold=getattr(self, 'icp_threshold', 0.05)
            )
            
            # Store the alignment transform
            self.alignment_transform = transform
            
            # Create aligned version of measured GMM
            self.measured_gmm_aligned = self._transform_gmm(self.measured_gmm, transform)
            
            # Add transform info to results
            self.results['alignment_transform'] = transform
            self.results['alignment_fitness'] = self.results.get('alignment_fitness', 0)
            self.results['alignment_rmse'] = self.results.get('alignment_rmse', 0)
        else:
            self.measured_gmm_aligned = self.measured_gmm
            print("  Skipping alignment (align=False)")
        
        # Basic statistics
        self.results['n_samples'] = n_samples
        self.results['reference_components'] = self.reference_gmm.n_components
        self.results['measured_components'] = self.measured_gmm.n_components
        self.results['aligned'] = self.align
        
        # Compute spatial metrics (xyz coordinates)
        self._compute_spatial_metrics(ref_samples[:, :3], meas_samples[:, :3])
        
        # Compute intensity metrics if available (4D data)
        if self.dimension == 4:
            self._compute_intensity_metrics(ref_samples, meas_samples)
        
        # Component-level comparison
        self._compute_component_metrics()
        
        return self.results
    
    def _compute_spatial_metrics(self, ref_xyz: np.ndarray, meas_xyz: np.ndarray):
        """Compute metrics based on spatial coordinates"""
        print("  Computing spatial metrics...")
        
        # Chamfer Distance
        cd_ref_to_meas = self._chamfer_distance(ref_xyz, meas_xyz)
        cd_meas_to_ref = self._chamfer_distance(meas_xyz, ref_xyz)
        chamfer_distance = (cd_ref_to_meas + cd_meas_to_ref) / 2
        
        self.results['chamfer_distance'] = chamfer_distance
        self.results['chamfer_distance_ref_to_meas'] = cd_ref_to_meas
        self.results['chamfer_distance_meas_to_ref'] = cd_meas_to_ref
        
        # Hausdorff Distance
        hausdorff_dist = self._hausdorff_distance(ref_xyz, meas_xyz)
        self.results['hausdorff_distance'] = hausdorff_dist
        
        # Mean and std of coordinates
        self.results['ref_mean'] = np.mean(ref_xyz, axis=0)
        self.results['ref_std'] = np.std(ref_xyz, axis=0)
        self.results['meas_mean'] = np.mean(meas_xyz, axis=0)
        self.results['meas_std'] = np.std(meas_xyz, axis=0)
        
        # Coordinate-wise differences
        mean_diff = np.linalg.norm(self.results['ref_mean'] - self.results['meas_mean'])
        self.results['mean_position_error'] = mean_diff
        
        # Bounding box comparison
        ref_bbox = self._compute_bbox(ref_xyz)
        meas_bbox = self._compute_bbox(meas_xyz)
        self.results['ref_bbox_volume'] = ref_bbox['volume']
        self.results['meas_bbox_volume'] = meas_bbox['volume']
        self.results['bbox_volume_ratio'] = meas_bbox['volume'] / ref_bbox['volume'] if ref_bbox['volume'] > 0 else 0
        
        # Try to use Open3D metrics if available
        if calculate_depth_metrics is not None and np_to_o3d is not None:
            try:
                # Convert to Open3D point clouds
                ref_pcd = np_to_o3d(ref_xyz)
                meas_pcd = np_to_o3d(meas_xyz)
                
                # Calculate depth metrics (F-score, precision, recall, etc.)
                fsc, pre, rec, mre_mean, mre_std = calculate_depth_metrics(ref_pcd, meas_pcd)
                
                self.results['f_score'] = fsc
                self.results['precision'] = pre
                self.results['recall'] = rec
                self.results['mre_mean'] = mre_mean
                self.results['mre_std'] = mre_std
                
                print(f"    F-score: {fsc:.4f}, Precision: {pre:.4f}, Recall: {rec:.4f}")
            except Exception as e:
                print(f"    Warning: Could not compute Open3D depth metrics: {e}")
    
    def _compute_intensity_metrics(self, ref_samples: np.ndarray, meas_samples: np.ndarray):
        """Compute metrics based on intensity values (4th dimension)"""
        print("  Computing intensity metrics...")
        
        ref_intensity = ref_samples[:, 3]
        meas_intensity = meas_samples[:, 3]
        
        # Basic statistics
        self.results['ref_intensity_mean'] = np.mean(ref_intensity)
        self.results['ref_intensity_std'] = np.std(ref_intensity)
        self.results['meas_intensity_mean'] = np.mean(meas_intensity)
        self.results['meas_intensity_std'] = np.std(meas_intensity)
        
        # Intensity difference
        intensity_mae = np.mean(np.abs(ref_intensity - meas_intensity))
        intensity_rmse = np.sqrt(np.mean((ref_intensity - meas_intensity) ** 2))
        
        self.results['intensity_mae'] = intensity_mae
        self.results['intensity_rmse'] = intensity_rmse
    
    def _compute_component_metrics(self):
        """Compute metrics comparing GMM components"""
        print("  Computing component-level metrics...")
        
        ref_means = self.reference_gmm.get_means()
        meas_means = self.measured_gmm.get_means()
        
        # Find nearest component matches
        distances = np.zeros((len(ref_means), len(meas_means)))
        for i, ref_mean in enumerate(ref_means):
            for j, meas_mean in enumerate(meas_means):
                distances[i, j] = np.linalg.norm(ref_mean[:3] - meas_mean[:3])
        
        # Greedy matching
        matched_distances = []
        ref_indices = list(range(len(ref_means)))
        meas_indices = list(range(len(meas_means)))
        
        while ref_indices and meas_indices:
            min_dist = np.inf
            min_i, min_j = None, None
            for i in ref_indices:
                for j in meas_indices:
                    if distances[i, j] < min_dist:
                        min_dist = distances[i, j]
                        min_i, min_j = i, j
            
            if min_i is not None:
                matched_distances.append(min_dist)
                ref_indices.remove(min_i)
                meas_indices.remove(min_j)
            else:
                break
        
        self.results['mean_component_distance'] = np.mean(matched_distances) if matched_distances else 0
        self.results['max_component_distance'] = np.max(matched_distances) if matched_distances else 0
        self.results['n_matched_components'] = len(matched_distances)
        self.results['n_unmatched_ref_components'] = len(ref_indices)
        self.results['n_unmatched_meas_components'] = len(meas_indices)
    
    @staticmethod
    def _chamfer_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
        """Compute one-way Chamfer distance from A to B"""
        from scipy.spatial import cKDTree
        
        tree = cKDTree(points_b)
        distances, _ = tree.query(points_a)
        return np.mean(distances)
    
    @staticmethod
    def _hausdorff_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
        """Compute Hausdorff distance between two point sets"""
        from scipy.spatial import cKDTree
        
        tree_b = cKDTree(points_b)
        distances_a_to_b, _ = tree_b.query(points_a)
        max_a_to_b = np.max(distances_a_to_b)
        
        tree_a = cKDTree(points_a)
        distances_b_to_a, _ = tree_a.query(points_b)
        max_b_to_a = np.max(distances_b_to_a)
        
        return max(max_a_to_b, max_b_to_a)
    
    @staticmethod
    def _compute_bbox(points: np.ndarray) -> Dict:
        """Compute bounding box properties"""
        min_coords = np.min(points, axis=0)
        max_coords = np.max(points, axis=0)
        dimensions = max_coords - min_coords
        volume = np.prod(dimensions)
        
        return {
            'min': min_coords,
            'max': max_coords,
            'dimensions': dimensions,
            'volume': volume
        }
    
    def _align_point_clouds(self, ref_xyz: np.ndarray, meas_xyz: np.ndarray, 
                           use_planes: bool = True, icp_threshold: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align measured point cloud to reference using ICP and optionally plane-based initial alignment
        
        Args:
            ref_xyz: Reference point cloud (N, 3)
            meas_xyz: Measured point cloud (M, 3)
            use_planes: Use plane-based alignment for better initial guess
            icp_threshold: ICP distance threshold for fine alignment
            
        Returns:
            Tuple of (aligned_measured_points, transformation_matrix)
        """
        # Convert to Open3D point clouds
        ref_pcd = o3d.geometry.PointCloud()
        ref_pcd.points = o3d.utility.Vector3dVector(ref_xyz)
        
        meas_pcd = o3d.geometry.PointCloud()
        meas_pcd.points = o3d.utility.Vector3dVector(meas_xyz)
        
        # Compute centroids for initial alignment
        ref_centroid = np.mean(ref_xyz, axis=0)
        meas_centroid = np.mean(meas_xyz, axis=0)
        centroid_offset = ref_centroid - meas_centroid
        
        print(f"    Centroid offset: [{centroid_offset[0]:.3f}, {centroid_offset[1]:.3f}, {centroid_offset[2]:.3f}]")
        
        # Initial transformation with centroid alignment
        initial_transform = np.eye(4)
        initial_transform[:3, 3] = centroid_offset
        
        # Try plane-based alignment for better initial guess
        if use_planes:
            try:
                print("    Attempting plane-based initial alignment...")
                plane_transform = self._plane_based_alignment(ref_pcd, meas_pcd)
                # Combine centroid alignment with plane-based alignment
                initial_transform = plane_transform @ initial_transform
                print("    Plane-based alignment successful")
            except Exception as e:
                print(f"    Plane-based alignment failed: {e}")
                print("    Using centroid-based initial transform")
        else:
            print("    Using centroid-based initial transform")
        
        # Perform multi-scale ICP alignment
        print("    Performing multi-scale ICP alignment...")
        
        # Estimate normals for better ICP
        ref_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        meas_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        
        # Coarse alignment with larger threshold
        coarse_threshold = max(0.2, icp_threshold * 4)
        print(f"    Coarse ICP (threshold={coarse_threshold:.3f})...")
        reg_coarse = o3d.pipelines.registration.registration_icp(
            meas_pcd, ref_pcd, coarse_threshold, initial_transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
        )
        print(f"      Fitness: {reg_coarse.fitness:.4f}, RMSE: {reg_coarse.inlier_rmse:.6f}")
        
        # Fine alignment with specified threshold
        print(f"    Fine ICP (threshold={icp_threshold:.3f})...")
        reg_result = o3d.pipelines.registration.registration_icp(
            meas_pcd, ref_pcd, icp_threshold, reg_coarse.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
        )
        print(f"      Fitness: {reg_result.fitness:.4f}, RMSE: {reg_result.inlier_rmse:.6f}")
        
        # Print final transformation info
        final_translation = reg_result.transformation[:3, 3]
        translation_magnitude = np.linalg.norm(final_translation)
        print(f"    Final translation: [{final_translation[0]:.3f}, {final_translation[1]:.3f}, {final_translation[2]:.3f}] (magnitude: {translation_magnitude:.3f})")
        
        # Store alignment metrics
        self.results['alignment_fitness'] = reg_result.fitness
        self.results['alignment_rmse'] = reg_result.inlier_rmse
        
        # Transform measured points
        transformation = reg_result.transformation
        meas_xyz_aligned = self._apply_transform(meas_xyz, transformation)
        
        return meas_xyz_aligned, transformation
    
    @staticmethod
    def _plane_based_alignment(ref_pcd: o3d.geometry.PointCloud, 
                              meas_pcd: o3d.geometry.PointCloud) -> np.ndarray:
        """
        Compute initial alignment based on dominant planes (walls)
        
        Args:
            ref_pcd: Reference point cloud
            meas_pcd: Measured point cloud
            
        Returns:
            Initial transformation matrix (4x4)
        """
        # Detect planes in both point clouds
        ref_planes = GMMComparator._detect_planes(ref_pcd, n_planes=3)
        meas_planes = GMMComparator._detect_planes(meas_pcd, n_planes=3)
        
        if len(ref_planes) < 2 or len(meas_planes) < 2:
            print("      Not enough planes detected, using identity transform")
            return np.eye(4)
        
        # Find vertical planes (walls) - those with normal roughly perpendicular to z-axis
        ref_walls = [p for p in ref_planes if abs(p['normal'][2]) < 0.3]
        meas_walls = [p for p in meas_planes if abs(p['normal'][2]) < 0.3]
        
        if len(ref_walls) < 2 or len(meas_walls) < 2:
            print("      Not enough wall planes detected")
            return np.eye(4)
        
        # Align based on the two most dominant walls
        # This is a simplified approach - align the normal vectors
        ref_normal_1 = ref_walls[0]['normal']
        ref_normal_2 = ref_walls[1]['normal']
        meas_normal_1 = meas_walls[0]['normal']
        meas_normal_2 = meas_walls[1]['normal']
        
        # Compute rotation to align normals
        # Use the cross product of the two normals to define a coordinate frame
        ref_x = ref_normal_1
        ref_y = np.cross(ref_x, ref_normal_2)
        ref_y = ref_y / np.linalg.norm(ref_y)
        ref_z = np.cross(ref_x, ref_y)
        
        meas_x = meas_normal_1
        meas_y = np.cross(meas_x, meas_normal_2)
        meas_y = meas_y / np.linalg.norm(meas_y)
        meas_z = np.cross(meas_x, meas_y)
        
        # Build rotation matrices
        R_ref = np.column_stack([ref_x, ref_y, ref_z])
        R_meas = np.column_stack([meas_x, meas_y, meas_z])
        
        # Rotation from measured to reference frame
        R = R_ref @ R_meas.T
        
        # Compute translation (align centroids)
        ref_centroid = np.asarray(ref_pcd.points).mean(axis=0)
        meas_centroid = np.asarray(meas_pcd.points).mean(axis=0)
        t = ref_centroid - R @ meas_centroid
        
        # Build transformation matrix
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        
        return T
    
    @staticmethod
    def _detect_planes(pcd: o3d.geometry.PointCloud, n_planes: int = 3, 
                      distance_threshold: float = 0.02) -> List[Dict]:
        """
        Detect dominant planes in point cloud using RANSAC
        
        Args:
            pcd: Input point cloud
            n_planes: Number of planes to detect
            distance_threshold: RANSAC distance threshold
            
        Returns:
            List of plane dictionaries with 'normal', 'distance', and 'inliers'
        """
        planes = []
        remaining_pcd = copy.deepcopy(pcd)
        
        for i in range(n_planes):
            if len(remaining_pcd.points) < 100:
                break
            
            # Segment plane using RANSAC
            plane_model, inliers = remaining_pcd.segment_plane(
                distance_threshold=distance_threshold,
                ransac_n=3,
                num_iterations=1000
            )
            
            if len(inliers) < 100:
                break
            
            # Extract plane parameters
            a, b, c, d = plane_model
            normal = np.array([a, b, c])
            normal = normal / np.linalg.norm(normal)  # Normalize
            
            planes.append({
                'normal': normal,
                'distance': d,
                'inliers': inliers,
                'n_inliers': len(inliers)
            })
            
            # Remove inliers for next iteration
            remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)
        
        return planes
    
    @staticmethod
    def _apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
        """
        Apply 4x4 transformation matrix to 3D points
        
        Args:
            points: (N, 3) array of points
            transform: (4, 4) transformation matrix
            
        Returns:
            Transformed points (N, 3)
        """
        # Convert to homogeneous coordinates
        points_h = np.hstack([points, np.ones((points.shape[0], 1))])
        
        # Apply transformation
        points_transformed = (transform @ points_h.T).T
        
        # Convert back to 3D
        return points_transformed[:, :3]
    
    @staticmethod
    def _transform_gmm(gmm: GMMModel, transform: np.ndarray) -> GMMModel:
        """
        Apply transformation to GMM (transform means and covariances)
        
        Args:
            gmm: Input GMM model
            transform: (4, 4) transformation matrix
            
        Returns:
            Transformed GMM model
        """
        gmm_transformed = GMMModel()
        gmm_transformed.dimension = gmm.dimension
        
        R = transform[:3, :3]  # Rotation
        t = transform[:3, 3]   # Translation
        
        for component in gmm.components:
            # Transform mean
            mean_xyz = component.mean[:3]
            mean_xyz_transformed = R @ mean_xyz + t
            
            # For 4D GMMs, keep intensity unchanged
            if gmm.dimension == 4:
                mean_transformed = np.hstack([mean_xyz_transformed, component.mean[3]])
            else:
                mean_transformed = mean_xyz_transformed
            
            # Transform covariance (for spatial part)
            cov_xyz = component.covariance[:3, :3]
            cov_xyz_transformed = R @ cov_xyz @ R.T
            
            # Build full covariance matrix
            if gmm.dimension == 4:
                cov_transformed = np.eye(4)
                cov_transformed[:3, :3] = cov_xyz_transformed
                cov_transformed[:3, 3] = component.covariance[:3, 3]
                cov_transformed[3, :3] = component.covariance[3, :3]
                cov_transformed[3, 3] = component.covariance[3, 3]
            else:
                cov_transformed = cov_xyz_transformed
            
            gmm_transformed.add_component(mean_transformed, cov_transformed, component.weight)
        
        return gmm_transformed


def visualize_comparison(reference_gmm: GMMModel, measured_gmm: GMMModel, 
                        results: Dict, output_file: str = None, n_viz_samples: int = 10000,
                        measured_gmm_aligned: Optional[GMMModel] = None):
    """Create visualization comparing the two GMMs"""
    
    print("\nGenerating visualizations...")
    
    # Sample points for visualization
    ref_samples = reference_gmm.sample(n_viz_samples)
    meas_samples = measured_gmm.sample(n_viz_samples)
    
    # Use aligned version if available
    if measured_gmm_aligned is not None:
        meas_samples_aligned = measured_gmm_aligned.sample(n_viz_samples)
    else:
        meas_samples_aligned = meas_samples
    
    # Create figure
    fig = plt.figure(figsize=(20, 12))
    
    # 3D scatter plots
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.scatter(ref_samples[:, 0], ref_samples[:, 1], ref_samples[:, 2], 
                c='blue', alpha=0.1, s=1, label='Reference')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Reference GMM Samples')
    ax1.legend()
    
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    ax2.scatter(meas_samples_aligned[:, 0], meas_samples_aligned[:, 1], meas_samples_aligned[:, 2], 
                c='red', alpha=0.1, s=1, label='Measured (Aligned)')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    title = 'Measured GMM Samples (Aligned)' if measured_gmm_aligned else 'Measured GMM Samples'
    ax2.set_title(title)
    ax2.legend()
    
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    ax3.scatter(ref_samples[:, 0], ref_samples[:, 1], ref_samples[:, 2], 
                c='blue', alpha=0.05, s=1, label='Reference')
    ax3.scatter(meas_samples_aligned[:, 0], meas_samples_aligned[:, 1], meas_samples_aligned[:, 2], 
                c='red', alpha=0.05, s=1, label='Measured')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.set_title('Overlay Comparison')
    ax3.legend()
    
    # Component means visualization
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    ref_means = reference_gmm.get_means()
    meas_means = measured_gmm_aligned.get_means() if measured_gmm_aligned else measured_gmm.get_means()
    ax4.scatter(ref_means[:, 0], ref_means[:, 1], ref_means[:, 2], 
                c='blue', s=100, marker='o', label='Reference Means', edgecolors='black')
    ax4.scatter(meas_means[:, 0], meas_means[:, 1], meas_means[:, 2], 
                c='red', s=100, marker='^', label='Measured Means', edgecolors='black')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z')
    ax4.set_title('GMM Component Means')
    ax4.legend()
    
    # Intensity comparison (if 4D data)
    if reference_gmm.dimension == 4:
        ax5 = fig.add_subplot(2, 3, 5)
        ax5.hist(ref_samples[:, 3], bins=50, alpha=0.5, label='Reference', color='blue')
        ax5.hist(meas_samples_aligned[:, 3], bins=50, alpha=0.5, label='Measured', color='red')
        ax5.set_xlabel('Intensity')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Intensity Distribution')
        ax5.legend()
    
    # Metrics summary
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    metrics_text = "Comparison Metrics:\n\n"
    
    if results.get('aligned', False):
        metrics_text += "Alignment:\n"
        metrics_text += f"  Fitness: {results.get('alignment_fitness', 0):.4f}\n"
        metrics_text += f"  RMSE: {results.get('alignment_rmse', 0):.6f}\n\n"
    
    metrics_text += f"Chamfer Distance: {results.get('chamfer_distance', 0):.6f}\n"
    metrics_text += f"Hausdorff Distance: {results.get('hausdorff_distance', 0):.6f}\n"
    metrics_text += f"Mean Position Error: {results.get('mean_position_error', 0):.6f}\n\n"
    
    if 'f_score' in results:
        metrics_text += f"F-Score: {results['f_score']:.4f}\n"
        metrics_text += f"Precision: {results['precision']:.4f}\n"
        metrics_text += f"Recall: {results['recall']:.4f}\n\n"
    
    metrics_text += f"Reference Components: {results['reference_components']}\n"
    metrics_text += f"Measured Components: {results['measured_components']}\n"
    metrics_text += f"Matched Components: {results.get('n_matched_components', 0)}\n"
    
    if reference_gmm.dimension == 4:
        metrics_text += f"\nIntensity MAE: {results.get('intensity_mae', 0):.4f}\n"
        metrics_text += f"Intensity RMSE: {results.get('intensity_rmse', 0):.4f}\n"
    
    ax6.text(0.1, 0.9, metrics_text, transform=ax6.transAxes, 
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {output_file}")
    
    plt.show()


def interactive_visualization(reference_gmm: GMMModel, measured_gmm: GMMModel, 
                             n_viz_samples: int = 10000,
                             measured_gmm_aligned: Optional[GMMModel] = None,
                             show_components: bool = True,
                             sphere_size: float = 0.05):
    """
    Create interactive Open3D visualization of GMMs
    
    Args:
        reference_gmm: Reference GMM model
        measured_gmm: Measured GMM model
        n_viz_samples: Number of samples to visualize
        measured_gmm_aligned: Aligned version of measured GMM (if available)
        show_components: Whether to show component means as spheres
        sphere_size: Radius of component mean spheres
    """
    print("\nPreparing interactive visualization...")
    
    # Sample points from GMMs
    ref_samples = reference_gmm.sample(n_viz_samples)
    meas_samples = measured_gmm.sample(n_viz_samples)
    
    # Use aligned version if available
    if measured_gmm_aligned is not None:
        meas_samples_aligned = measured_gmm_aligned.sample(n_viz_samples)
        meas_gmm_to_show = measured_gmm_aligned
        print("Showing aligned measured GMM")
    else:
        meas_samples_aligned = meas_samples
        meas_gmm_to_show = measured_gmm
        print("Showing original measured GMM (not aligned)")
    
    # Create point clouds
    ref_pcd = o3d.geometry.PointCloud()
    ref_pcd.points = o3d.utility.Vector3dVector(ref_samples[:, :3])
    ref_pcd.paint_uniform_color([0.0, 0.0, 1.0])  # Blue
    
    meas_pcd = o3d.geometry.PointCloud()
    meas_pcd.points = o3d.utility.Vector3dVector(meas_samples_aligned[:, :3])
    meas_pcd.paint_uniform_color([1.0, 0.0, 0.0])  # Red
    
    # Prepare geometries to visualize
    geometries = [ref_pcd, meas_pcd]
    
    # Add component means as spheres
    if show_components:
        ref_means = reference_gmm.get_means()
        meas_means = meas_gmm_to_show.get_means()
        
        # Add reference component spheres (blue)
        for mean in ref_means:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_size)
            sphere.translate(mean[:3])
            sphere.paint_uniform_color([0.0, 0.0, 0.8])  # Dark blue
            geometries.append(sphere)
        
        # Add measured component spheres (red)
        for mean in meas_means:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_size)
            sphere.translate(mean[:3])
            sphere.paint_uniform_color([0.8, 0.0, 0.0])  # Dark red
            geometries.append(sphere)
    
    # Add coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
    geometries.append(coord_frame)
    
    print("\nInteractive Visualization Controls:")
    print("  - Mouse left: Rotate")
    print("  - Mouse wheel: Zoom")
    print("  - Mouse right: Pan")
    print("  - Press 'Q' or close window to continue")
    print("\nColor Legend:")
    print("  - BLUE: Reference GMM")
    print("  - RED: Measured GMM")
    if show_components:
        print("  - Dark BLUE spheres: Reference component means")
        print("  - Dark RED spheres: Measured component means")
    
    # Visualize
    o3d.visualization.draw_geometries(
        geometries,
        window_name="GMM Comparison - Interactive Viewer",
        width=1280,
        height=720,
        left=50,
        top=50
    )


def interactive_visualization_stages(reference_gmm: GMMModel, measured_gmm: GMMModel,
                                     comparator: 'GMMComparator',
                                     n_viz_samples: int = 10000,
                                     sphere_size: float = 0.05):
    """
    Show multiple stages of visualization: before and after alignment
    
    Args:
        reference_gmm: Reference GMM model
        measured_gmm: Measured GMM model
        comparator: GMMComparator object with alignment results
        n_viz_samples: Number of samples to visualize
        sphere_size: Radius of component mean spheres
    """
    print("\n" + "=" * 60)
    print("INTERACTIVE VISUALIZATION - BEFORE ALIGNMENT")
    print("=" * 60)
    
    # Show before alignment
    interactive_visualization(
        reference_gmm, 
        measured_gmm, 
        n_viz_samples=n_viz_samples,
        measured_gmm_aligned=None,
        show_components=True,
        sphere_size=sphere_size
    )
    
    # Show after alignment if available
    if comparator.measured_gmm_aligned is not None:
        print("\n" + "=" * 60)
        print("INTERACTIVE VISUALIZATION - AFTER ALIGNMENT")
        print("=" * 60)
        
        interactive_visualization(
            reference_gmm, 
            measured_gmm, 
            n_viz_samples=n_viz_samples,
            measured_gmm_aligned=comparator.measured_gmm_aligned,
            show_components=True,
            sphere_size=sphere_size
        )


def save_results_to_file(results: Dict, output_file: str):
    """Save comparison results to a text file"""
    with open(output_file, 'w') as f:
        f.write("GMM Comparison Results\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Model Information:\n")
        f.write(f"  Reference GMM Components: {results['reference_components']}\n")
        f.write(f"  Measured GMM Components: {results['measured_components']}\n")
        f.write(f"  Number of Samples: {results['n_samples']}\n")
        f.write(f"  Aligned: {results.get('aligned', False)}\n\n")
        
        if results.get('aligned', False):
            f.write("Alignment Metrics:\n")
            f.write(f"  ICP Fitness: {results.get('alignment_fitness', 0):.4f}\n")
            f.write(f"  ICP RMSE: {results.get('alignment_rmse', 0):.6f}\n\n")
        
        f.write("Spatial Metrics:\n")
        f.write(f"  Chamfer Distance: {results.get('chamfer_distance', 0):.6f}\n")
        f.write(f"    Reference → Measured: {results.get('chamfer_distance_ref_to_meas', 0):.6f}\n")
        f.write(f"    Measured → Reference: {results.get('chamfer_distance_meas_to_ref', 0):.6f}\n")
        f.write(f"  Hausdorff Distance: {results.get('hausdorff_distance', 0):.6f}\n")
        f.write(f"  Mean Position Error: {results.get('mean_position_error', 0):.6f}\n\n")
        
        if 'f_score' in results:
            f.write("Reconstruction Metrics:\n")
            f.write(f"  F-Score: {results['f_score']:.4f}\n")
            f.write(f"  Precision: {results['precision']:.4f}\n")
            f.write(f"  Recall: {results['recall']:.4f}\n")
            f.write(f"  MRE Mean: {results.get('mre_mean', 0):.6f}\n")
            f.write(f"  MRE Std: {results.get('mre_std', 0):.6f}\n\n")
        
        f.write("Component Matching:\n")
        f.write(f"  Matched Components: {results.get('n_matched_components', 0)}\n")
        f.write(f"  Unmatched Reference Components: {results.get('n_unmatched_ref_components', 0)}\n")
        f.write(f"  Unmatched Measured Components: {results.get('n_unmatched_meas_components', 0)}\n")
        f.write(f"  Mean Component Distance: {results.get('mean_component_distance', 0):.6f}\n")
        f.write(f"  Max Component Distance: {results.get('max_component_distance', 0):.6f}\n\n")
        
        if 'intensity_mae' in results:
            f.write("Intensity Metrics:\n")
            f.write(f"  Mean Absolute Error: {results['intensity_mae']:.4f}\n")
            f.write(f"  Root Mean Square Error: {results['intensity_rmse']:.4f}\n")
            f.write(f"  Reference Mean: {results['ref_intensity_mean']:.4f}\n")
            f.write(f"  Measured Mean: {results['meas_intensity_mean']:.4f}\n\n")
        
        f.write("Bounding Box:\n")
        f.write(f"  Reference Volume: {results.get('ref_bbox_volume', 0):.6f}\n")
        f.write(f"  Measured Volume: {results.get('meas_bbox_volume', 0):.6f}\n")
        f.write(f"  Volume Ratio: {results.get('bbox_volume_ratio', 0):.4f}\n")
    
    print(f"Results saved to: {output_file}")


def print_results_summary(results: Dict):
    """Print summary of comparison results"""
    print("\n" + "=" * 60)
    print("GMM COMPARISON SUMMARY")
    print("=" * 60)
    
    if results.get('aligned', False):
        print(f"\nAlignment Quality:")
        print(f"  ICP Fitness: {results.get('alignment_fitness', 0):.4f}")
        print(f"  ICP RMSE: {results.get('alignment_rmse', 0):.6f}")
    
    print(f"\nModel Complexity:")
    print(f"  Reference: {results['reference_components']} components")
    print(f"  Measured: {results['measured_components']} components")
    
    print(f"\nSpatial Similarity:")
    print(f"  Chamfer Distance: {results.get('chamfer_distance', 0):.6f}")
    print(f"  Hausdorff Distance: {results.get('hausdorff_distance', 0):.6f}")
    print(f"  Mean Position Error: {results.get('mean_position_error', 0):.6f}")
    
    if 'f_score' in results:
        print(f"\nReconstruction Quality:")
        print(f"  F-Score: {results['f_score']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall: {results['recall']:.4f}")
    
    print(f"\nComponent Matching:")
    print(f"  Matched: {results.get('n_matched_components', 0)}")
    print(f"  Unmatched (Ref): {results.get('n_unmatched_ref_components', 0)}")
    print(f"  Unmatched (Meas): {results.get('n_unmatched_meas_components', 0)}")
    
    if 'intensity_mae' in results:
        print(f"\nIntensity Comparison:")
        print(f"  MAE: {results['intensity_mae']:.4f}")
        print(f"  RMSE: {results['intensity_rmse']:.4f}")
    
    print("\n" + "=" * 60)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Compare point clouds reconstructed from two GMM models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example GMM file format:
  mean: 0.316127 -0.698034 -0.826730
  cov: 0.078679 -0.026221 -0.011214
  cov: -0.026221 0.012440 0.004993
  cov: -0.011214 0.004993 0.002163
  mean: 6.926352 2.030980 0.893140
  cov: 0.001742 -0.001211 0.007961
  ...

Example usage:
  python gmm_comparison_analysis.py --reference ref_gmm.txt --measured exp_gmm.txt
  python gmm_comparison_analysis.py -r ref.txt -m meas.txt --samples 50000 --output results/
  python gmm_comparison_analysis.py -r ref.txt -m meas.txt --interactive
  python gmm_comparison_analysis.py -r ref.txt -m meas.txt --interactive-only
        """
    )
    
    parser.add_argument(
        '--reference', '-r',
        type=str,
        required=True,
        help='Path to reference GMM file (ground truth)'
    )
    
    parser.add_argument(
        '--measured', '-m',
        type=str,
        required=True,
        help='Path to measured GMM file (exploration/test)'
    )
    
    parser.add_argument(
        '--samples', '-n',
        type=int,
        default=100000,
        help='Number of samples to generate from each GMM (default: 100000)'
    )
    
    parser.add_argument(
        '--viz-samples',
        type=int,
        default=10000,
        help='Number of samples for visualization (default: 10000)'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='.',
        help='Output directory for results (default: current directory)'
    )
    
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip generating matplotlib plots'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Show interactive Open3D visualization before and after alignment'
    )
    
    parser.add_argument(
        '--interactive-only',
        action='store_true',
        help='Only show interactive visualization (skip analysis and plots)'
    )
    
    parser.add_argument(
        '--output-prefix',
        type=str,
        default='gmm_comparison',
        help='Prefix for output files (default: gmm_comparison)'
    )
    
    parser.add_argument(
        '--no-align',
        action='store_true',
        help='Skip automatic alignment (assume GMMs are already in same coordinate frame)'
    )
    
    parser.add_argument(
        '--no-plane-align',
        action='store_true',
        help='Skip plane-based initial alignment (use only ICP)'
    )
    
    parser.add_argument(
        '--icp-threshold',
        type=float,
        default=0.05,
        help='ICP distance threshold for fine alignment (default: 0.05)'
    )
    
    parser.add_argument(
        '--viz-sphere-size',
        type=float,
        default=0.05,
        help='Radius of component mean spheres in visualization (default: 0.05)'
    )
    
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_arguments()
    
    # Validate input files
    if not os.path.exists(args.reference):
        print(f"Error: Reference GMM file not found: {args.reference}")
        return
    
    if not os.path.exists(args.measured):
        print(f"Error: Measured GMM file not found: {args.measured}")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("GMM Comparison Analysis")
    print("=" * 60)
    print(f"Reference GMM: {args.reference}")
    print(f"Measured GMM: {args.measured}")
    print(f"Samples: {args.samples}")
    print(f"Output directory: {args.output_dir}")
    print(f"Alignment: {'Disabled' if args.no_align else 'Enabled'}")
    if not args.no_align:
        print(f"Plane-based initial alignment: {'Disabled' if args.no_plane_align else 'Enabled'}")
    print(f"Interactive visualization: {'Enabled' if args.interactive or args.interactive_only else 'Disabled'}")
    print("=" * 60)
    
    # Load GMMs
    print("\nLoading GMMs...")
    reference_gmm = parse_gmm_from_file(args.reference)
    measured_gmm = parse_gmm_from_file(args.measured)
    
    # If interactive-only mode, just show visualization and exit
    if args.interactive_only:
        print("\nInteractive-only mode: Showing visualization without analysis")
        interactive_visualization(
            reference_gmm,
            measured_gmm,
            n_viz_samples=args.viz_samples,
            show_components=True,
            sphere_size=args.viz_sphere_size
        )
        print("\nVisualization complete!")
        return
    
    # Compare GMMs
    comparator = GMMComparator(
        reference_gmm, 
        measured_gmm,
        align=not args.no_align,
        use_planes=not args.no_plane_align
    )
    # Set ICP threshold on comparator
    comparator.icp_threshold = args.icp_threshold
    results = comparator.compare(n_samples=args.samples)
    
    # Show interactive visualization if requested
    if args.interactive:
        interactive_visualization_stages(
            reference_gmm,
            measured_gmm,
            comparator,
            n_viz_samples=args.viz_samples,
            sphere_size=args.viz_sphere_size
        )
    
    # Print summary
    print_results_summary(results)
    
    # Save results to file
    results_file = os.path.join(args.output_dir, f'{args.output_prefix}_results.txt')
    save_results_to_file(results, results_file)
    
    # Generate matplotlib visualization
    if not args.no_plot:
        plot_file = os.path.join(args.output_dir, f'{args.output_prefix}_visualization.png')
        visualize_comparison(
            reference_gmm, 
            measured_gmm, 
            results, 
            plot_file, 
            args.viz_samples,
            comparator.measured_gmm_aligned
        )
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
        