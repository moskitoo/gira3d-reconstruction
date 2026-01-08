#!/usr/bin/env python3
"""
Script to generate additional point cloud decimations from existing data.
This script generates decimation levels 5-10 based on the original full-resolution data.
"""

import os
import argparse
import numpy as np
import glob
from termcolor import cprint
import open3d as o3d
from typing import List

from sogmm_py.utils import ImageUtils, read_log_trajectory, np_to_o3d


def generate_additional_decimations(dataset_names: List[str], 
                                   frames: List[int], 
                                   decimations: List[int],
                                   data_root: str = './gira3d-tutorial-data'):
    """
    Generate additional point cloud decimations from existing full-resolution data.
    
    Args:
        dataset_names: List of dataset names (e.g., ['copyroom', 'lounge', 'stonewall'])
        frames: List of frame numbers to process
        decimations: List of decimation factors to generate (e.g., [5, 6, 7, 8, 9, 10])
        data_root: Root directory containing the existing point cloud data
    """
    
    for dataset_name in dataset_names:
        cprint(f'Processing dataset: {dataset_name}', 'cyan')
        
        # Load trajectory data for this dataset
        traj_file = os.path.join(data_root, f'{dataset_name}-traj.log')
        if not os.path.exists(traj_file):
            cprint(f'Warning: Trajectory file not found: {traj_file}', 'yellow')
            continue
            
        traj = read_log_trajectory(traj_file)
        
        for frame in frames:
            cprint(f'  Processing frame: {frame}', 'green')
            
            if frame >= len(traj):
                cprint(f'    Warning: Frame {frame} not found in trajectory (max: {len(traj)-1})', 'yellow')
                continue
            
            # Get the pose for this frame
            pose = traj[frame].pose
            
            # Check if original decimation 1.0 file exists
            original_file = os.path.join(data_root, f'pcd_{dataset_name}_{frame}_decimate_1_0.pcd')
            if not os.path.exists(original_file):
                cprint(f'    Warning: Original file not found: {original_file}', 'yellow')
                continue
            
            # Load the original point cloud data (decimation 1.0)
            try:
                original_pcd = o3d.io.read_point_cloud(original_file)
                original_pcld_np = np.asarray(original_pcd.points)
                if hasattr(original_pcd, 'colors') and len(original_pcd.colors) > 0:
                    colors = np.asarray(original_pcd.colors)
                    # Convert RGB colors to grayscale intensity (assuming this is how the original data was created)
                    intensities = np.mean(colors, axis=1)
                    original_data = np.column_stack([original_pcld_np, intensities])
                else:
                    cprint(f'    Warning: No color data found in {original_file}', 'yellow')
                    continue
            except Exception as e:
                cprint(f'    Error loading {original_file}: {e}', 'red')
                continue
            
            for decimation in decimations:
                output_file = os.path.join(data_root, 
                                         f'pcd_{dataset_name}_{frame}_decimate_{decimation}_0.pcd')
                
                # Skip if file already exists
                if os.path.exists(output_file):
                    cprint(f'    File already exists, skipping: {output_file}', 'yellow')
                    continue
                
                cprint(f'    Generating decimation {decimation}...', 'blue')
                
                try:
                    # Calculate decimated intrinsics
                    K_decimated = np.eye(3)
                    K_decimated[0, 0] = 525.0 / decimation
                    K_decimated[1, 1] = 525.0 / decimation  
                    K_decimated[0, 2] = 319.5 / decimation
                    K_decimated[1, 2] = 239.5 / decimation
                    
                    # Calculate decimated image dimensions
                    W_decimated = int(640 / decimation)
                    H_decimated = int(480 / decimation)
                    
                    # Create ImageUtils for this decimation level
                    iu_decimated = ImageUtils(K_decimated, depth_min=0.1, depth_max=10.0)
                    
                    # Project the original 3D points to the decimated image space
                    # Transform points from world frame to camera frame
                    points_3d_world = original_data[:, :3]
                    points_3d_homogeneous = np.column_stack([points_3d_world, np.ones(len(points_3d_world))])
                    
                    # Transform to camera frame
                    pose_inv = np.linalg.inv(pose)
                    points_3d_camera = (pose_inv @ points_3d_homogeneous.T).T[:, :3]
                    
                    # Project to image coordinates
                    points_2d_homogeneous = (K_decimated @ points_3d_camera.T).T
                    points_2d = points_2d_homogeneous[:, :2] / points_2d_homogeneous[:, [2]]
                    
                    # Filter points that fall within the decimated image bounds
                    valid_mask = (
                        (points_2d[:, 0] >= 0) & (points_2d[:, 0] < W_decimated) &
                        (points_2d[:, 1] >= 0) & (points_2d[:, 1] < H_decimated) &
                        (points_3d_camera[:, 2] > 0)  # Points in front of camera
                    )
                    
                    if not np.any(valid_mask):
                        cprint(f'    Warning: No valid points for decimation {decimation}', 'yellow')
                        continue
                    
                    # Create decimated point cloud by sampling
                    # Use uniform sampling to simulate the effect of lower resolution
                    pixel_coords = np.floor(points_2d[valid_mask]).astype(int)
                    
                    # Create a mapping from pixel coordinates to point indices
                    pixel_to_points = {}
                    valid_indices = np.where(valid_mask)[0]
                    
                    for i, (u, v) in enumerate(pixel_coords):
                        key = (v, u)  # (row, col) format
                        if key not in pixel_to_points:
                            pixel_to_points[key] = []
                        pixel_to_points[key].append(valid_indices[i])
                    
                    # Select one point per pixel (closest to camera)
                    selected_indices = []
                    for pixel_key, point_indices in pixel_to_points.items():
                        # Select the point with smallest depth (closest to camera)
                        depths = points_3d_camera[point_indices, 2]
                        closest_idx = point_indices[np.argmin(depths)]
                        selected_indices.append(closest_idx)
                    
                    # Create the decimated point cloud
                    decimated_data = original_data[selected_indices]
                    
                    # Create Open3D point cloud
                    decimated_pcd = np_to_o3d(decimated_data)
                    
                    # Save the decimated point cloud
                    success = o3d.io.write_point_cloud(output_file, decimated_pcd)
                    
                    if success:
                        cprint(f'    Generated: {output_file} ({len(decimated_data)} points)', 'green')
                    else:
                        cprint(f'    Failed to write: {output_file}', 'red')
                        
                except Exception as e:
                    cprint(f'    Error generating decimation {decimation}: {e}', 'red')
                    continue


def main():
    parser = argparse.ArgumentParser(description="Generate additional point cloud decimations")
    parser.add_argument('--datasets', nargs='+', type=str, required=True,
                       help='List of dataset names (e.g., copyroom lounge stonewall)')
    parser.add_argument('--frames', nargs='+', type=int, required=True,
                       help='List of frame numbers to process')
    parser.add_argument('--decimations', nargs='+', type=int, required=True,
                       help='List of decimation factors to generate (e.g., 5 6 7 8 9 10)')
    parser.add_argument('--data_root', type=str, default='./gira3d-tutorial-data',
                       help='Root directory containing the point cloud data')
    
    args = parser.parse_args()
    
    # Validate decimations
    for dec in args.decimations:
        if dec < 5:
            cprint(f'Warning: Decimation {dec} is less than 5. This script is intended for decimations 5-10.', 'yellow')
    
    cprint(f'Generating decimations {args.decimations} for datasets {args.datasets}, frames {args.frames}', 'cyan')
    cprint(f'Data root: {args.data_root}', 'cyan')
    
    generate_additional_decimations(
        dataset_names=args.datasets,
        frames=args.frames,
        decimations=args.decimations,
        data_root=args.data_root
    )
    
    cprint('Processing complete!', 'green')


if __name__ == "__main__":
    main()