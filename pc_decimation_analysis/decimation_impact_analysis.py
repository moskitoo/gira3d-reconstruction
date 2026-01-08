#!/usr/bin/env python3
"""
Decimation Impact Analysis for SOGMM Point Cloud Modeling

This script analyzes how decimation level affects:
1. Computation time for SOGMM fitting
2. Performance measures of resampled point clouds
3. Comparison between CPU and GPU computation

Results are saved to CSV and visualized in plots.
"""

import numpy as np
import open3d as o3d
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import argparse
from typing import Tuple, Dict, List

# Import SOGMM modules
from sogmm_py.utils import read_log_trajectory, o3d_to_np, np_to_o3d
from sogmm_py.sogmm import SOGMM
from sogmm_py.utils import calculate_depth_metrics, calculate_color_metrics, ImageUtils


class DecimationAnalyzer:
    """Analyzes the impact of decimation on SOGMM performance"""
    
    def __init__(self, datasetname: str = 'copyroom', frame: int = 935):
        """
        Initialize the analyzer
        
        Args:
            datasetname: Name of the dataset ('copyroom', 'lounge', 'stonewall')
            frame: Frame number to analyze
        """
        self.datasetname = datasetname
        self.frame = frame
        self.decimation_levels = list(range(1, 11, 1))
        self.bandwidth = 0.02
        self.data_dir = './gira3d-tutorial-data'
        self.skip_gpu = False
        
        # Load ground truth data
        self._load_ground_truth()
        
        # Results storage
        self.results = []
        
    def _load_ground_truth(self):
        """Load ground truth point cloud and pose"""
        # Load ground truth point cloud
        gt_path = os.path.join(self.data_dir, f'pcd_{self.datasetname}_{self.frame}_decimate_1.pcd')
        self.pcld_gt = o3d.io.read_point_cloud(gt_path, format='pcd')
        self.pcld_gt_np = o3d_to_np(self.pcld_gt)
        
        # Load trajectory and pose
        traj_path = os.path.join(self.data_dir, f'{self.datasetname}-traj.log')
        traj = read_log_trajectory(traj_path)
        self.pcld_pose = traj[self.frame].pose
        
        # Original camera parameters
        self.K_original = np.eye(3)
        self.K_original[0, 0] = 525.0
        self.K_original[1, 1] = 525.0
        self.K_original[0, 2] = 319.5
        self.K_original[1, 2] = 239.5
        
        self.W_original = 640
        self.H_original = 480
        
    def _get_decimated_params(self, decimation: float) -> Tuple[np.ndarray, int, int]:
        """Get camera parameters for given decimation level"""
        K_d = np.eye(3)
        K_d[0, 0] = 525.0 / decimation
        K_d[1, 1] = 525.0 / decimation
        K_d[0, 2] = 319.5 / decimation
        K_d[1, 2] = 239.5 / decimation
        
        W_d = int(640 / decimation)
        H_d = int(480 / decimation)
        
        return K_d, W_d, H_d
    
    def _load_decimated_pointcloud(self, decimation: float) -> np.ndarray:
        """Load point cloud for given decimation level"""
        # Handle integer decimation levels properly (e.g., 1.0 -> "1", not "1_0")
        if decimation == int(decimation):
            deci_str = str(int(decimation))
        else:
            deci_str = str(decimation).replace('.', '_')
        path = os.path.join(self.data_dir, f'pcd_{self.datasetname}_{self.frame}_decimate_{deci_str}.pcd')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Decimation file not found: {path}")
        pcld_deci = o3d.io.read_point_cloud(path, format='pcd')
        return o3d_to_np(pcld_deci)
    
    def _calculate_performance_metrics(self, sogmm_obj, model, decimation: float, computation_method: str) -> Dict:
        """Calculate all performance metrics for a given model"""
        
        # Time the inference
        start_time = time.time()
        _, expected_intensities, _ = model.color_conditional(self.pcld_gt_np[:, 0:3])
        inference_time = time.time() - start_time
        
        # Create reconstructed point cloud
        recon_pcld = np.zeros(self.pcld_gt_np.shape)
        recon_pcld[:, 0:3] = self.pcld_gt_np[:, 0:3]
        recon_pcld[:, 3] = np.squeeze(expected_intensities)
        
        # Time the sampling
        start_time = time.time()
        resampled_pcld = sogmm_obj.joint_dist_sample(self.pcld_gt_np.shape[0])
        sampling_time = time.time() - start_time
        
        # Calculate depth metrics
        fsc, pre, re, rm, rs = calculate_depth_metrics(self.pcld_gt, np_to_o3d(resampled_pcld))
        
        # Calculate color metrics
        K_d, W_d, H_d = self._get_decimated_params(decimation)
        iu = ImageUtils(self.K_original)
        
        _, gt_g = iu.pcld_wf_to_imgs(self.pcld_pose, self.pcld_gt_np)
        if np.isnan(gt_g).any():
            gt_g = np.nan_to_num(gt_g)
            
        _, pr_g = iu.pcld_wf_to_imgs(self.pcld_pose, recon_pcld)
        if np.isnan(pr_g).any():
            pr_g = np.nan_to_num(pr_g)
            
        psnr, ssim = calculate_color_metrics(gt_g, pr_g)
        
        # Calculate memory usage
        M = model.n_components_
        mem_bytes = 4 * M * (1 + 10 + 4)  # weights + means + covariances
        
        return {
            'decimation': decimation,
            'computation_method': computation_method,
            'n_components': M,
            'inference_time': inference_time,
            'sampling_time': sampling_time,
            'f_score': fsc,
            'precision': pre,
            'recall': re,
            'mre_mean': rm,
            'mre_std': rs,
            'psnr': psnr,
            'ssim': ssim,
            'memory_bytes': mem_bytes
        }
    
    def run_analysis(self) -> pd.DataFrame:
        """Run the complete decimation impact analysis"""
        
        print("Starting Decimation Impact Analysis")
        print(f"Dataset: {self.datasetname}, Frame: {self.frame}")
        print(f"Testing decimation levels: {self.decimation_levels}")
        print("-" * 60)
        
        for decimation in self.decimation_levels:
            print(f"\nProcessing decimation level: {decimation}")
            
            # Load decimated point cloud
            pcld_deci_np = self._load_decimated_pointcloud(decimation)
            print(f"  Loaded point cloud with {len(pcld_deci_np)} points")
            
            # Test CPU computation
            print("  Testing CPU computation...")
            start_time = time.time()
            sg_cpu = SOGMM(bandwidth=self.bandwidth, compute='CPU')
            model_cpu = sg_cpu.fit(pcld_deci_np)
            cpu_fit_time = time.time() - start_time
            
            cpu_metrics = self._calculate_performance_metrics(sg_cpu, model_cpu, decimation, 'CPU')
            cpu_metrics['fit_time'] = cpu_fit_time
            self.results.append(cpu_metrics)
            
            print(f"    Fit time: {cpu_fit_time:.2f}s, Components: {model_cpu.n_components_}")
            
            # Test GPU computation (if not skipped)
            if not self.skip_gpu:
                print("  Testing GPU computation...")
                try:
                    start_time = time.time()
                    sg_gpu = SOGMM(bandwidth=self.bandwidth, compute='GPU')
                    model_gpu = sg_gpu.fit(pcld_deci_np)
                    gpu_fit_time = time.time() - start_time
                    
                    gpu_metrics = self._calculate_performance_metrics(sg_gpu, model_gpu, decimation, 'GPU')
                    gpu_metrics['fit_time'] = gpu_fit_time
                    self.results.append(gpu_metrics)
                    
                    print(f"    Fit time: {gpu_fit_time:.2f}s, Components: {model_gpu.n_components_}")
                    
                except Exception as e:
                    print(f"    GPU computation failed: {e}")
                    # Add placeholder GPU results with NaN values
                    gpu_metrics = cpu_metrics.copy()
                    gpu_metrics['computation_method'] = 'GPU'
                    gpu_metrics['fit_time'] = np.nan
                    self.results.append(gpu_metrics)
            else:
                print("  Skipping GPU computation (--skip-gpu enabled)")
        
        # Convert results to DataFrame
        df_results = pd.DataFrame(self.results)
        print("\nAnalysis completed!")
        
        return df_results


def save_results_to_csv(df: pd.DataFrame, datasetname: str, frame: int, decimation_levels: List[float], filename: str = None):
    """Save results to CSV file"""
    if filename is None:
        deci_range = f"{min(decimation_levels)}-{max(decimation_levels)}"
        filename = f'decimation_impact_results_{datasetname}_{frame}_deci{deci_range}.csv'
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")


def create_visualization(df: pd.DataFrame, datasetname: str, frame: int, decimation_levels: List[float], output_filename: str = None):
    """Create visualization with CPU and GPU subplots"""
    
    if output_filename is None:
        deci_range = f"{min(decimation_levels)}-{max(decimation_levels)}"
        output_filename = f'decimation_impact_plots_{datasetname}_{frame}_deci{deci_range}.png'
    
    # Separate CPU and GPU data
    df_cpu = df[df['computation_method'] == 'CPU'].copy()
    df_gpu = df[df['computation_method'] == 'GPU'].copy()
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Impact of Decimation on SOGMM Performance\n{datasetname.capitalize()} Dataset - Frame {frame}', fontsize=16, fontweight='bold')
    
    # Check if GPU data is available
    has_gpu_data = len(df_gpu) > 0 and not df_gpu['fit_time'].isna().all()
    
    # Plot 1: Computation Time
    ax1.plot(df_cpu['decimation'], df_cpu['fit_time'], 'bo-', label='CPU Fit Time', linewidth=2, markersize=8)
    if has_gpu_data:
        ax1.plot(df_gpu['decimation'], df_gpu['fit_time'], 'ro-', label='GPU Fit Time', linewidth=2, markersize=8)
    
    ax1.set_xlabel('Decimation Level')
    ax1.set_ylabel('Fit Time (seconds)')
    ax1.set_title('SOGMM Fitting Time vs Decimation')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: F-Score
    ax2.plot(df_cpu['decimation'], df_cpu['f_score'], 'bo-', label='CPU F-Score', linewidth=2, markersize=8)
    if has_gpu_data:
        ax2.plot(df_gpu['decimation'], df_gpu['f_score'], 'ro-', label='GPU F-Score', linewidth=2, markersize=8)
    ax2.set_xlabel('Decimation Level')
    ax2.set_ylabel('F-Score')
    ax2.set_title('Point Cloud Reconstruction F-Score vs Decimation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: PSNR
    ax3.plot(df_cpu['decimation'], df_cpu['psnr'], 'bo-', label='CPU PSNR', linewidth=2, markersize=8)
    if has_gpu_data:
        ax3.plot(df_gpu['decimation'], df_gpu['psnr'], 'ro-', label='GPU PSNR', linewidth=2, markersize=8)
    ax3.set_xlabel('Decimation Level')
    ax3.set_ylabel('PSNR (dB)')
    ax3.set_title('Intensity Reconstruction PSNR vs Decimation')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Number of Components
    ax4.plot(df_cpu['decimation'], df_cpu['n_components'], 'bo-', label='CPU Components', linewidth=2, markersize=8)
    if has_gpu_data:
        ax4.plot(df_gpu['decimation'], df_gpu['n_components'], 'ro-', label='GPU Components', linewidth=2, markersize=8)
    ax4.set_xlabel('Decimation Level')
    ax4.set_ylabel('Number of GMM Components')
    ax4.set_title('Model Complexity vs Decimation')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Plots saved to {output_filename}")


def print_summary_statistics(df: pd.DataFrame):
    """Print summary statistics of the results"""
    
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    for method in ['CPU', 'GPU']:
        df_method = df[df['computation_method'] == method]
        if len(df_method) == 0 or df_method['fit_time'].isna().all():
            print(f"\n{method} Results: No valid data")
            continue
            
        print(f"\n{method} Results:")
        print(f"  Fit Time Range: {df_method['fit_time'].min():.2f}s - {df_method['fit_time'].max():.2f}s")
        print(f"  F-Score Range: {df_method['f_score'].min():.3f} - {df_method['f_score'].max():.3f}")
        print(f"  PSNR Range: {df_method['psnr'].min():.2f}dB - {df_method['psnr'].max():.2f}dB")
        print(f"  SSIM Range: {df_method['ssim'].min():.3f} - {df_method['ssim'].max():.3f}")
        print(f"  Components Range: {df_method['n_components'].min()} - {df_method['n_components'].max()}")
    
    # Performance comparison
    df_cpu = df[df['computation_method'] == 'CPU']
    df_gpu = df[df['computation_method'] == 'GPU']
    
    if not df_gpu['fit_time'].isna().all():
        print(f"\nSpeedup Analysis:")
        for i, decimation in enumerate([1.0, 2.0, 3.0, 4.0]):
            cpu_time = df_cpu[df_cpu['decimation'] == decimation]['fit_time'].iloc[0]
            gpu_time = df_gpu[df_gpu['decimation'] == decimation]['fit_time'].iloc[0]
            if not np.isnan(gpu_time):
                speedup = cpu_time / gpu_time
                print(f"  Decimation {decimation}: {speedup:.2f}x speedup (GPU)")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Analyze the impact of decimation on SOGMM point cloud modeling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze copyroom frame 935 with decimation levels 1-5
  python decimation_impact_analysis.py --datasets copyroom --frames 935 --decimation-levels 1 2 3 4 5
  
  # Analyze multiple datasets and frames
  python decimation_impact_analysis.py --datasets copyroom lounge --frames 935 1763 --decimation-levels 1 5 10
  
  # Use custom bandwidth and output directory
  python decimation_impact_analysis.py --datasets copyroom --frames 935 --bandwidth 0.01 --output-dir results/
        """
    )
    
    parser.add_argument(
        '--datasets', 
        nargs='+',
        default=['copyroom'],
        choices=['copyroom', 'lounge', 'stonewall'],
        help='Dataset names to analyze (default: copyroom)'
    )
    
    parser.add_argument(
        '--frames',
        nargs='+',
        type=int,
        default=[935],
        help='Frame numbers to analyze (default: 935)'
    )
    
    parser.add_argument(
        '--decimation-levels',
        nargs='+',
        type=float,
        default=list(range(1, 11)),
        help='Decimation levels to test (default: 1 2 3 4 5 6 7 8 9 10)'
    )
    
    parser.add_argument(
        '--bandwidth',
        type=float,
        default=0.02,
        help='SOGMM bandwidth parameter (default: 0.02)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='.',
        help='Output directory for results and plots (default: current directory)'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='./gira3d-tutorial-data',
        help='Directory containing the tutorial data (default: ./gira3d-tutorial-data)'
    )
    
    parser.add_argument(
        '--skip-gpu',
        action='store_true',
        help='Skip GPU computation (CPU only)'
    )
    
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip plot generation'
    )
    
    return parser.parse_args()


def validate_configuration(args) -> bool:
    """Validate the configuration and check if required files exist"""
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found!")
        print("Please ensure the tutorial data is downloaded and extracted.")
        return False
    
    # Check if output directory exists, create if not
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"Created output directory: {args.output_dir}")
    
    # Validate dataset-frame combinations
    missing_files = []
    for dataset in args.datasets:
        for frame in args.frames:
            # Check trajectory file
            traj_file = os.path.join(args.data_dir, f"{dataset}-traj.log")
            if not os.path.exists(traj_file):
                missing_files.append(traj_file)
            
            # Check if at least one decimation level file exists
            found_any = False
            for deci in args.decimation_levels:
                # Handle integer decimation levels properly (e.g., 1.0 -> "1", not "1_0")
                if deci == int(deci):
                    deci_str = str(int(deci))
                else:
                    deci_str = str(deci).replace('.', '_')
                pcd_file = os.path.join(args.data_dir, f"pcd_{dataset}_{frame}_decimate_{deci_str}.pcd")
                if os.path.exists(pcd_file):
                    found_any = True
                    break
            
            if not found_any:
                print(f"Warning: No decimation files found for {dataset} frame {frame}")
    
    if missing_files:
        print("Error: Missing required files:")
        for file in missing_files:
            print(f"  - {file}")
        return False
    
    return True


def main():
    """Main function to run the decimation impact analysis"""
    
    # Parse command line arguments
    args = parse_arguments()
    
    # Validate configuration
    if not validate_configuration(args):
        return
    
    print("Starting Decimation Impact Analysis")
    print(f"Datasets: {args.datasets}")
    print(f"Frames: {args.frames}")
    print(f"Decimation levels: {args.decimation_levels}")
    print(f"Bandwidth: {args.bandwidth}")
    print(f"Output directory: {args.output_dir}")
    print(f"Skip GPU: {args.skip_gpu}")
    print("="*60)
    
    # Process each dataset-frame combination
    for dataset in args.datasets:
        for frame in args.frames:
            print(f"\n{'='*20} Processing {dataset.upper()} Frame {frame} {'='*20}")
            
            try:
                # Initialize analyzer with custom parameters
                analyzer = DecimationAnalyzer(datasetname=dataset, frame=frame)
                analyzer.decimation_levels = args.decimation_levels
                analyzer.bandwidth = args.bandwidth
                analyzer.data_dir = args.data_dir
                analyzer.skip_gpu = args.skip_gpu
                
                # Run analysis
                results_df = analyzer.run_analysis()
                
                # Generate output filenames
                deci_range = f"{min(args.decimation_levels)}-{max(args.decimation_levels)}"
                csv_filename = os.path.join(args.output_dir, f"decimation_impact_results_{dataset}_{frame}_deci{deci_range}.csv")
                plot_filename = os.path.join(args.output_dir, f"decimation_impact_plots_{dataset}_{frame}_deci{deci_range}.png")
                
                # Save results to CSV
                save_results_to_csv(results_df, dataset, frame, args.decimation_levels, csv_filename)
                
                # Create visualizations (unless disabled)
                if not args.no_plots:
                    create_visualization(results_df, dataset, frame, args.decimation_levels, plot_filename)
                
                # Print summary statistics
                print_summary_statistics(results_df)
                
                print(f"\nCompleted analysis for {dataset} frame {frame}")
                print(f"Results saved to: {csv_filename}")
                if not args.no_plots:
                    print(f"Plots saved to: {plot_filename}")
                
            except Exception as e:
                print(f"Error processing {dataset} frame {frame}: {e}")
                continue
    
    print("\n" + "="*60)
    print("All analyses completed!")
    print(f"Results saved in: {args.output_dir}")


if __name__ == "__main__":
    main()