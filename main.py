# -*- coding: utf-8 -*-
"""Batch RTD Analysis Workflow."""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import traceback
import warnings
warnings.filterwarnings('ignore')

from RTD_analysis import SignalDetection, RTD


class Workflow:
    """Batch processing workflow for RTD analysis."""
    
    def __init__(self, folder_path, output_name=None, r2_threshold=0.95, 
                 deconv_iterations=50, auto_mode=True):
        """
        Initialize batch workflow.
        
        Parameters
        ----------
        folder_path : str or Path
            Directory containing .txt files
        output_name : str, optional
            Name for output Excel file (default: auto-generated)
        r2_threshold : float, default=0.95
            R² threshold for automatic signal detection
        deconv_iterations : int, default=50
            Number of Richardson-Lucy iterations
        auto_mode : bool, default=True
            If False, ask user confirmation for each failed detection
        """
        self.folder = Path(folder_path)
        if not self.folder.exists():
            raise ValueError(f"Folder not found: {folder_path}")
        
        self.output_name = output_name or f"RTD_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        self.r2_threshold = r2_threshold
        self.deconv_iterations = deconv_iterations
        self.auto_mode = auto_mode
        
        # Find all .txt files
        self.files = sorted(self.folder.glob("*.txt"))
        if not self.files:
            raise ValueError(f"No .txt files found in {folder_path}")
        
        print(f"✓ Found {len(self.files)} files in {self.folder}")
        
        # Results storage
        self.results = []
        self.failed_files = []
        self.skipped_files = []
    
    def run(self, save_plots=True, plot_format='png'):
        """
        Run batch analysis on all files.
        
        Parameters
        ----------
        save_plots : bool, default=False
            Save plots for each analysis
        plot_format : str, default='png'
            Plot format ('png', 'pdf', 'svg')
        
        Returns
        -------
        pd.DataFrame
            Summary results
        """
        print("\n" + "="*70)
        print("BATCH RTD ANALYSIS")
        print("="*70)
        print(f"Files to process: {len(self.files)}")
        print(f"R² threshold: {self.r2_threshold}")
        print(f"Deconvolution iterations: {self.deconv_iterations}")
        print(f"Auto mode: {self.auto_mode}")
        print("="*70 + "\n")
        
        for i, file_path in enumerate(self.files, 1):
            print(f"\n[{i}/{len(self.files)}] Processing: {file_path.name}")
            print("-"*70)
            
            try:
                result = self._process_file(file_path, save_plots, plot_format)
                if result is not None:
                    self.results.append(result)
                    print(f"✓ Success: {file_path.name}")
                else:
                    self.skipped_files.append(file_path.name)
                    print(f"⊗ Skipped: {file_path.name}")
            
            except Exception as e:
                print(f"✗ Error: {file_path.name}")
                print(f"  {str(e)}")
                self.failed_files.append({
                    'file': file_path.name,
                    'error': str(e),
                    'traceback': traceback.format_exc()
                })
        
        # Summary
        self._print_summary()
        
        # Save results
        if self.results:
            df_results = pd.DataFrame(self.results)
            self._save_results(df_results)
            return df_results
        else:
            print("\n⚠️  No successful analyses to save")
            return None
    
    def _process_file(self, file_path, save_plots, plot_format):
        """Process a single file."""
        result = {'file': file_path.name, 'status': 'failed'}
        
        # Step 1: Signal Detection
        try:
            detector = SignalDetection(file_path)
            
            if not detector.automatic_detection(r2_threshold=self.r2_threshold):
                if self.auto_mode:
                    print(f"  ⚠️  Auto-detection failed (R² < {self.r2_threshold}), skipping")
                    result['status'] = 'skipped'
                    result['error'] = f"R² < {self.r2_threshold}"
                    return None
                else:
                    print(f"  ⚠️  Auto-detection failed, manual input required")
                    detector.manual_detection()
            
            result['detection_r2'] = detector.r2
            result['t_split'] = detector.t_split
        
        except Exception as e:
            result['error'] = f"Detection: {str(e)}"
            return result
        
        # Step 2: Detect Stable Regions
        try:
            detector.detect_stable_regions(signal="inlet")
            detector.detect_stable_regions(signal="outlet")
            
            result['t_in_start'] = detector.t_in_start
            result['t_in_end'] = detector.t_in_end
            result['t_out_start'] = detector.t_out_start
            result['t_out_end'] = detector.t_out_end
        
        except Exception as e:
            result['error'] = f"Stable regions: {str(e)}"
            return result
        
        # Step 3: Split Signals
        try:
            inlet, outlet = detector.split_signals(plot=False)
            
            result['inlet_points'] = len(inlet.df)
            result['outlet_points'] = len(outlet.df)
            result['tr_inlet_raw'] = inlet.tr['raw'].values[0]
            result['tr_inlet_smooth'] = inlet.tr['smooth'].values[0]
            result['tr_inlet_fit'] = inlet.tr['fit'].values[0]
            result['tr_outlet_raw'] = outlet.tr['raw'].values[0]
            result['tr_outlet_smooth'] = outlet.tr['smooth'].values[0]
            result['tr_outlet_fit'] = outlet.tr['fit'].values[0]
        
        except Exception as e:
            result['error'] = f"Split signals: {str(e)}"
            return result
        
        # Step 4: RTD Analysis
        try:
            rtd = RTD(inlet, outlet, name=file_path.stem)
            
            result['tr_reactor_raw'] = rtd.tr['raw'].values[0]
            result['tr_reactor_smooth'] = rtd.tr['smooth'].values[0]
            result['tr_reactor_fit'] = rtd.tr['fit'].values[0]
        
        except Exception as e:
            result['error'] = f"RTD init: {str(e)}"
            return result
        
        # Step 5: Deconvolution
        try:
            rtd.compute_reactor_et(iterations=self.deconv_iterations)
            
            result['deconv_iterations'] = rtd.reactor_params['iterations']
            result['deconv_r2'] = rtd.reactor_params['r_squared']
            result['deconv_mean_original'] = rtd.reactor_params['mean_original']
            result['deconv_sigma_original'] = rtd.reactor_params['sigma_original']
            result['deconv_mean_shifted'] = rtd.reactor_params['mean_shifted']
            result['deconv_sigma_shifted'] = rtd.reactor_params['sigma_shifted']
            result['deconv_shift'] = rtd.reactor_params['shift']
        
        except Exception as e:
            result['error'] = f"Deconvolution: {str(e)}"
            return result
        
        # Step 6: Fit Skew-Normal
        try:
            fit_result = rtd.fit_reactor_skew_gaussian()
            
            if fit_result is not None:
                result['fit_mu'] = rtd.reactor_skew_params.get('mu', np.nan)
                result['fit_sigma'] = rtd.reactor_skew_params['sigma']
                result['fit_alpha'] = rtd.reactor_skew_params['alpha']
                result['fit_r2'] = rtd.reactor_skew_params['r_squared']
                result['fit_sigma_stderr'] = rtd.reactor_skew_params.get('sigma_stderr', np.nan)
                result['fit_alpha_stderr'] = rtd.reactor_skew_params.get('alpha_stderr', np.nan)
                result['fit_mu_stderr'] = rtd.reactor_skew_params.get('mu_stderr', np.nan)
                result['fit_fallback'] = rtd.reactor_skew_params.get('fallback', False)
                
                if 'mean_actual' in rtd.reactor_skew_params:
                    result['fit_mean_actual'] = rtd.reactor_skew_params['mean_actual']
                    result['fit_sigma_actual'] = rtd.reactor_skew_params['sigma_actual']
            else:
                result['error'] = "Fit failed"
                return result
        
        except Exception as e:
            result['error'] = f"Fit: {str(e)}"
            return result
        
        # Step 7: Save Plots (optional)
        if save_plots:
            try:
                self._save_plots(rtd, file_path.stem, plot_format)
                result['plots_saved'] = True
            except Exception as e:
                print(f"  ⚠️  Plot saving failed: {str(e)}")
                result['plots_saved'] = False
        
        result['status'] = 'success'
        result.pop('error', None)
        return result
    
    def _save_plots(self, rtd, name, plot_format):
        """Save plots for a single analysis."""
        import matplotlib.pyplot as plt
        
        plots_dir = self.folder / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Plot 1: Reactor E(θ)
        rtd.plot_reactor_et()
        plt.savefig(plots_dir / f"{name}_reactor_et.{plot_format}", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Skew-normal fit
        if hasattr(rtd, 'reactor_skew_params'):
            rtd.plot_reactor_skew_fit()
            plt.savefig(plots_dir / f"{name}_skew_fit.{plot_format}", dpi=300, bbox_inches='tight')
            plt.close()
        
        # Plot 3: All distributions
        rtd.plot_all_distributions()
        plt.savefig(plots_dir / f"{name}_all_distributions.{plot_format}", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _save_results(self, df_results):
        """Save results to Excel with multiple sheets."""
        output_path = self.folder / self.output_name
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Sheet 1: Main results
            df_results.to_excel(writer, sheet_name='Results', index=False)
            
            # Sheet 2: Summary statistics
            summary = self._compute_summary(df_results)
            summary.to_excel(writer, sheet_name='Summary')
            
            # Sheet 3: Failed files
            if self.failed_files:
                df_failed = pd.DataFrame(self.failed_files)
                df_failed.to_excel(writer, sheet_name='Failed', index=False)
            
            # Sheet 4: Processing info
            info = pd.DataFrame({
                'Parameter': ['Folder', 'Total files', 'Successful', 'Skipped', 'Failed',
                             'R² threshold', 'Deconv iterations', 'Auto mode', 'Date'],
                'Value': [str(self.folder), len(self.files), len(self.results),
                         len(self.skipped_files), len(self.failed_files),
                         self.r2_threshold, self.deconv_iterations, self.auto_mode,
                         datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
            })
            info.to_excel(writer, sheet_name='Info', index=False)
        
        print(f"\n✓ Results saved to: {output_path}")
    
    def _compute_summary(self, df):
        """Compute summary statistics."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        summary = pd.DataFrame({
            'mean': df[numeric_cols].mean(),
            'std': df[numeric_cols].std(),
            'min': df[numeric_cols].min(),
            'max': df[numeric_cols].max(),
            'median': df[numeric_cols].median(),
            'count': df[numeric_cols].count()
        })
        
        return summary
    
    def _print_summary(self):
        """Print processing summary."""
        print("\n" + "="*70)
        print("PROCESSING SUMMARY")
        print("="*70)
        print(f"Total files:      {len(self.files)}")
        print(f"Successful:       {len(self.results)} ({100*len(self.results)/len(self.files):.1f}%)")
        print(f"Skipped:          {len(self.skipped_files)}")
        print(f"Failed:           {len(self.failed_files)}")
        
        if self.skipped_files:
            print(f"\nSkipped files:")
            for f in self.skipped_files:
                print(f"  - {f}")
        
        if self.failed_files:
            print(f"\nFailed files:")
            for f in self.failed_files:
                print(f"  - {f['file']}: {f['error']}")
        
        print("="*70 + "\n")
    
    def export_data(self, rtd_name, export_format='csv'):
        """
        Export RTD data for a specific analysis.
        
        Parameters
        ----------
        rtd_name : str
            Name of the RTD (file stem)
        export_format : str, default='csv'
            Export format ('csv', 'excel')
        """
        # Find corresponding file
        file_path = None
        for f in self.files:
            if f.stem == rtd_name:
                file_path = f
                break
        
        if file_path is None:
            raise ValueError(f"File not found: {rtd_name}")
        
        # Reprocess to get RTD object
        detector = SignalDetection(file_path)
        detector.automatic_detection(r2_threshold=self.r2_threshold)
        detector.detect_stable_regions(signal="inlet")
        detector.detect_stable_regions(signal="outlet")
        inlet, outlet = detector.split_signals(plot=False)
        rtd = RTD(inlet, outlet, name=rtd_name)
        rtd.compute_reactor_et(iterations=self.deconv_iterations)
        rtd.fit_reactor_skew_gaussian()
        
        # Export
        export_dir = self.folder / "exports"
        export_dir.mkdir(exist_ok=True)
        
        if export_format == 'csv':
            # Export main RTD data
            rtd.df_et.to_csv(export_dir / f"{rtd_name}_rtd.csv", index=False)
            
            # Export inlet/outlet data
            inlet.df.to_csv(export_dir / f"{rtd_name}_inlet.csv", index=False)
            outlet.df.to_csv(export_dir / f"{rtd_name}_outlet.csv", index=False)
            
            print(f"✓ Data exported to {export_dir}:")
            print(f"  - {rtd_name}_rtd.csv")
            print(f"  - {rtd_name}_inlet.csv")
            print(f"  - {rtd_name}_outlet.csv")
        
        elif export_format == 'excel':
            output_path = export_dir / f"{rtd_name}_data.xlsx"
            
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                rtd.df_et.to_excel(writer, sheet_name='RTD', index=False)
                inlet.df.to_excel(writer, sheet_name='Inlet', index=False)
                outlet.df.to_excel(writer, sheet_name='Outlet', index=False)
                
                # Add parameters sheet
                params = pd.DataFrame({
                    'Parameter': list(rtd.reactor_params.keys()),
                    'Value': list(rtd.reactor_params.values())
                })
                params.to_excel(writer, sheet_name='Deconv_Params', index=False)
                
                if hasattr(rtd, 'reactor_skew_params'):
                    skew_params = pd.DataFrame({
                        'Parameter': list(rtd.reactor_skew_params.keys()),
                        'Value': list(rtd.reactor_skew_params.values())
                    })
                    skew_params.to_excel(writer, sheet_name='Fit_Params', index=False)
            
            print(f"✓ Data exported to {output_path}")
        
        else:
            raise ValueError(f"Unknown format: {export_format}")
        
        return rtd
    
    def plot_comparison(self, metric='fit_sigma', figsize=(12, 6)):
        """
        Plot comparison of a metric across all analyses.
        
        Parameters
        ----------
        metric : str, default='fit_sigma'
            Column name to plot
        figsize : tuple, default=(12, 6)
            Figure size
        """
        import matplotlib.pyplot as plt
        
        if not self.results:
            print("No results to plot")
            return
        
        df = pd.DataFrame(self.results)
        
        if metric not in df.columns:
            print(f"Metric '{metric}' not found. Available metrics:")
            print(df.columns.tolist())
            return
        
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(df))
        y = df[metric].values
        
        ax.bar(x, y, alpha=0.7, edgecolor='black')
        ax.set_xticks(x)
        ax.set_xticklabels(df['file'].values, rotation=45, ha='right')
        ax.set_ylabel(metric)
        ax.set_title(f'Comparison: {metric}')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add mean line
        mean_val = np.nanmean(y)
        ax.axhline(mean_val, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean = {mean_val:.4f}')
        ax.legend()
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def plot_correlation(self, x_metric='tr_reactor_fit', y_metric='fit_sigma', 
                        figsize=(8, 6)):
        """
        Plot correlation between two metrics.
        
        Parameters
        ----------
        x_metric : str, default='tr_reactor_fit'
            X-axis metric
        y_metric : str, default='fit_sigma'
            Y-axis metric
        figsize : tuple, default=(8, 6)
            Figure size
        """
        import matplotlib.pyplot as plt
        from scipy.stats import pearsonr
        
        if not self.results:
            print("No results to plot")
            return
        
        df = pd.DataFrame(self.results)
        
        if x_metric not in df.columns or y_metric not in df.columns:
            print(f"Metrics not found. Available metrics:")
            print(df.columns.tolist())
            return
        
        # Remove NaN values
        mask = ~(df[x_metric].isna() | df[y_metric].isna())
        x = df.loc[mask, x_metric].values
        y = df.loc[mask, y_metric].values
        labels = df.loc[mask, 'file'].values
        
        if len(x) < 2:
            print("Not enough data points for correlation")
            return
        
        # Compute correlation
        r, p = pearsonr(x, y)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.scatter(x, y, s=100, alpha=0.6, edgecolors='black')
        
        # Add labels
        for i, label in enumerate(labels):
            ax.annotate(label, (x[i], y[i]), fontsize=8, alpha=0.7,
                       xytext=(5, 5), textcoords='offset points')
        
        # Add regression line
        z = np.polyfit(x, y, 1)
        p_fit = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p_fit(x_line), 'r--', linewidth=2, alpha=0.7,
                label=f'y = {z[0]:.4f}x + {z[1]:.4f}')
        
        ax.set_xlabel(x_metric)
        ax.set_ylabel(y_metric)
        ax.set_title(f'Correlation: {x_metric} vs {y_metric}\n'
                    f'r = {r:.3f}, p = {p:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig, r, p
    
    def get_statistics(self, metrics=None):
        """
        Get statistics for specified metrics.
        
        Parameters
        ----------
        metrics : list of str, optional
            Metrics to compute statistics for (default: all numeric)
        
        Returns
        -------
        pd.DataFrame
            Statistics table
        """
        if not self.results:
            print("No results available")
            return None
        
        df = pd.DataFrame(self.results)
        
        if metrics is None:
            metrics = df.select_dtypes(include=[np.number]).columns.tolist()
        
        stats = pd.DataFrame({
            metric: {
                'count': df[metric].count(),
                'mean': df[metric].mean(),
                'std': df[metric].std(),
                'min': df[metric].min(),
                '25%': df[metric].quantile(0.25),
                '50%': df[metric].median(),
                '75%': df[metric].quantile(0.75),
                'max': df[metric].max(),
                'cv%': 100 * df[metric].std() / df[metric].mean() if df[metric].mean() != 0 else np.nan
            }
            for metric in metrics
        }).T
        
        return stats
    
    def filter_results(self, **criteria):
        """
        Filter results based on criteria.
        
        Parameters
        ----------
        **criteria : dict
            Filtering criteria (e.g., fit_r2_min=0.95, tr_reactor_fit_max=100)
        
        Returns
        -------
        pd.DataFrame
            Filtered results
        
        Examples
        --------
        >>> wf.filter_results(fit_r2_min=0.95, deconv_r2_min=0.98)
        >>> wf.filter_results(tr_reactor_fit_max=50, fit_sigma_max=0.2)
        """
        if not self.results:
            print("No results available")
            return None
        
        df = pd.DataFrame(self.results)
        mask = pd.Series([True] * len(df))
        
        for key, value in criteria.items():
            if key.endswith('_min'):
                col = key[:-4]
                if col in df.columns:
                    mask &= df[col] >= value
                else:
                    print(f"Warning: column '{col}' not found")
            
            elif key.endswith('_max'):
                col = key[:-4]
                if col in df.columns:
                    mask &= df[col] <= value
                else:
                    print(f"Warning: column '{col}' not found")
            
            elif key.endswith('_eq'):
                col = key[:-3]
                if col in df.columns:
                    mask &= df[col] == value
                else:
                    print(f"Warning: column '{col}' not found")
        
        filtered = df[mask]
        print(f"Filtered: {len(filtered)}/{len(df)} results")
        
        return filtered

    def _create_plots(self, rtd: RTD, output_folder: Path):
        """Create and save all plots for an RTD analysis."""
        base_name = rtd.file_path.stem
        
        # Plot 1: Raw data with baseline and peaks
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(rtd.time, rtd.concentration, 'b-', label='Raw data', linewidth=1.5)
        ax1.axhline(y=rtd.baseline, color='r', linestyle='--', label=f'Baseline: {rtd.baseline:.3f}')
        
        if rtd.start_idx is not None and rtd.end_idx is not None:
            ax1.axvline(x=rtd.time[rtd.start_idx], color='g', linestyle='--', 
                    label=f'Start: {rtd.time[rtd.start_idx]:.2f}s')
            ax1.axvline(x=rtd.time[rtd.end_idx], color='orange', linestyle='--', 
                    label=f'End: {rtd.time[rtd.end_idx]:.2f}s')
        
        if rtd.peak_idx is not None:
            ax1.plot(rtd.time[rtd.peak_idx], rtd.concentration[rtd.peak_idx], 
                    'r*', markersize=15, label=f'Peak: {rtd.time[rtd.peak_idx]:.2f}s')
        
        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel('Concentration', fontsize=12)
        ax1.set_title(f'RTD Analysis - {base_name}', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        plot1_path = output_folder / f"{base_name}_raw_analysis.png"
        plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
        plt.close(fig1)  # Fermer la figure
        
        # Plot 2: Normalized E(t) curve
        if rtd.time_normalized is not None and rtd.E_t is not None:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            ax2.plot(rtd.time_normalized, rtd.E_t, 'b-', linewidth=2, label='E(t)')
            ax2.axvline(x=rtd.mean_residence_time, color='r', linestyle='--', 
                    label=f'Mean τ: {rtd.mean_residence_time:.2f}')
            
            ax2.set_xlabel('Normalized Time', fontsize=12)
            ax2.set_ylabel('E(t)', fontsize=12)
            ax2.set_title(f'Residence Time Distribution - {base_name}', 
                        fontsize=14, fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plot2_path = output_folder / f"{base_name}_E_curve.png"
            plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
            plt.close(fig2)  # Fermer la figure
        
        # Plot 3: Summary with all key metrics
        if rtd.time_normalized is not None and rtd.E_t is not None:
            fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16, 6))
            
            # Left: E(t) with metrics
            ax3a.plot(rtd.time_normalized, rtd.E_t, 'b-', linewidth=2)
            ax3a.axvline(x=rtd.mean_residence_time, color='r', linestyle='--', 
                        label=f'Mean: {rtd.mean_residence_time:.2f}')
            ax3a.set_xlabel('Normalized Time', fontsize=12)
            ax3a.set_ylabel('E(t)', fontsize=12)
            ax3a.set_title('RTD Curve', fontsize=12, fontweight='bold')
            ax3a.legend()
            ax3a.grid(True, alpha=0.3)
            
            # Right: Metrics table
            ax3b.axis('off')
            metrics_text = f"""
            RTD ANALYSIS SUMMARY
            {'='*40}
            
            File: {base_name}
            
            TIMING:
            • Peak time: {rtd.time[rtd.peak_idx]:.2f} s
            • Start time: {rtd.time[rtd.start_idx]:.2f} s
            • End time: {rtd.time[rtd.end_idx]:.2f} s
            • Duration: {rtd.time[rtd.end_idx] - rtd.time[rtd.start_idx]:.2f} s
            
            RTD PARAMETERS:
            • Mean residence time: {rtd.mean_residence_time:.3f}
            • Variance: {rtd.variance:.3f}
            • Skewness: {rtd.skewness:.3f}
            
            DETECTION:
            • Baseline: {rtd.baseline:.4f}
            • Peak concentration: {rtd.concentration[rtd.peak_idx]:.4f}
            """
            
            ax3b.text(0.1, 0.5, metrics_text, fontsize=10, family='monospace',
                    verticalalignment='center')
            
            plot3_path = output_folder / f"{base_name}_summary.png"
            plt.savefig(plot3_path, dpi=300, bbox_inches='tight')
            plt.close(fig3)  # Fermer la figure
        
        print(f"  ✓ Plots saved to: {output_folder}")

    def __repr__(self):
        status = f"{len(self.results)} analyzed" if self.results else "not run"
        return (f"Workflow(folder='{self.folder.name}', "
                f"files={len(self.files)}, {status})")


# ========== USAGE EXAMPLES ==========

if __name__ == "__main__":
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    RTD BATCH ANALYSIS WORKFLOW                       ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    # Example 1: Basic batch analysis
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Batch Analysis")
    print("="*70)
    
    folder = r"C:\Users\u973541\OneDrive - Syngenta\Python\RTD\Input files\Corning_LF"  # Replace with your folder path
    
    # Create workflow
    wf = Workflow(
        folder_path=folder,
        output_name="RTD_results_Ta_coil.xlsx",
        r2_threshold=0.99,
        deconv_iterations=50,
        auto_mode=True
    )
    
    # Run analysis
    results = wf.run(save_plots=True, plot_format='png')
    
    # Display results
    if results is not None:
        print("\n" + "="*70)
        print("RESULTS PREVIEW")
        print("="*70)
        print(results[['file', 'tr_reactor_fit', 'fit_sigma', 'fit_alpha', 
                      'deconv_r2', 'fit_r2']].head())
    
    # Example 2: Get statistics
    print("\n" + "="*70)
    print("EXAMPLE 2: Statistics")
    print("="*70)
    
    stats = wf.get_statistics(metrics=['tr_reactor_fit', 'fit_sigma', 'fit_alpha'])
    if stats is not None:
        print(stats)
    
    # Example 3: Filter results
    print("\n" + "="*70)
    print("EXAMPLE 3: Filter Results")
    print("="*70)
    
    filtered = wf.filter_results(
        fit_r2_min=0.95,
        deconv_r2_min=0.98,
        fit_sigma_max=0.3
    )
    
    if filtered is not None:
        print(filtered[['file', 'fit_sigma', 'fit_r2', 'deconv_r2']])
    
    # Example 4: Plot comparisons
    print("\n" + "="*70)
    print("EXAMPLE 4: Visualizations")
    print("="*70)
    
    # Bar plot
    wf.plot_comparison(metric='fit_sigma')
    
    # Correlation plot
    fig, r, p = wf.plot_correlation(
        x_metric='tr_reactor_fit',
        y_metric='fit_sigma'
    )
    print(f"Correlation: r={r:.3f}, p={p:.4f}")
    
    # Example 5: Export specific data
    print("\n" + "="*70)
    print("EXAMPLE 5: Export Data")
    print("="*70)
    
    if results is not None and len(results) > 0:
        # Export first successful analysis
        first_file = results.iloc[0]['file'].replace('.txt', '')
        rtd = wf.export_data(first_file, export_format='excel')
        print(f"Exported data for: {first_file}")
    
    # Example 6: Advanced workflow with custom settings
    print("\n" + "="*70)
    print("EXAMPLE 6: Advanced Workflow")
    print("="*70)
    
    wf_advanced = Workflow(
        folder_path=folder,
        output_name="RTD_advanced.xlsx",
        r2_threshold=0.90,  # Lower threshold
        deconv_iterations=100,  # More iterations
        auto_mode=False  # Manual mode for failed detections
    )
    
    # Run with different settings
    # results_advanced = wf_advanced.run(save_plots=True, plot_format='pdf')
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                         WORKFLOW COMPLETE                            ║
╚══════════════════════════════════════════════════════════════════════╝

TYPICAL WORKFLOW:
-----------------
1. Create workflow:
   wf = Workflow("my_data_folder", r2_threshold=0.95, deconv_iterations=50)

2. Run batch analysis:
   results = wf.run(save_plots=True, plot_format='png')

3. Explore results:
   - View statistics: wf.get_statistics()
   - Filter results: wf.filter_results(fit_r2_min=0.95)
   - Plot comparisons: wf.plot_comparison('fit_sigma')
   - Plot correlations: wf.plot_correlation('tr_reactor_fit', 'fit_sigma')

4. Export specific data:
   rtd = wf.export_data('filename', export_format='excel')

OUTPUT FILES:
-------------
- RTD_results.xlsx: Main results with multiple sheets
  * Results: All analysis results
  * Summary: Statistical summary
  * Failed: Failed files with error messages
  * Info: Processing parameters

- plots/ folder (if save_plots=True):
  * {filename}_reactor_et.png
  * {filename}_skew_fit.png
  * {filename}_all_distributions.png

- exports/ folder (when using export_data):
  * {filename}_data.xlsx or .csv files
""")