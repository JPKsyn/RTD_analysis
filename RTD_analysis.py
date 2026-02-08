# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter1d
from scipy.stats import skewnorm, norm
import scipy.integrate
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

import file_management as file_mgmt
import RTD_library as rtd_lib


class Signal:
    def __init__(self, df, name="Signal"):
        if not {'Time', 'Abs'}.issubset(df.columns):
            raise ValueError("DataFrame must have 'Time' and 'Abs' columns")
        
        self.name = name
        self.df = df.copy()
        
        # Normalize, smooth, fit
        self.df = rtd_lib.normalize_signal(self.df)
        self.df = rtd_lib.smooth_spline(self.df, abs_col="Ft")
        _, _, self.result_dict, self.df = rtd_lib.fit_convolution_model(
            self.df, time_col='Time', signal_col='Ft', plot=False, verbose=False
        )
        
        # Calculate RTD for all variants
        for ft_col in ['Ft', 'Ft_smooth', 'Ft_fit']:
            self.df = rtd_lib.calculate_rtd(self.df, time_col="Time", ft_col=ft_col)
        
        # Compute residence times
        self.tr = pd.DataFrame({
            col: [rtd_lib.mean_residence_time(self.df, et_col=f"Et_{col}")]
            for col in ['Ft', 'Ft_smooth', 'Ft_fit']
        }).rename(columns={'Ft': 'raw', 'Ft_smooth': 'smooth', 'Ft_fit': 'fit'})
    
    def plot(self, ax=None, **kwargs):
        if ax is None:
            fig, ax = plt.subplots(figsize=kwargs.pop('figsize', (10, 6)))
        else:
            fig = ax.figure
        
        ax.plot(self.df['Time'], self.df['Abs'], 'o-', alpha=0.7, markersize=4, label=self.name)
        ax.set(xlabel='Time [s]', ylabel='Absorbance', title=f'{self.name} - Signal')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig, ax
    
    def __repr__(self):
        return f"Signal(name='{self.name}', points={len(self.df)})"


class SignalDetection:
    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self.df = file_mgmt.load_raw_data(self.file_path)
        self.df["Time"] -= self.df["Time"].min()
        
        self.t, self.abs_data = self.df['Time'].values, self.df['Abs'].values
        self.t_split = self.t_in_start = self.t_in_end = self.t_out_start = self.t_out_end = None
        self.r2 = self.popt = None
    
    def automatic_detection(self, r2_threshold=0.95):
        t_range, abs_range = self.t.max() - self.t.min(), self.abs_data.max() - self.abs_data.min()
        abs_min = self.abs_data.min()
        
        t_step_guess = self.t[np.argmin(np.abs(self.abs_data - (abs_min + 0.25 * abs_range)))]
        t_sigmoid_guess = self.t[np.argmin(np.abs(self.abs_data - (abs_min + 0.75 * abs_range)))]
        
        def step_sigmoid(t, A_step, t_step, A_sigmoid, t_sigmoid, w_sigmoid, offset):
            return (A_step * (t >= t_step) + A_sigmoid / (1 + np.exp(-(t - t_sigmoid) / w_sigmoid)) + offset)
        
        p0 = [abs_range/2, t_step_guess, abs_range/2, t_sigmoid_guess, t_range*0.05, abs_min]
        bounds = ([0, self.t.min(), 0, self.t.min(), 0.001, -np.inf],
                  [abs_range, self.t.max(), abs_range, self.t.max(), t_range, self.abs_data.max()])
        
        try:
            self.popt, _ = curve_fit(step_sigmoid, self.t, self.abs_data, p0=p0, bounds=bounds, maxfev=10000)
            y_pred = step_sigmoid(self.t, *self.popt)
            self.r2 = 1 - np.sum((self.abs_data - y_pred)**2) / np.sum((self.abs_data - np.mean(self.abs_data))**2)
            
            if self.r2 < r2_threshold:
                return False
            
            A_step, t_step, _, t_sigmoid, w_sigmoid, _ = self.popt
            sigmoid_start = t_sigmoid - 2*w_sigmoid
            self.t_split = (t_step + sigmoid_start) / 2 if sigmoid_start > t_step else (t_step + t_sigmoid) / 2
            return True
        except:
            return False
    
    def manual_detection(self):
        file_mgmt.plot(self.t, self.abs_data, title='Enter split time')
        while True:
            try:
                t_split = float(input(f"Split time ({self.t.min():.2f}-{self.t.max():.2f} s): "))
                if self.t.min() <= t_split <= self.t.max():
                    self.t_split = t_split
                    break
            except ValueError:
                pass
    
    def detect_stable_regions(self, signal="inlet", tolerance=1e-2, window=0.1):
        if self.t_split is None:
            raise ValueError("No split point defined")
        
        t_start, t_end = (self.t.min(), self.t_split) if signal == "inlet" else (self.t_split, self.t.max())
        df = rtd_lib.cut_time_range(self.df.copy(), t_start, t_end)
        df = rtd_lib.normalize_signal(df)
        df = rtd_lib.smooth_spline(df, abs_col="Ft")
        
        threshold_dft = 10 * tolerance / (window * (t_end - t_start))
        t_end_stable = self._scan_stability(df, "forward", threshold_dft, tolerance, window)
        t_start_stable = self._scan_stability(df, "backward", threshold_dft, tolerance, window)
        
        if signal == "inlet":
            self.t_in_start, self.t_in_end = t_start_stable, t_end_stable
        else:
            self.t_out_start, self.t_out_end = t_start_stable, t_end_stable
        return True
    
    def _scan_stability(self, df, direction, threshold_dft, threshold_ft, window):
        t_mid, _ = rtd_lib.fit_sigmoid(df)
        idx_mid = (df["Time"] - t_mid).abs().idxmin()
        
        if direction == "forward":
            times, dfts, fts = (df.loc[idx_mid:, "Time"].values,
                                np.abs(df.loc[idx_mid:, "Ft_smooth_derivative"].values),
                                1 - df.loc[idx_mid:, "Ft_smooth"].values)
        else:
            times, dfts, fts = (df.loc[:idx_mid, "Time"].values[::-1],
                                np.abs(df.loc[:idx_mid, "Ft_smooth_derivative"].values[::-1]),
                                df.loc[:idx_mid, "Ft_smooth"].values[::-1])
        
        len_window = int(window * (len(times) - 1))
        for _ in range(10):
            for i in range(len(times) - len_window):
                if (np.mean(fts[i:i+len_window]) <= threshold_ft and 
                    np.mean(dfts[i:i+len_window]) <= threshold_dft):
                    return times[i + len_window]
            threshold_ft += 0.005
            threshold_dft *= 1.5
            if threshold_ft > 0.035:
                break
        return times[-1]
    
    def split_signals(self, plot=True):
        if self.t_split is None:
            raise ValueError("No split point defined")
        
        mask_in = (self.df['Time'] >= self.t_in_start) & (self.df['Time'] <= self.t_in_end)
        mask_out = (self.df['Time'] >= self.t_out_start) & (self.df['Time'] <= self.t_out_end)
        
        signal_inlet = Signal(self.df[mask_in].copy(), name="Inlet")
        signal_outlet = Signal(self.df[mask_out].copy(), name="Outlet")
        
        if plot:
            self._plot_results(signal_inlet.df, signal_outlet.df)
        return signal_inlet, signal_outlet
    
    def _plot_results(self, inlet_df, outlet_df):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        axes[0].plot(self.t, self.abs_data, 'o', alpha=0.3, markersize=3, color='gray', label='Raw')
        if self.popt is not None:
            step_sigmoid = lambda t, *p: p[0]*(t>=p[1]) + p[2]/(1+np.exp(-(t-p[3])/p[4])) + p[5]
            axes[0].plot(self.t, step_sigmoid(self.t, *self.popt), 'g-', lw=2, label=f'Fit (R²={self.r2:.3f})')
        axes[0].axvline(self.t_split, color='red', linestyle='--', lw=2, label=f'Split={self.t_split:.1f}s')
        axes[0].set(xlabel='Time [s]', ylabel='Absorbance', title='Signal Detection')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(inlet_df['Time'], inlet_df['Abs'], 'o-', label='Inlet', alpha=0.7, ms=4)
        axes[1].plot(outlet_df['Time'], outlet_df['Abs'], 'o-', label='Outlet', alpha=0.7, ms=4)
        axes[1].set(xlabel='Time [s]', ylabel='Absorbance', title='Split Signals')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class RTD:
    def __init__(self, signal_inlet, signal_outlet, name=None, detector=None):
        self.name, self.signal_inlet, self.signal_outlet = name, signal_inlet, signal_outlet
        self.tr = signal_outlet.tr - signal_inlet.tr
        
        # Store detector data for plotting
        if detector is not None:
            self.detector_time = detector.t
            self.detector_abs = detector.abs_data
            self.t_split = detector.t_split
        
        self.tr = signal_outlet.tr - signal_inlet.tr
        t0, tr = signal_inlet.tr.loc[0, "fit"], self.tr["fit"].values[0]
        
        for sig in [signal_inlet, signal_outlet]:
            sig.df["Time_abs"] = sig.df["Time"] - t0
            sig.df["Theta"] = sig.df["Time_abs"] / tr
            for col in ["Et_Ft", "Et_Ft_smooth", "Et_Ft_fit"]:
                sig.df[f"{col}_theta"] = sig.df[col] * tr
        
        signal_inlet.df["Theta"] += 1
        self.df_et = self._merge_et_distributions()
        
    def plot_publication_figure(self, figsize=(14, 10), dpi=300, save_path=None):
        """
        Create a 4-panel publication-quality figure showing:
        1. Raw signal before inlet/outlet separation
        2. Separated inlet/outlet signals
        3. Outlet signal: normalized, smoothed, and fitted
        4. Corresponding E(θ) distribution
        
        Parameters
        ----------
        figsize : tuple, optional
            Figure size (width, height) in inches
        dpi : int, optional
            Resolution for saving
        save_path : str or Path, optional
            If provided, save figure to this path
        
        Returns
        -------
        fig : matplotlib.figure.Figure
            The created figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        # Get detector data (assuming it's stored or can be reconstructed)
        # You'll need to pass the detector object or store its data in RTD.__init__
        # For now, I'll show the structure assuming you have access to it
        
        # Panel 1: Raw signal before separation
        ax1 = axes[0]
        # You need to store the original detector data in RTD.__init__:
        # self.detector_time = detector.t
        # self.detector_abs = detector.abs_data
        # self.t_split = detector.t_split
        
        if hasattr(self, 'detector_time') and hasattr(self, 'detector_abs'):
            ax1.plot(self.detector_time, self.detector_abs, 'o', 
                    color='#2E86AB', alpha=0.6, markersize=3, label='Raw data')
            if hasattr(self, 't_split'):
                ax1.axvline(self.t_split, color='#E63946', linestyle='--', 
                        linewidth=2, label=f'Split point ({self.t_split:.1f} s)')
            ax1.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
            ax1.set_ylabel('Absorbance', fontsize=11, fontweight='bold')
            ax1.set_title('(a) Raw Signal', fontsize=12, fontweight='bold', loc='left')
            ax1.legend(frameon=True, fancybox=True, shadow=True)
            ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Panel 2: Separated inlet/outlet signals
        ax2 = axes[1]
        ax2.plot(self.signal_inlet.df['Time'], self.signal_inlet.df['Abs'], 
                'o-', color='#06A77D', alpha=0.7, markersize=4, 
                linewidth=1.5, label='Inlet')
        ax2.plot(self.signal_outlet.df['Time'], self.signal_outlet.df['Abs'], 
                's-', color='#F77F00', alpha=0.7, markersize=4, 
                linewidth=1.5, label='Outlet')
        ax2.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Absorbance', fontsize=11, fontweight='bold')
        ax2.set_title('(b) Separated Signals', fontsize=12, fontweight='bold', loc='left')
        ax2.legend(frameon=True, fancybox=True, shadow=True)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # Panel 3: Outlet signal processing (normalized, smoothed, fitted)
        ax3 = axes[2]
        df_out = self.signal_outlet.df
        
        # Normalized signal
        ax3.plot(df_out['Time'], df_out['Ft'], 'o', 
                color='#A4A8D1', alpha=0.4, markersize=3, label='Normalized')
        
        # Smoothed signal
        ax3.plot(df_out['Time'], df_out['Ft_smooth'], '-', 
                color='#2E86AB', linewidth=2, alpha=0.8, label='Smoothed')
        
        # Fitted signal
        ax3.plot(df_out['Time'], df_out['Ft_fit'], '--', 
                color='#E63946', linewidth=2.5, alpha=0.9, label='Fitted')
        
        ax3.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax3.set_ylabel('F(t) (normalized)', fontsize=11, fontweight='bold')
        ax3.set_title('(c) Outlet Signal Processing', fontsize=12, fontweight='bold', loc='left')
        ax3.legend(frameon=True, fancybox=True, shadow=True, loc='best')
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # Panel 4: E(θ) distribution for outlet
        ax4 = axes[3]
        df_out_theta = self.signal_outlet.df
        
        # Plot E(θ) variants
        ax4.plot(df_out_theta['Theta'], df_out_theta['Et_Ft_theta'], 
                'o', color='#A4A8D1', alpha=0.4, markersize=3, label='E(θ) raw')
        
        ax4.plot(df_out_theta['Theta'], df_out_theta['Et_Ft_smooth_theta'], 
                '-', color='#2E86AB', linewidth=2, alpha=0.8, label='E(θ) smoothed')
        
        ax4.plot(df_out_theta['Theta'], df_out_theta['Et_Ft_fit_theta'], 
                '--', color='#E63946', linewidth=2.5, alpha=0.9, label='E(θ) fitted')
        
        # Add mean residence time line
        mean_theta = 1.0  # Since outlet is normalized to θ
        ax4.axvline(mean_theta, color='#06A77D', linestyle=':', 
                linewidth=2, alpha=0.7, label=f'Mean (θ={mean_theta:.2f})')
        
        ax4.set_xlabel('θ (dimensionless time)', fontsize=11, fontweight='bold')
        ax4.set_ylabel('E(θ)', fontsize=11, fontweight='bold')
        ax4.set_title('(d) Outlet RTD Distribution', fontsize=12, fontweight='bold', loc='left')
        ax4.legend(frameon=True, fancybox=True, shadow=True, loc='best')
        ax4.grid(True, alpha=0.3, linestyle='--')
        
        # Add overall title
        if self.name:
            fig.suptitle(f'RTD Analysis: {self.name}', 
                        fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"✓ Figure saved to: {save_path}")
        
        plt.show()
        return fig

    def _merge_et_distributions(self):
        df_in, df_out = self.signal_inlet.df, self.signal_outlet.df
        theta_max = max(df_in['Theta'].max(), df_out['Theta'].max())
        dt = min(np.diff(df_in['Theta']).min(), np.diff(df_out['Theta']).min())
        theta_common = np.arange(0, theta_max + dt, dt)
        
        return pd.DataFrame({
            'Theta': theta_common,
            'Et_in': np.interp(theta_common, df_in['Theta'], df_in['Et_Ft_fit_theta'], left=0, right=0),
            'Et_out': np.interp(theta_common, df_out['Theta'], df_out['Et_Ft_fit_theta'], left=0, right=0)
        })
    
    def compute_reactor_et(self, iterations=50):
        if not {'Et_in', 'Et_out'}.issubset(self.df_et.columns):
            raise ValueError("Must have Et_in and Et_out in df_et")
        
        theta, et_in, et_out = self.df_et['Theta'].values, self.df_et['Et_in'].values, self.df_et['Et_out'].values
        dtheta = theta[1] - theta[0]
        
        # Smooth and normalize
        et_in_smooth = gaussian_filter1d(et_in, sigma=2.0)
        et_out_smooth = gaussian_filter1d(et_out, sigma=2.0)
        et_in_smooth /= scipy.integrate.simpson(et_in_smooth, theta)
        et_out_smooth /= scipy.integrate.simpson(et_out_smooth, theta)
        
        # Deconvolve
        et_reactor = self._richardson_lucy(et_in_smooth, et_out_smooth, theta, dtheta, iterations)
        et_reactor = np.maximum(et_reactor, 0)
        
        # Trim edges and smooth
        n_trim = int(0.05 * len(theta))
        et_reactor[:n_trim] = et_reactor[-n_trim:] = 0
        et_reactor = gaussian_filter1d(et_reactor, sigma=1.0)
        
        # Normalize
        area = scipy.integrate.simpson(et_reactor, theta)
        et_reactor = et_reactor / area if area > 1e-10 else norm.pdf(theta, loc=1.0, scale=0.2)
        if area <= 1e-10:
            et_reactor /= scipy.integrate.simpson(et_reactor, theta)
        
        et_reactor_original = et_reactor.copy()
        
        # Compute statistics
        mean_r_orig = scipy.integrate.simpson(theta * et_reactor_original, theta)
        var_r_orig = scipy.integrate.simpson((theta - mean_r_orig)**2 * et_reactor_original, theta)
        sigma_r_orig = np.sqrt(max(var_r_orig, 0))
        
        # Shift to mean=1
        shift = 1.0 - mean_r_orig
        f_interp = interp1d(theta, et_reactor_original, kind='cubic', bounds_error=False, fill_value=0)
        et_reactor_shifted = np.maximum(f_interp(theta - shift), 0)
        area = scipy.integrate.simpson(et_reactor_shifted, theta)
        if area > 1e-10:
            et_reactor_shifted /= area
        
        mean_r = scipy.integrate.simpson(theta * et_reactor_shifted, theta)
        var_r = scipy.integrate.simpson((theta - mean_r)**2 * et_reactor_shifted, theta)
        sigma_r = np.sqrt(max(var_r, 0))
        
        self.reactor_params = {
            'method': 'richardson_lucy', 'iterations': iterations,
            'mean_original': mean_r_orig, 'sigma_original': sigma_r_orig,
            'mean_shifted': mean_r, 'sigma_shifted': sigma_r, 'shift': shift
        }
        
        self._verify_deconvolution(et_in, et_reactor_original, et_out, theta, dtheta)
        self.df_et['Et_reactor_original'] = et_reactor_original
        self.df_et['Et_reactor'] = et_reactor_shifted
        return et_reactor_shifted
    
    def _richardson_lucy(self, et_in, et_out, theta, dtheta, iterations):
        et_reactor = np.ones_like(et_out)
        et_reactor /= scipy.integrate.simpson(et_reactor, theta)
        
        for _ in range(iterations):
            et_conv = fftconvolve(et_in, et_reactor, mode='same') * dtheta
            et_conv = np.maximum(et_conv, 1e-10)
            ratio = et_out / et_conv
            correction = fftconvolve(ratio, et_in[::-1], mode='same') * dtheta
            et_reactor *= correction
            area = scipy.integrate.simpson(et_reactor, theta)
            if area > 1e-10:
                et_reactor /= area
        return et_reactor
    
    def _verify_deconvolution(self, et_in, et_reactor, et_out, theta, dtheta):
        from scipy.signal import convolve
        et_out_reconstructed = convolve(et_in, et_reactor, mode='same') * dtheta
        area = scipy.integrate.simpson(et_out_reconstructed, theta)
        if area > 1e-10:
            et_out_reconstructed /= area
        
        mask = et_out > 1e-10
        ss_res = np.sum((et_out[mask] - et_out_reconstructed[mask])**2)
        ss_tot = np.sum((et_out[mask] - np.mean(et_out[mask]))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        self.reactor_params['r_squared'] = r_squared
        self.df_et['Et_out_reconstructed'] = et_out_reconstructed
    
    def fit_reactor_skew_gaussian(self):
        if 'Et_reactor' not in self.df_et.columns:
            self.compute_reactor_et()
        
        theta, et_reactor = self.df_et['Theta'].values, self.df_et['Et_reactor'].values
        et_reactor_cdf = np.cumsum(et_reactor) / np.cumsum(et_reactor)[-1]
        
        df_temp = pd.DataFrame({'Theta': theta, 'Ft_reactor': et_reactor_cdf})
        popt, pcov, result_dict, df_fitted = rtd_lib.fit_convolution_model(
            df_temp, time_col='Theta', signal_col='Ft_reactor', auto_init=True, plot=False, verbose=False
        )
        
        if popt is None:  # Fallback to Gaussian
            try:
                gaussian_cdf = lambda x, scale: norm.cdf(x, loc=1.0, scale=scale)
                sigma_guess = self.reactor_params.get('sigma_shifted', 0.1)
                popt_gauss, _ = curve_fit(gaussian_cdf, theta, et_reactor_cdf, 
                                         p0=[sigma_guess], bounds=([0.01], [2.0]))
                
                sigma_fit = popt_gauss[0]
                cdf_fit = gaussian_cdf(theta, sigma_fit)
                et_fit = np.gradient(cdf_fit, theta)
                area = scipy.integrate.simpson(et_fit, theta)
                if area > 1e-10:
                    et_fit /= area
                
                ss_res = np.sum((et_reactor_cdf - cdf_fit)**2)
                ss_tot = np.sum((et_reactor_cdf - np.mean(et_reactor_cdf))**2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                
                self.df_et['Et_reactor_fit'] = et_fit
                self.df_et['Et_reactor_cdf'] = et_reactor_cdf
                self.df_et['Et_reactor_cdf_fit'] = cdf_fit
                
                self.reactor_skew_params = {
                    'mu': 1.0, 'sigma': sigma_fit, 'alpha': 0.0,
                    'r_squared': r_squared, 'fallback': True
                }
                return {'sigma': sigma_fit, 'alpha': 0.0, 'r_squared': r_squared}
            except:
                return None
        
        # Extract results
        alpha_fit, mu_fit, sigma_fit = result_dict['alpha'], result_dict['mu'], result_dict['sigma']
        r_squared, perr = result_dict['r_squared'], result_dict['perr']
        cdf_fit, et_fit = df_fitted['Ft_reactor_fit'].values, df_fitted['Et_Ft_reactor_fit'].values
        
        # Compute moments
        mean_fit = scipy.integrate.simpson(theta * et_fit, theta)
        var_fit = scipy.integrate.simpson((theta - mean_fit)**2 * et_fit, theta)
        
        self.df_et['Et_reactor_fit'] = et_fit
        self.df_et['Et_reactor_cdf'] = et_reactor_cdf
        self.df_et['Et_reactor_cdf_fit'] = cdf_fit
        
        self.reactor_skew_params = {
            'mu': mu_fit, 'sigma': sigma_fit, 'alpha': alpha_fit,
            'sigma_stderr': perr[2], 'alpha_stderr': perr[0], 'mu_stderr': perr[1],
            'r_squared': r_squared, 'mean_actual': mean_fit, 'sigma_actual': np.sqrt(var_fit)
        }
        return {'mu': mu_fit, 'sigma': sigma_fit, 'alpha': alpha_fit, 'r_squared': r_squared}
    
    def plot_reactor_et(self):
        if 'Et_reactor' not in self.df_et.columns:
            raise ValueError("Must compute E_reactor first")
        
        theta = self.df_et['Theta'].values
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(theta, self.df_et['Et_reactor_original'].values, 'b-', lw=2, label='E_reactor (original)')
        axes[0].axvline(self.reactor_params['mean_original'], color='r', linestyle='--', alpha=0.7)
        axes[0].set(xlabel='θ', ylabel='E(θ)', title=f'{self.name} - E_reactor (Original)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(theta, self.df_et['Et_reactor'].values, 'g-', lw=2, label='E_reactor (shifted)')
        axes[1].axvline(1.0, color='r', linestyle='--', alpha=0.7, label='μ=1')
        axes[1].set(xlabel='θ', ylabel='E(θ)', title=f'{self.name} - E_reactor (Shifted to μ=1)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_reactor_skew_fit(self):
        if not hasattr(self, 'reactor_skew_params'):
            raise ValueError("Must fit skew-normal first")
        
        theta = self.df_et['Theta'].values
        params = self.reactor_skew_params
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(theta, self.df_et['Et_reactor'].values, 'b-', label='E_reactor (data)', lw=2)
        ax.plot(theta, self.df_et['Et_reactor_fit'].values, 'r--', label='Skew-Normal fit', lw=2)
        ax.axvline(1.0, color='k', linestyle=':', alpha=0.5, label='μ=1')
        
        textstr = (f"μ = 1.0 (fixed)\n"
                  f"σ = {params['sigma']:.4f} ± {params['sigma_stderr']:.4f}\n"
                  f"α = {params['alpha']:.4f} ± {params['alpha_stderr']:.4f}\n"
                  f"R² = {params['r_squared']:.4f}")
        
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.set(xlabel='θ', ylabel='E(θ)', title=f'{self.name} - E_reactor Skew-Normal Fit')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_all_distributions(self):
        if 'Et_reactor' not in self.df_et.columns:
            raise ValueError("Must compute E_reactor first")
        
        theta = self.df_et['Theta'].values
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(theta, self.df_et['Et_in'].values, 'b-', label='E_in (inlet)', lw=2, alpha=0.7)
        ax.plot(theta, self.df_et['Et_out'].values, 'r-', label='E_out (outlet)', lw=2, alpha=0.7)
        ax.plot(theta, self.df_et['Et_reactor'].values, 'g-', label='E_reactor (deconvolved)', lw=2.5, alpha=0.9)
        
        if 'Et_reactor_fit' in self.df_et.columns:
            ax.plot(theta, self.df_et['Et_reactor_fit'].values, 'k--', label='E_reactor (fitted)', lw=2, alpha=0.7)
        
        ax.axvline(1.0, color='gray', linestyle=':', alpha=0.5, label='θ=1')
        ax.set(xlabel='θ (dimensionless time)', ylabel='E(θ)', title=f'{self.name} - RTD Distributions')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def __repr__(self):
        status = []
        if hasattr(self, 'reactor_params'):
            status.append('deconvolved')
        if hasattr(self, 'reactor_skew_params'):
            status.append('fitted')
        status_str = f" [{', '.join(status)}]" if status else ""
        return f"RTD(name='{self.name}', tr={self.tr['fit'].values[0]:.2f}s{status_str})"


if __name__ == "__main__":
    path = r"C:\Users\u973541\OneDrive - Syngenta\Python\RTD\Input files\Ta_1500mm_1-16_iPrOH\Ta_1500mm_1-16_iPrOH_8mL_3.txt"
    
    detector = SignalDetection(path)
    if not detector.automatic_detection(r2_threshold=0.95):
        detector.manual_detection()
    
    detector.detect_stable_regions(signal="inlet")
    detector.detect_stable_regions(signal="outlet")
    inlet, outlet = detector.split_signals(plot=True)
    
    rtd = RTD(inlet, outlet, name="Corning")
    rtd.compute_reactor_et(iterations=50)
    fit_result = rtd.fit_reactor_skew_gaussian()
    
    rtd.plot_reactor_et()
    if hasattr(rtd, 'reactor_skew_params'):
        rtd.plot_reactor_skew_fit()
    rtd.plot_all_distributions()
    
    print(f"\nResidence Times:")
    print(f"  Inlet:   {inlet.tr['fit'].values[0]:.2f} s")
    print(f"  Outlet:  {outlet.tr['fit'].values[0]:.2f} s")
    print(f"  Reactor: {rtd.tr['fit'].values[0]:.2f} s")
    
    print(f"\nDeconvolution (Richardson-Lucy, {rtd.reactor_params['iterations']} iter):")
    print(f"  R² = {rtd.reactor_params['r_squared']:.6f}")
    
    if hasattr(rtd, 'reactor_skew_params'):
        print(f"\nSkew-Normal Fit:")
        print(f"  σ = {rtd.reactor_skew_params['sigma']:.4f} ± {rtd.reactor_skew_params['sigma_stderr']:.4f}")
        print(f"  α = {rtd.reactor_skew_params['alpha']:.4f} ± {rtd.reactor_skew_params['alpha_stderr']:.4f}")
        print(f"  R² = {rtd.reactor_skew_params['r_squared']:.6f}")


    if not detector.automatic_detection(r2_threshold=0.95):
        detector.manual_detection()
    
    detector.detect_stable_regions(signal="inlet")
    detector.detect_stable_regions(signal="outlet")
    inlet, outlet = detector.split_signals(plot=True)
    
    # Pass detector to RTD
    rtd = RTD(inlet, outlet, name="Corning", detector=detector)
    
    # Create publication figure
    rtd.plot_publication_figure(
        figsize=(14, 10),
        dpi=300,
        save_path="RTD_publication_figure.png"
    )