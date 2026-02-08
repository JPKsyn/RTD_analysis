import numpy as np
import pandas as pd
import scipy.integrate
from scipy.stats import skewnorm
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt


# ========== SIGNAL PROCESSING ==========

def normalize_signal(df, high_percentile=98, low_percentile=1):
    df = df.copy()
    abs_vals = df['Abs'].values - df['Abs'].min()
    scale = np.percentile(abs_vals, high_percentile) - np.percentile(abs_vals, low_percentile)
    if scale > 0:
        abs_vals /= scale
    df['Ft'] = np.clip(abs_vals, 0, 1.1)
    return df


def calculate_rtd(df, time_col='Time', ft_col="Ft"):
    df = df.copy()
    deriv = np.gradient(df[ft_col].values, df[time_col].values)
    area = scipy.integrate.simpson(deriv, df[time_col])
    df[f"Et_{ft_col}"] = deriv / area if abs(area) > 1e-10 else deriv
    return df


def normalize_et(df, time_col="Time", et_col="Et"):
    df = df.copy()
    area = scipy.integrate.simpson(df[et_col].values, df[time_col].values)
    if abs(area) > 1e-10:
        df[et_col] /= area
    return df


def cut_time_range(df, t_start, t_end, time_col='Time'):
    return df[(df[time_col] >= t_start) & (df[time_col] < t_end)].copy()


def smooth_spline(df, time_col='Time', abs_col='Abs', smoothing=0.01, calc_derivative=True):
    df = df.copy()
    x, y = df[time_col].values, df[abs_col].values
    spline = UnivariateSpline(x, y, s=smoothing, k=3)
    smooth_col = f"{abs_col}_smooth"
    df[smooth_col] = spline(x)
    if calc_derivative:
        df[f"{smooth_col}_derivative"] = spline.derivative(n=1)(x)
    return df


def sigmoid(t, t_mid, k):
    return 1 / (1 + np.exp(-k * (t - t_mid)))


def fit_sigmoid(df, x_col="Time", y_col="Ft_smooth"):
    t, y = df[x_col].values, df[y_col].values
    t_mid_guess = t[np.argmin(np.abs(y - 0.5))]
    popt, _ = curve_fit(sigmoid, t, y, p0=[t_mid_guess, 1.0], maxfev=10000)
    return popt


# ========== STATISTICS ==========

def mean_residence_time(df, time_col='Time', et_col="Et"):
    return scipy.integrate.simpson(df[time_col] * df[et_col], df[time_col])


def variance(df, time_col='Time', et_col='Et', mean_t=None):
    if mean_t is None:
        mean_t = mean_residence_time(df, time_col, et_col)
    return scipy.integrate.simpson((df[time_col] - mean_t)**2 * df[et_col], df[time_col])


def compute_moments(df, time_col='Time', et_col='Et', n_moments=3):
    t, et = df[time_col].values, df[et_col].values
    area = scipy.integrate.simpson(et, t)
    if abs(area - 1.0) > 0.01:
        et = et / area
    
    mean = scipy.integrate.simpson(t * et, t)
    moments = {'mean': mean, 'tau': mean}
    
    if n_moments >= 2:
        var = scipy.integrate.simpson((t - mean)**2 * et, t)
        moments['variance'] = var
        moments['sigma'] = np.sqrt(var) if var > 0 else 0
    
    if n_moments >= 3:
        sigma = moments['sigma']
        if sigma > 0:
            m3 = scipy.integrate.simpson((t - mean)**3 * et, t)
            moments['skewness'] = m3 / (sigma**3)
    
    if n_moments >= 4:
        sigma = moments['sigma']
        if sigma > 0:
            m4 = scipy.integrate.simpson((t - mean)**4 * et, t)
            moments['kurtosis'] = m4 / (sigma**4) - 3
    
    return moments


# ========== MODEL FITTING ==========

def heaviside(t, t0, amp):
    return amp * (t >= t0).astype(float)


def skewed_gaussian_pdf(t, a, loc, scale):
    return skewnorm.pdf(t, a, loc, scale)


def skewed_gaussian_cdf(t, a, loc, scale):
    return skewnorm.cdf(t, a, loc, scale)


def fit_convolution_model(df, time_col='Time', signal_col='Ft', auto_init=True, 
                          plot=True, save_fig=False, save_path=None, verbose=True):
    x, y = df[time_col].values, df[signal_col].values
    
    if auto_init:
        mask = (y >= 0.3) & (y <= 0.7)
        center = np.median(x[mask]) if mask.any() else np.median(x)
        p0 = [0.0, center, (x.max() - x.min()) / 10]
        bounds = ([-10, x.min(), 0.1], [100, x.max(), x.max() - x.min()])
    else:
        p0, bounds = None, (-np.inf, np.inf)
    
    popt, pcov = curve_fit(skewnorm.cdf, x, y, p0=p0, bounds=bounds, maxfev=10000)
    y_pred = skewnorm.cdf(x, *popt)
    residuals = y - y_pred
    r2 = 1 - np.sum(residuals**2) / np.sum((y - np.mean(y))**2)
    rmse = np.sqrt(np.mean(residuals**2))
    perr = np.sqrt(np.diag(pcov))
    
    if verbose:
        print(f"alpha={popt[0]:.4f}+/-{perr[0]:.4f}, mu={popt[1]:.4f}+/-{perr[1]:.4f}, sigma={popt[2]:.4f}+/-{perr[2]:.4f}, R2={r2:.4f}")
    
    if plot:
        _plot_fit(x, y, y_pred, residuals, popt, perr, r2, rmse, save_fig, save_path)
    
    df = df.copy()
    df[f"{signal_col}_fit"] = y_pred
    df[f"{signal_col}_residuals"] = residuals
    et_fit = skewnorm.pdf(x, *popt)
    df[f"Et_{signal_col}_fit"] = et_fit / scipy.integrate.simpson(et_fit, x)
    
    return popt, pcov, {'popt': popt, 'pcov': pcov, 'perr': perr, 'alpha': popt[0], 
                        'mu': popt[1], 'sigma': popt[2], 'r_squared': r2, 'rmse': rmse}, df


def _plot_fit(x, y, y_pred, residuals, popt, perr, r2, rmse, save_fig, save_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    ax1.plot(x, y, 'o', markersize=4, alpha=0.6, label='Data')
    ax1.plot(x, y_pred, '-', lw=2, label='Fit')
    textstr = f'R2={r2:.4f}\nalpha={popt[0]:.2f}+/-{perr[0]:.2f}\nmu={popt[1]:.2f}+/-{perr[1]:.2f}\nsigma={popt[2]:.2f}+/-{perr[2]:.2f}'
    ax1.text(0.95, 0.05, textstr, transform=ax1.transAxes, va='bottom', ha='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.set_ylabel('F(t)')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    ax2.plot(x, residuals, 'o', markersize=3, alpha=0.5)
    ax2.axhline(0, linestyle='--', lw=1.5)
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Residuals')
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_fig:
        save_path = save_path or f'fit_R2_{r2:.3f}.png'
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# ========== PLOTTING ==========

def plot_rtd(df, time_col='Time', et_col='Et', ft_col='Ft', save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(df[time_col], df[et_col], '-', lw=2)
    ax1.fill_between(df[time_col], 0, df[et_col], alpha=0.3)
    ax1.set(xlabel='Time [s]', ylabel='E(t)', title='RTD')
    ax1.grid(alpha=0.3)
    
    ax2.plot(df[time_col], df[ft_col], '-', lw=2)
    ax2.set(xlabel='Time [s]', ylabel='F(t)', title='Cumulative')
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_comparison(df, time_col='Time', cols_to_plot=None, labels=None, 
                   title='Comparison', save_path=None):
    if cols_to_plot is None:
        cols_to_plot = [col for col in df.columns if col != time_col]
    if labels is None:
        labels = cols_to_plot
    
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, label in zip(cols_to_plot, labels):
        if col in df.columns:
            ax.plot(df[time_col], df[col], '-', lw=2, label=label, alpha=0.8)
    ax.set(xlabel='Time [s]', ylabel='Signal', title=title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig


def plot_dimensionless(df, theta_col='Theta', et_col='Et', ft_col='Ft', save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    if et_col in df.columns:
        ax1.plot(df[theta_col], df[et_col], '-', lw=2)
        ax1.fill_between(df[theta_col], 0, df[et_col], alpha=0.3)
        ax1.axvline(1.0, color='red', linestyle='--', alpha=0.5)
        ax1.set(xlabel='theta', ylabel='E(theta)', title='E(theta)')
        ax1.grid(alpha=0.3)
    
    if ft_col in df.columns:
        ax2.plot(df[theta_col], df[ft_col], '-', lw=2)
        ax2.axvline(1.0, color='red', linestyle='--', alpha=0.5)
        ax2.set(xlabel='theta', ylabel='F(theta)', title='F(theta)')
        ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig


# ========== UTILITY ==========

def check_normalization(df, time_col='Time', et_col='Et'):
    area = scipy.integrate.simpson(df[et_col].values, df[time_col].values)
    print(f"Integral {et_col} = {area:.6f}")
    return area


def export_results(df, filename, columns=None):
    if columns:
        df = df[columns]
    if filename.endswith('.csv'):
        df.to_csv(filename, index=False)
    elif filename.endswith('.xlsx'):
        df.to_excel(filename, index=False)
    print(f"Saved: {filename}")


def summarize_rtd(df, time_col='Time', et_col='Et', ft_col='Ft', name="RTD"):
    print(f"\n{name}")
    print(f"Shape: {df.shape}, Time: [{df[time_col].min():.2f}, {df[time_col].max():.2f}]s")
    if et_col in df.columns:
        check_normalization(df, time_col, et_col)
        moments = compute_moments(df, time_col, et_col)
        print(f"Mean={moments['mean']:.4f}, Sigma={moments.get('sigma', 0):.4f}")
    if ft_col in df.columns:
        t50 = df[time_col].iloc[np.argmin(np.abs(df[ft_col].values - 0.5))]
        print(f"t50={t50:.2f}s")


def plot_signal_detection(t, abs_data, title='Signal'):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, abs_data, 'o-', alpha=0.7, markersize=4)
    ax.set(xlabel='Time [s]', ylabel='Abs', title=title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_signal_split(t, abs_data, t_split, inlet_df, outlet_df, popt=None, r2=None):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(t, abs_data, 'o', alpha=0.3, markersize=3, label='Raw')
    if popt:
        step_sigmoid = lambda t, *p: p[0]*(t>=p[1]) + p[2]/(1+np.exp(-(t-p[3])/p[4])) + p[5]
        axes[0].plot(t, step_sigmoid(t, *popt), 'g-', lw=2, label=f'Fit R2={r2:.3f}')
        axes[0].axvline(t_split, color='red', linestyle='--', lw=2, label=f'Split={t_split:.1f}s')
    axes[0].set(xlabel='Time [s]', ylabel='Abs', title='Detection')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(inlet_df['Time'], inlet_df['Abs'], 'o-', label='Inlet', alpha=0.7, ms=4)
    axes[1].plot(outlet_df['Time'], outlet_df['Abs'], 'o-', label='Outlet', alpha=0.7, ms=4)
    axes[1].set(xlabel='Time [s]', ylabel='Abs', title='Split Signals')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_reactor_et(rtd):
    theta = rtd.df_et['Theta'].values
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(theta, rtd.df_et['Et_reactor_original'].values, 'b-', lw=2)
    axes[0].axvline(rtd.reactor_params['mean_original'], color='r', linestyle='--')
    axes[0].set(xlabel='theta', ylabel='E(theta)', title='E_reactor Original')
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(theta, rtd.df_et['Et_reactor'].values, 'g-', lw=2)
    axes[1].axvline(1.0, color='r', linestyle='--', label='mu=1')
    axes[1].set(xlabel='theta', ylabel='E(theta)', title='E_reactor Shifted')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_reactor_skew_fit(rtd):
    theta = rtd.df_et['Theta'].values
    params = rtd.reactor_skew_params
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(theta, rtd.df_et['Et_reactor'].values, 'b-', label='Data', lw=2)
    ax.plot(theta, rtd.df_et['Et_reactor_fit'].values, 'r--', label='Fit', lw=2)
    ax.axvline(1.0, color='k', linestyle=':', alpha=0.5)
    
    textstr = f"sigma={params['sigma']:.4f}+/-{params['sigma_stderr']:.4f}\nalpha={params['alpha']:.4f}+/-{params['alpha_stderr']:.4f}\nR2={params['r_squared']:.4f}"
    ax.text(0.95, 0.95, textstr, transform=ax.transAxes, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set(xlabel='theta', ylabel='E(theta)', title='E_reactor Fit')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_all_distributions(rtd):
    theta = rtd.df_et['Theta'].values
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(theta, rtd.df_et['Et_in'].values, 'b-', label='E_in', lw=2, alpha=0.7)
    ax.plot(theta, rtd.df_et['Et_out'].values, 'r-', label='E_out', lw=2, alpha=0.7)
    ax.plot(theta, rtd.df_et['Et_reactor'].values, 'g-', label='E_reactor', lw=2.5, alpha=0.9)
    
    if 'Et_reactor_fit' in rtd.df_et.columns:
        ax.plot(theta, rtd.df_et['Et_reactor_fit'].values, 'k--', label='Fit', lw=2, alpha=0.7)
    
    ax.axvline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.set(xlabel='theta', ylabel='E(theta)', title='All Distributions')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()