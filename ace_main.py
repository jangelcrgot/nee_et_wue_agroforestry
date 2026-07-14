"""
ACE (Alternating Conditional Expectation) Algorithm Implementation

Converted from MATLAB to Python
Original Author: H. Voss, Ph.D.
Conversion Date: 2026

Alternating Conditional Expectation algorithm (ACE) to calculate optimal transformations
by fast boxcar averaging of rank-ordered data.

The algorithm has been invented by L. Breiman and J.H. Friedman [1]
and the program follows it closely, besides two differences:
1. The output is not normalized with respect to the mean values of the
   optimal transformations, so the mean values may not necessarily be zero.
2. The data are rank ordered before the calculation of the optimal
   transformations. This leads to a simpler computation of conditional expectation values.

STEP-BY-STEP EXECUTION:

1. PARAMETER SETUP:
   - ll: Number of data points (500)
   - dim: Number of predictor variables (2)
   - wl: Smoothing kernel width (5) - controls smoothing intensity
   - oi: Maximum outer loop iterations (100)
   - ii: Maximum inner loop iterations (10)
   - ocrit, icrit: Convergence thresholds for outer/inner loops
   - shol, shil: Debug flags to display convergence progress

2. DATA GENERATION:
   - Creates random variables x1, x2
   - Generates dependent variable y = x1 * x2
   - Stacks into matrix x for ACE processing

3. ACE FUNCTION EXECUTION:
   
   a) INITIALIZATION:
      - Ranks all variables by sorting (converts to rank-based scores)
      - Standardizes ranks to zero mean, unit variance
      - phi matrix stores transformations for each variable

   b) OUTER LOOP (over oi iterations):
      - Updates phi for response variable (phi_0)
      - Repeats until outer loop convergence criterion met

   c) INNER LOOP (over ii iterations per outer iteration):
      - Iteratively refines transformations for predictor variables (phi_1, phi_2,...)
      - For each predictor: computes residuals (other phi values summed)
      - Applies smoothing via cef() function
      - Stops when inner loop converges or max iterations reached

   d) SMOOTHING (cef function):
      - win(): Applies moving average filter with width (2*wl+1)
      - Handles boundary effects by padding
      - cef(): Reorders smoothed values to match original ranks

   e) CONVERGENCE CHECK:
      - Inner loop: Measures change in sum-of-squared-residuals (ieps)
      - Outer loop: Measures change in mean-squared-error (oeps)
      - Stops when improvement falls below threshold

4. OUTPUT CALCULATION:
   - psi: Maximal correlation coefficient between phi_0 and sum of other phis
   - phi: Matrix of optimal transformations

5. VISUALIZATION:
   - Figure 1: Scatter plots comparing original data vs transformed data
   - Figure 2: Regression plot showing relationship between response and predictor transformations

References:

[1] L. Breiman and J.H. Friedman,
Estimating optimal transformations for multiple regression and correlation,
J. Am. Stat. Assoc. 80 (1985) 580-619.

[2] W. Haerdle, Applied Nonparametric Regression,
Cambridge Univ. Press, Cambridge, 1990.

[3] H. Voss and J. Kurths,
Reconstruction of nonlinear time delay models from data by the
use of optimal transformations,
Phys. Lett. A 234,  336-344 (1997).

[4] H. Voss and J. Kurths,
Reconstruction of nonlinear time delay models from optical data,
Chaos, Solitons & Fractals 10, 805-809 (1999).

[5] H.U. Voss, P. Kolodner, M. Abel, and J. Kurths,
Amplitude equations from spatiotemporal binary-fluid convection data,
Phys. Rev. Lett.  83, 3422-3425 (1999).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import convolve


def win(y, wl, ll):
    """
    Apply moving average filter with width (2*wl+1).
    Handles boundary effects by padding.
    
    Parameters
    ----------
    y : array-like
        Input signal (rank-ordered data)
    wl : int
        Half-width of the smoothing window (window width = 2*wl+1)
    ll : int
        Length of the original data
    
    Returns
    -------
    r : ndarray
        Smoothed signal
    """
    # Create convolution kernel
    kernel = np.ones(2 * wl + 1) / (2 * wl + 1)
    
    # Apply convolution
    r = convolve(y, kernel, mode='same')
    
    # Handle boundary effects by padding
    r[:wl] = r[wl]
    r[ll - wl:ll] = r[ll - wl - 1]
    
    return r


def cef(y, ind, ranks, wl, ll):
    """
    Conditional expectation function.
    Reorders smoothed values to match original ranks.
    
    Parameters
    ----------
    y : array-like
        Input signal
    ind : array-like
        Sort indices (from np.argsort)
    ranks : array-like
        Rank ordering
    wl : int
        Half-width of the smoothing window
    ll : int
        Length of the data
    
    Returns
    -------
    r : ndarray
        Reordered smoothed values
    """
    # Apply smoothing via boxcar (moving average)
    cey = win(y[ind], wl, ll)
    
    # Reorder smoothed values to match original ranks
    r = cey[ranks.astype(int) - 1]  # -1 for 0-based indexing in Python
    
    return r


def ace(x, ll, dim, wl, oi, ii, ocrit, icrit, mu_ec, sigma_ec, shol=False, shil=False):
    """
    Finds optimal transformations that maximize correlation in a regression setting
    by iteratively smoothing predictor and response variables until convergence.
        Display outer loop convergence info if True (default: False)
        Display inner loop convergence info if True (default: False)
        Maximal correlation coefficient between transformed response and sum of
        transformed predictors
        Optimal transformations, shape (dim+1, ll).
        Row 0: transformed response variable
        Rows 1 to dim: transformed predictor variables
        ACE-derived fluxes in original flux units, computed as the linear regression
        prediction of the response transformation converted back to original flux scale
    Notes
    -----
    - np.polyfit(x, y, 1) performs a linear regression, returning [slope, intercept]
      for the model: y = slope*x + intercept
    - The algorithm uses rank-based initialization and moving average smoothing (cef)
      to find transformations that maximize correlation between variables
    - Convergence is measured by changes in sum-of-squared-residuals for both inner
      and outer loops
    
    Alternating Conditional Expectation (ACE) algorithm.
    
    Finds optimal transformations that maximize correlation in a regression setting.
    
    Parameters
    ----------
    x : ndarray
        Data matrix of shape (dim+1, ll).
        Row 0: response variable (y)
        Rows 1 to dim: predictor variables
    ll : int
        Number of data points
    dim : int
        Number of predictor variables
    wl : int
        Half-width of smoothing kernel (window width = 2*wl+1)
    oi : int
        Maximum number of outer loop iterations
    ii : int
        Maximum number of inner loop iterations
    ocrit : float
        Outer loop convergence criterion (small number like 1e-12)
    icrit : float
        Inner loop convergence criterion (like 1e-4)
    mu_ec : float
        Mean of the measured eddy covariance fluxes (original flux units)
    sigma_ec : float
        Standard deviation of the measured eddy covariance fluxes
    shol : bool, optional
        Display outer loop convergence info if True
    shil : bool, optional
        Display inner loop convergence info if True
    
    Returns
    -------
    psi : float
        Maximal correlation coefficient
    phi : ndarray
        Optimal transformations, shape (dim+1, ll)
    f_ace : ndarray
        ACE-derived fluxes in original flux units, computed as
        E[F_ec] + (sum phi_i) * sigma_ec
    """
    # 3a. INITIALIZATION: Rank all variables by sorting
    ind = np.zeros((dim + 1, ll), dtype=int)
    ranks = np.zeros((dim + 1, ll), dtype=int)
    
    # Convert to rank-based scores
    for d in range(dim + 1):
        ind[d, :] = np.argsort(x[d, :])
    
    for d in range(dim + 1):
        ranks[d, ind[d, :]] = np.arange(1, ll + 1)
    
    # Standardize ranks to zero mean, unit variance
    phi = (ranks - (ll - 1) / 2.0) / np.sqrt(ll * (ll - 1) / 12.0)
    phi = phi.astype(float)
    
    ieps = 1.0
    oeps = 1.0
    oi1 = 1
    ocrit1 = 1.0
    
    # 3b. OUTER LOOP: Updates phi for response variable until convergence
    while oi1 <= oi and ocrit1 > ocrit:
        ii1 = 1
        icrit1 = 1.0
        
        # 3c. INNER LOOP: Iteratively refines transformations for predictor variables
        while ii1 <= ii and icrit1 > icrit:
            # For each predictor: compute residuals (other phi values summed)
            for d in range(1, dim + 1):
                sum0 = np.zeros(ll)
                for dd in range(1, dim + 1):
                    if dd != d:
                        sum0 += phi[dd, :]
                
                # 3d. SMOOTHING: Apply moving average filter via cef() function
                phi[d, :] = cef(phi[0, :] - sum0, ind[d, :], ranks[d, :], wl, ll)
            
            # 3e. CONVERGENCE CHECK (Inner): Measure change in sum-of-squared-residuals
            icrit1 = ieps
            if dim == 1:
                sum0 = phi[1, :]
            else:
                sum0 = np.sum(phi[1:dim + 1, :], axis=0)
            
            ieps = np.sum((sum0 - phi[0, :]) ** 2) / ll
            icrit1 = abs(icrit1 - ieps)
            
            if shil:
                print(f"Inner loop {ii1}: ieps={ieps:.6e}, icrit1={icrit1:.6e}")
            
            ii1 += 1
        
        # 3e. CONVERGENCE CHECK (Outer): Measure change in mean-squared-error
        phi[0, :] = cef(sum0, ind[0, :], ranks[0, :], wl, ll)
        phi[0, :] = (phi[0, :] - np.mean(phi[0, :])) / np.std(phi[0, :])
        
        ocrit1 = oeps
        oeps = np.sum((sum0 - phi[0, :]) ** 2) / ll
        ocrit1 = abs(ocrit1 - oeps)
        
        if shol:
            print(f"Outer loop {oi1}: oeps={oeps:.6e}, ocrit1={ocrit1:.6e}")
        
        oi1 += 1
    
    # 4. OUTPUT: psi is maximal correlation coefficient between phi_0 and sum of other phis
    corr_matrix = np.corrcoef(phi[0, :], sum0)
    psi = corr_matrix[0, 1]

    # 5. REGRESSION LINE TO GET SLOPE
    slope, intercept = np.polyfit(sum0, phi[0, :], 1)

    # 6. ACE-DERIVED FLUX:
    #    Compute expectation from the last-iteration least-squares regression
    #    between theta (phi[0, :]) and sum of predictor transformations (sum0),
    #    then convert expectation to original flux units
    theta = phi[0, :]
    #slope, intercept = np.polyfit(sum0, theta, 1)
    theta_hat = intercept + slope * sum0
    ef_theta = np.mean(theta_hat)
    ef_ec = mu_ec + ef_theta * sigma_ec # CHANGE THIS!!!
    f_ace = ef_ec + sum0 * sigma_ec
    
    return psi, phi, f_ace, slope

def main():
    """
    Main function demonstrating ACE algorithm with example data.
    
    Creates random variables x1, x2 and generates dependent variable y = x1 * x2.
    Runs ACE to find optimal transformations that maximize correlation.
    Displays results and visualization plots.
    """
    
    # 1. PARAMETER SETUP
    ll = 500  # number of data points
    dim = 2  # number of terms on right hand side
    wl = 5  # width of smoothing kernel (controls smoothing intensity)
    oi = 100  # maximum number of outer loop iterations
    ii = 10  # maximum number of inner loop iterations
    ocrit = 10 * np.finfo(float).eps  # numerical zeroes for convergence test
    icrit = 1e-4
    shol = False  # 1 -> show outer loop convergence, 0 -> do not
    shil = False  # same for inner loop
    
    # 2. DATA GENERATION
    # Creates random variables x1, x2
    # Generates dependent variable y = x1 * x2
    # Stacks into matrix x for ACE processing
    np.random.seed(42)  # for reproducibility
    x1 = np.random.rand(ll)
    x2 = np.random.rand(ll)
    y = x1 * x2
    x = np.vstack([y, x1, x2])
    mu_ec = np.mean(y)
    sigma_ec = np.std(y)
    
    print("=" * 70)
    print("ACE (Alternating Conditional Expectation) Algorithm")
    print("=" * 70)
    print(f"\nParameters:")
    print(f"  Number of data points (ll): {ll}")
    print(f"  Number of predictors (dim): {dim}")
    print(f"  Smoothing kernel half-width (wl): {wl}")
    print(f"  Max outer iterations (oi): {oi}")
    print(f"  Max inner iterations (ii): {ii}")
    print(f"  Outer convergence criterion (ocrit): {ocrit:.2e}")
    print(f"  Inner convergence criterion (icrit): {icrit:.2e}")
    
    # 3. ACE FUNCTION EXECUTION
    print("\nRunning ACE algorithm...")
    psi, phi, f_ace, slope = ace(x, ll, dim, wl, oi, ii, ocrit, icrit, mu_ec, sigma_ec, shol, shil)
    
    # 4. OUTPUT CALCULATION
    print(f"\n{'=' * 70}")
    print(f"Estimate of Maximal Correlation = {psi:.6f}")
    print(f"{'=' * 70}\n")
    
    # 5. VISUALIZATION
    # Figure 1: Scatter plots comparing original data vs transformed data
    fig1, axes = plt.subplots(1, dim + 1, figsize=(15, 5))
    if dim + 1 == 1:
        axes = [axes]
    
    for d in range(dim + 1):
        if d == 0:
            label = "Response (y)"
        else:
            label = f"Predictor x{d}"
        
        axes[d].scatter(x[d, :], phi[d, :], alpha=0.5, label="phi")
        axes[d].scatter(x[d, :], np.exp(phi[d, :]), alpha=0.5, label="exp(phi)", color='green')
        axes[d].set_xlabel("Original Variable")
        axes[d].set_ylabel("Transformation")
        axes[d].set_title(label)
        axes[d].legend()
        axes[d].grid(True, alpha=0.3)
    
    fig1.suptitle("ACE Transformations: Original vs Transformed Data", fontsize=14, fontweight='bold')
    fig1.tight_layout()
    plt.savefig('ace_transformations.png', dpi=300, bbox_inches='tight')
    print("Saved: ace_transformations.png")
    
    # Figure 2: Regression plot showing relationship between response and predictor transformations
    fig2, ax = plt.subplots(figsize=(10, 7))
    
    if dim == 1:
        sum0 = phi[1, :]
    else:
        sum0 = np.sum(phi[1:dim + 1, :], axis=0)
    
    ax.scatter(phi[0, :], sum0, alpha=0.6)
    ax.set_xlabel(r'$\Phi_0$ (Response Transformation)', fontsize=12)
    ax.set_ylabel(r'$\sum \Phi_i$ (Sum of Predictor Transformations)', fontsize=12)
    ax.set_title(f'ACE Regression Plot (Correlation = {psi:.4f})', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add regression line
    z = np.polyfit(phi[0, :], sum0, 1)
    p = np.poly1d(z)
    x_line = np.linspace(phi[0, :].min(), phi[0, :].max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f'Fit: y={z[0]:.3f}x+{z[1]:.3f}')
    ax.legend()
    
    fig2.tight_layout()
    plt.savefig('ace_regression.png', dpi=300, bbox_inches='tight')
    print("Saved: ace_regression.png")
    
    plt.show()
    
    # Return results for further analysis
    return psi, phi, x, sum0, f_ace, slope


if __name__ == "__main__":
    psi, phi, x, sum0, f_ace, slope = main()
