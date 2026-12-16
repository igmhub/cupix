# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Fit the continuum distortion from the ratio of mock stacks
#
# We fit the continuum-fitting distortion parameters `kC_Mpc`, `pC` to the measured ratio
# $P_\times^{\rm uncont} / P_\times^{\rm true\text{-}cont}$ from the stacks of 50 mocks, one redshift at a time.
#
# The distortion model is whichever one is active in `Theory.get_continuum_distortion_Mpc` (currently
# $D(k) = \tanh[(k_\parallel/k_C)^{p_C}]$, Blomqvist et al. 2015). As in the likelihood, it multiplies the
# Lyα Px on the fine $(\theta_a, k_m)$ grid **before** the window. So the model for the ratio is
#
# $$ R^{\rm model}(\theta_A, k_M) = \frac{\langle U^{\rm unc}\,[D \cdot P]\rangle_A}{\langle U^{\rm tru}\,P\rangle_A}, $$
#
# using each stack's own window. The fitted $(k_C, p_C)$ describe the distortion **before** the window, so they
# can be used with the data window in the data analysis.
#
# The Lyα model mostly cancels in the ratio. This avoids $k_C$, $p_C$ absorbing Lyα-model residuals, as happens
# when fitting the uncontaminated stack alone, and lets us use small-θ bins.
#
# **Errors are approximate.** The two stacks share skewers, and the ratio covariance is not available.
# See `RATIO_ERR` below. The best-fit values are fine, but don't over-interpret the absolute χ² or the parameter errors.

# %%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import least_squares
# %load_ext autoreload
# %autoreload 2

# %%
from lace.cosmo import cosmology
from cupix.px_data.data_DESI_DR2 import DESI_DR2
from cupix.likelihood.theory import Theory
from cupix.likelihood.likelihood import Likelihood

mpl.rcParams.update({'font.size': 13})

# %% [markdown]
# ## Settings

# %%
mockdir = "/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks_dec_2026/stacked_outputs/"
fname_tru = mockdir + "tru_cont/tru_cont_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"
fname_unc = mockdir + "uncontaminated/uncontaminated_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"

# k cuts
kM_min_cut_AA = 0.0
kM_max_cut_AA = 0.3
km_max_cut_AA = 100
# load all theta bins; the fit range is set by THETA_FIT
theta_min_cut_arcmin = 5

# theta range (arcmin, by bin centre) used in the fit
THETA_FIT = (5, 60.0)

# Lya model used for P in the forward model (it mostly cancels in the ratio)
default_lya_model = 'best_fit_arinyo_from_colore'

# approximate errors on the measured ratio:
#   'uncont'     : sigma_r = |r| * sigma_unc / |P_unc|              (ignores tru-cont noise)
#   'quadrature' : sigma_r = |r| * sqrt((s_u/P_u)^2 + (s_t/P_t)^2)  (ignores the positive correlation -> conservative)
RATIO_ERR = 'uncont'

# parameter bounds for the fit
LOG10KC_BOUNDS = (-5, 0)
PC_BOUNDS = (0.01, 10)

# %% [markdown]
# ## Load the mocks

# %%
data_cfg = {'kM_min_cut_AA': kM_min_cut_AA, 'kM_max_cut_AA': kM_max_cut_AA,
            'km_max_cut_AA': km_max_cut_AA, 'theta_min_cut_arcmin': theta_min_cut_arcmin}
data_tru = DESI_DR2(config={'data_file': fname_tru, **data_cfg})
data_unc = DESI_DR2(config={'data_file': fname_unc, **data_cfg})

# the fine grids must match, so that the same fine-grid theory can be used for both stacks
assert np.allclose(data_tru.z, data_unc.z)
assert np.allclose(data_tru.theta_min_a_arcmin, data_unc.theta_min_a_arcmin)
assert np.allclose(data_tru.k_m, data_unc.k_m)
assert np.array_equal(data_tru.B_A_a, data_unc.B_A_a)

zs = data_tru.z
Nz, Nt_A, Nk_M = data_tru.Px_ZAM.shape
theta_A = data_tru.theta_centers_arcmin
k_M = data_tru.k_M_centers_AA
its = np.where((theta_A >= THETA_FIT[0]) & (theta_A <= THETA_FIT[1]))[0]
print('z bins:', zs)
print('theta bins used in the fit:', np.round(theta_A[its], 2))

# %% [markdown]
# ## Measured ratio and approximate errors

# %%
r_meas = data_unc.Px_ZAM / data_tru.Px_ZAM
s_u = np.sqrt(np.diagonal(data_unc.cov_ZAM, axis1=2, axis2=3))
s_t = np.sqrt(np.diagonal(data_tru.cov_ZAM, axis1=2, axis2=3))
if RATIO_ERR == 'uncont':
    s_r = np.abs(r_meas) * s_u / np.abs(data_unc.Px_ZAM)
elif RATIO_ERR == 'quadrature':
    s_r = np.abs(r_meas) * np.sqrt((s_u / data_unc.Px_ZAM)**2 + (s_t / data_tru.Px_ZAM)**2)
else:
    raise ValueError(RATIO_ERR)

# %% [markdown]
# ## Forward model
#
# The distortion multiplies each fine $k_m$ mode independently. So we evaluate the Lyα Px on the fine grid once per z,
# and then convolve $D(k_m)\,P$ with the window for any $(k_C, p_C)$. `convolve_and_rebin` does the same operations as
# `Likelihood.get_convolved_px`. The next cells check this.

# %%
def convolve_and_rebin(data, iz, Px_am):
    """Window convolution + theta rebinning, as in Likelihood.get_convolved_px,
    given Px on the fine (theta_a, k_m) grid. Returns shape (Nt_A, Nk_M)."""
    B = data.B_A_a.astype(bool)
    out = np.zeros((B.shape[0], data.U_ZaMn.shape[2]))
    for it_A in range(B.shape[0]):
        inds = np.where(B[it_A])[0]
        P_aM = np.einsum('aMn,an->aM', data.U_ZaMn[iz, inds], Px_am[inds])
        V_aM = data.V_ZaM[iz, inds]
        out[it_A] = np.sum(V_aM * P_aM, axis=0) / np.sum(V_aM, axis=0)
    return out


cosmo = cosmology.Cosmology()
theories, Px_fine, kp_m_Mpc, kp_M_Mpc, P_tru_conv = [], [], [], [], []
for iz, z in enumerate(zs):
    # theory with the continuum distortion switched on (used for D and for the default parameters)
    th = Theory(z=z, fid_cosmo=cosmo, config={'verbose': False, 'default_lya_model': default_lya_model,
                                              'include_continuum': True})
    # Lya-only theory for the fine-grid Px
    th_lya = Theory(z=z, fid_cosmo=cosmo, config={'verbose': False, 'default_lya_model': default_lya_model,
                                                  'include_continuum': False})
    Px = Likelihood(data=data_tru, theory=th_lya, iz=iz)._compute_Px_Zam(params={})
    # k in 1/Mpc (same conversion as Theory.get_continuum_distortion_obs)
    dAA_dMpc = cosmo.get_dAA_dMpc(z, lambda_rest_AA=th.lya_model.lr_lya)
    theories.append(th)
    Px_fine.append(Px)
    kp_m_Mpc.append(data_unc.k_m[iz] * dAA_dMpc)
    kp_M_Mpc.append(k_M * dAA_dMpc)
    P_tru_conv.append(convolve_and_rebin(data_tru, iz, Px))
    print('z = {:.1f}: default continuum params {}'.format(z, th.cont_model.default_continuum_params))


def distortion(iz, kp_Mpc, kC, pC):
    """continuum distortion from the model active in theory.py"""
    return theories[iz].get_continuum_distortion_Mpc(kp_Mpc, params={'kC_Mpc': kC, 'pC': pC})


def model_ratio(iz, kC, pC):
    """forward-modelled ratio <U_unc D P> / <U_tru P>, shape (Nt_A, Nk_M)"""
    D_m = distortion(iz, kp_m_Mpc[iz], kC, pC)
    return convolve_and_rebin(data_unc, iz, Px_fine[iz] * D_m[None, :]) / P_tru_conv[iz]


# %%
# check the shortcut against the full likelihood pipeline
iz = 0
pars = theories[iz].cont_model.default_continuum_params
full = (Likelihood(data=data_unc, theory=theories[iz], iz=iz).get_convolved_px(pars)
        / Likelihood(data=data_tru, theory=Theory(z=zs[iz], fid_cosmo=cosmo, config={
            'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': False}), iz=iz).get_convolved_px({}))
print('max |shortcut / full - 1| = {:.2e}'.format(np.max(np.abs(model_ratio(iz, pars['kC_Mpc'], pars['pC']) / full - 1))))

# %% [markdown]
# ## Fit
#
# Free parameters: $(\log_{10} k_C, p_C)$, over all $k_M$ bins and the `THETA_FIT` θ bins, with diagonal errors.
# We use a few starting points around the default continuum parameters, to avoid local minima.
# The parameter errors come from the Jacobian, so they inherit the approximate ratio errors.

# %%
def fit_ratio(iz):
    y = r_meas[iz, its]
    s = s_r[iz, its]
    good = np.isfinite(y) & np.isfinite(s) & (s > 0)

    def resid(p):
        m = model_ratio(iz, 10**p[0], p[1])[its]
        return ((y - m) / s)[good]

    defaults = theories[iz].cont_model.default_continuum_params
    x0 = [np.log10(defaults['kC_Mpc']), defaults['pC']]
    best = None
    for dx in [(0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.3)]:
        start = [np.clip(x0[0] + dx[0], LOG10KC_BOUNDS[0] + 0.01, LOG10KC_BOUNDS[1] - 0.01),
                 np.clip(x0[1] + dx[1], PC_BOUNDS[0] + 0.01, PC_BOUNDS[1] - 0.01)]
        res = least_squares(resid, start, bounds=([LOG10KC_BOUNDS[0], PC_BOUNDS[0]],
                                                  [LOG10KC_BOUNDS[1], PC_BOUNDS[1]]))
        if best is None or res.cost < best.cost:
            best = res
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    kC = 10**best.x[0]
    return {'kC_Mpc': kC, 'kC_Mpc_err': kC * np.log(10) * np.sqrt(cov[0, 0]),
            'pC': best.x[1], 'pC_err': np.sqrt(cov[1, 1]),
            'chi2': 2 * best.cost, 'ndof': good.sum() - 2}


fits = [fit_ratio(iz) for iz in range(Nz)]

print('{:>4s} {:>20s} {:>16s} {:>12s}'.format('z', 'kC_Mpc', 'pC', 'chi2/dof'))
for z, f in zip(zs, fits):
    print('{:4.1f} {:9.5f} ± {:8.5f} {:6.3f} ± {:6.3f} {:7.1f}/{:<4d}'.format(
        z, f['kC_Mpc'], f['kC_Mpc_err'], f['pC'], f['pC_err'], f['chi2'], f['ndof']))

# %% [markdown]
# ## Best fits vs the measured ratio
#
# Top: measured ratio, averaged over the fitted θ bins with inverse-variance weights (points), the forward-modelled best fit
# averaged the same way (solid), and the underlying $D(k_M)$ before the window (dotted). Bottom: residuals.

# %%
def theta_avg(arr, iz):
    w = 1 / s_r[iz, its]**2
    w = np.where(np.isfinite(w), w, 0)
    return np.sum(w * arr, axis=0) / np.sum(w, axis=0), 1 / np.sqrt(np.sum(w, axis=0))

fig, axs = plt.subplots(2, Nz, figsize=(4.8*Nz, 7), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
for iz, f in enumerate(fits):
    r_avg, r_err = theta_avg(r_meas[iz, its], iz)
    m_avg, _ = theta_avg(model_ratio(iz, f['kC_Mpc'], f['pC'])[its], iz)
    D_M = distortion(iz, kp_M_Mpc[iz], f['kC_Mpc'], f['pC'])
    axs[0, iz].errorbar(k_M, r_avg, r_err, color='k', marker='o', ls='none', ms=4, label='mocks')
    axs[0, iz].plot(k_M, m_avg, '-', color='C0', label='best fit (windowed)')
    axs[0, iz].plot(k_M, D_M, ':', color='C0', label=r'best fit $D(k_M)$, no window')
    axs[0, iz].axhline(1, color='k', lw=0.5)
    axs[0, iz].set_title('z = {:.1f}\n'.format(zs[iz]) + r'$k_C$={:.4f}, $p_C$={:.3f}'.format(f['kC_Mpc'], f['pC']), fontsize=12)
    axs[1, iz].plot(k_M, (r_avg - m_avg) / r_err, '-o', color='C0', ms=3)
    axs[1, iz].axhline(0, color='k', lw=0.5)
    axs[1, iz].set_xlabel(r'$k_\parallel$ [1/A]')
axs[0, 0].set_ylabel(r'$P^{\rm unc}_\times / P^{\rm tru}_\times$')
axs[1, 0].set_ylabel(r'(data-model)/$\sigma$')
axs[0, -1].legend(fontsize=9, loc='lower right')
plt.tight_layout()

# %% [markdown]
# ### Residuals per θ bin

# %%
cmap = plt.cm.viridis(np.linspace(0, 1, Nt_A))
fig, axs = plt.subplots(1, Nz, figsize=(4.5*Nz, 3.8), sharey=True)
for iz, (ax, f) in enumerate(zip(axs, fits)):
    m = model_ratio(iz, f['kC_Mpc'], f['pC'])
    for it in its:
        ax.plot(k_M, (r_meas[iz, it] - m[it]) / s_r[iz, it], '-o', ms=3, color=cmap[it], label=r"{:.1f}'".format(theta_A[it]))
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title(r'z = {:.1f} | $\chi^2$ = {:.0f}/{}'.format(zs[iz], f['chi2'], f['ndof']), fontsize=11)
    ax.set_xlabel(r'$k_\parallel$ [1/A]')
axs[0].set_ylabel(r'(data-model)/$\sigma$')
axs[-1].legend(fontsize=7, ncol=2)
plt.tight_layout()

# %% [markdown]
# ## Best-fit parameters vs redshift

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].errorbar(zs, [f['kC_Mpc'] for f in fits], [f['kC_Mpc_err'] for f in fits], marker='o')
axs[0].set_ylabel(r'$k_C$ [1/Mpc]')
axs[1].errorbar(zs, [f['pC'] for f in fits], [f['pC_err'] for f in fits], marker='o')
axs[1].set_ylabel(r'$p_C$')
for ax in axs:
    ax.set_xlabel('z')
plt.tight_layout()
axs[0].set_ylim([.011,.0195])
axs[1].set_ylim([.5,.8])

# %%
# best-fit values, e.g. to update the defaults in ContaminantsModel.get_default_continuum_params
for z, f in zip(zs, fits):
    print("z = {:.1f}: 'kC_Mpc': {:.4f}, 'pC': {:.3f}".format(z, f['kC_Mpc'], f['pC']))

# %%
