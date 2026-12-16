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
#     display_name: cupix2
#     language: python
#     name: cupix2
# ---

# %% [markdown]
# # Continuum-fitting distortion: Blomqvist et al. (2015) models, before and after the window
#
# Goal: understand why fits to the measured continuum distortion
# $P_\times^{\rm uncont} / P_\times^{\rm true\text{-}cont}$ are poor, and how much the window
# matrix changes the model.
#
# The two multiplicative models from Blomqvist et al. (2015), with $x = k_\parallel / k_C$:
#
# * **Model 1 (tanh):** $D_1(k) = \tanh\left[x^{p_C}\right]$
# * **Model 2:** $D_2(k) = \left[\dfrac{(1+x)^{3/2} - 1}{(1+x)^{3/2} + 1}\right]^{p_C}$
#
# In `Theory.get_px_obs` the distortion multiplies the Lyα Px on the **fine** grid $(\theta_a, k_m)$,
# and the window $U_{aMn}$ (then the $\theta$ rebinning) is applied afterwards. So the quantity that should
# be compared to the measured ratio is
#
# $$ R^{\rm model}(\theta_A, k_M) = \frac{\langle U^{\rm unc}\,[D\cdot P]\rangle_A}{\langle U^{\rm tru}\,P\rangle_A}, $$
#
# which is **not** the same as $D(k_M)$ evaluated at bin centres.
#
# Notes:
# * `theory.py` hardcodes one of the two models. In this notebook we subclass `Theory` to pick
#   the model, without editing `theory.py`.
# * Both models have the same parameters `kC_Mpc` and `pC`, but **they mean different things**:
#   at small $x$, $D_1 \approx x^{p_C}$ while $D_2 \approx (3x/8)^{p_C}$. So $k_C$ values are not
#   directly comparable between models.

# %%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from scipy.optimize import least_squares
# %load_ext autoreload
# %autoreload 2

# %%
from lace.cosmo import cosmology
from cupix.px_data.data_DESI_DR2 import DESI_DR2
from cupix.likelihood.theory import Theory
from cupix.likelihood.likelihood import Likelihood
from cupix.inference.free_parameter import FreeParameter
from cupix.inference.posterior import Posterior
from cupix.inference.minimize_posterior import Minimizer

mpl.rcParams.update({'font.size': 13})

# %% [markdown]
# ## Settings

# %%
mockdir = "/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks_dec_2026/stacked_outputs/"
fname_tru = mockdir + "tru_cont/tru_cont_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"
fname_unc = mockdir + "uncontaminated/uncontaminated_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"

# k cuts (same as fit_uncontaminated)
kM_min_cut_AA = 0.0
kM_max_cut_AA = 0.3
km_max_cut_AA = 100
# load all theta bins; restrict the fits further below
theta_min_cut_arcmin = 0.63

# theta range (arcmin, by bin centre) used for the ratio fits
THETA_RATIO_FIT = (0.63, 20.0)
# theta_min used for the full-likelihood fits (as in fit_uncontaminated)
THETA_MIN_FULL = 15.0

# default Lya model
default_lya_model = 'best_fit_arinyo_from_colore'

# how to assign errors to the measured ratio (see the "Measured ratio" section)
#   'uncont'     : sigma_r = |r| * sigma_unc / |P_unc|              (ignores tru-cont noise)
#   'quadrature' : sigma_r = |r| * sqrt((s_u/P_u)^2 + (s_t/P_t)^2)  (ignores the strong positive correlation -> conservative)
RATIO_ERR = 'uncont'

# %% [markdown]
# ## Load the mocks

# %%
data_cfg = {'kM_min_cut_AA': kM_min_cut_AA, 'kM_max_cut_AA': kM_max_cut_AA,
            'km_max_cut_AA': km_max_cut_AA, 'theta_min_cut_arcmin': theta_min_cut_arcmin}
data_tru = DESI_DR2(config={'data_file': fname_tru, **data_cfg})
data_unc = DESI_DR2(config={'data_file': fname_unc, **data_cfg})

# sanity: the fine grids must match, so that we can share the fine-grid theory between the two
assert np.allclose(data_tru.z, data_unc.z)
assert np.allclose(data_tru.theta_min_a_arcmin, data_unc.theta_min_a_arcmin)
assert np.allclose(data_tru.k_m, data_unc.k_m)
assert np.array_equal(data_tru.B_A_a, data_unc.B_A_a)

zs = data_tru.z
Nz, Nt_A, Nk_M = data_tru.Px_ZAM.shape
theta_A = data_tru.theta_centers_arcmin
k_M = data_tru.k_M_centers_AA
print('z bins:', zs)
print('theta_A centres:', np.round(theta_A, 2))
print('k_M centres [1/A]:', np.round(k_M, 4))
print('fine k_m: N = {}, dk = {:.4f} 1/A, k_m[0] = {}'.format(data_tru.k_m.shape[1], np.diff(data_tru.k_m[0])[0], data_tru.k_m[0][0]))
print('U_ZaMn shape', data_tru.U_ZaMn.shape)

# %% [markdown]
# ## The two continuum-distortion models
#
# `ContTheory` is a `Theory` whose `get_continuum_distortion_Mpc` uses a chosen model. Everything else
# (unit conversions, how it enters `get_px_obs`) is unchanged.

# %%
def D_tanh(kp_Mpc, kC_Mpc, pC):
    """Blomqvist et al. (2015) model 1"""
    return np.tanh((kp_Mpc / kC_Mpc)**pC)

def D_blomqvist2(kp_Mpc, kC_Mpc, pC):
    """Blomqvist et al. (2015) model 2"""
    y = (kp_Mpc / kC_Mpc + 1)**1.5
    return ((y - 1) / (y + 1))**pC

CONT_MODELS = {'tanh': D_tanh, 'B2': D_blomqvist2}
MODEL_LABELS = {'tanh': r'Model 1: $\tanh[x^{p_C}]$',
                'B2': r'Model 2: $[((1+x)^{3/2}-1)/((1+x)^{3/2}+1)]^{p_C}$'}
MODEL_COLORS = {'tanh': 'C0', 'B2': 'C3'}


class ContTheory(Theory):
    """Theory with a selectable continuum-distortion model"""
    def __init__(self, z, fid_cosmo=None, config={'verbose': False}, cont_model='tanh'):
        super().__init__(z, fid_cosmo=fid_cosmo, config=config)
        assert cont_model in CONT_MODELS
        self.cont_model_name = cont_model

    def get_continuum_distortion_Mpc(self, kp_Mpc, params={}):
        cont_params = self.cont_model.get_continuum_params(params)
        return CONT_MODELS[self.cont_model_name](kp_Mpc, cont_params['kC_Mpc'], cont_params['pC'])


# %%
cosmo = cosmology.Cosmology()

# conversion k[1/A] -> k[1/Mpc] at each z (same as in Theory.get_continuum_distortion_obs)
_th_tmp = Theory(z=zs[0], fid_cosmo=cosmo, config={'verbose': False, 'default_lya_model': default_lya_model})
lr_lya = _th_tmp.lya_model.lr_lya
dAA_dMpc = np.array([cosmo.get_dAA_dMpc(z, lambda_rest_AA=lr_lya) for z in zs])
for z, c in zip(zs, dAA_dMpc):
    print('z = {:.1f}: dAA/dMpc = {:.4f}  ->  k_M range = [{:.4f}, {:.4f}] 1/Mpc'.format(z, c, k_M[0]*c, k_M[-1]*c))

# %% [markdown]
# ### Shape of the two models
#
# Left: varying $k_C$ at fixed $p_C$. Right: varying $p_C$ at fixed $k_C$. The shaded band marks the
# $k_\parallel$ range of the measured bins at $z=2.6$. The grey ticks show the fine $k_m$ modes, which
# are the ones the distortion actually multiplies.

# %%
k_plot = np.linspace(1e-5, 0.5, 2000)  # 1/Mpc
iz_ref = 2
fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for kC, ls in zip([0.005, 0.012, 0.03], ['-', '--', ':']):
    for name, f in CONT_MODELS.items():
        axs[0].plot(k_plot, f(k_plot, kC, 0.5), color=MODEL_COLORS[name], ls=ls)
for pC, ls in zip([0.3, 0.5, 1.0, 2.0], ['-', '--', ':', '-.']):
    for name, f in CONT_MODELS.items():
        axs[1].plot(k_plot, f(k_plot, 0.012, pC), color=MODEL_COLORS[name], ls=ls)
for ax in axs:
    ax.axvspan(data_tru.k_M_edges[iz_ref][0]*dAA_dMpc[iz_ref], data_tru.k_M_edges[iz_ref][-1]*dAA_dMpc[iz_ref], color='k', alpha=0.07)
    for km in data_tru.k_m[iz_ref][:60] * dAA_dMpc[iz_ref]:
        ax.axvline(km, ymin=0, ymax=0.03, color='grey', lw=0.8)
    ax.set_xlabel(r'$k_\parallel$ [1/Mpc]')
    ax.set_xlim(0, 0.4)
axs[0].set_ylabel(r'$D(k_\parallel)$')
axs[0].set_title(r'$p_C = 0.5$; $k_C$ = 0.005 (solid), 0.012 (dashed), 0.03 (dotted)', fontsize=11)
axs[1].set_title(r'$k_C = 0.012$; $p_C$ = 0.3, 0.5, 1, 2 (solid, dash, dot, dash-dot)', fontsize=11)
axs[0].legend([Line2D([], [], color=MODEL_COLORS[n]) for n in CONT_MODELS], [MODEL_LABELS[n] for n in CONT_MODELS], fontsize=10, loc='lower right')
plt.tight_layout()

# %% [markdown]
# ## Precompute the Lyα Px on the fine grid
#
# The distortion is a per-$k_m$ multiplicative factor, so
# $\langle U\,[D\cdot P]\rangle_A$ can be computed for any $(k_C, p_C)$ from a single evaluation of the
# Lyα $P_\times(\theta_a, k_m)$. This makes the fits below very fast. The next cell checks that the shortcut
# reproduces `Likelihood.get_convolved_px` exactly.

# %%
def convolve_and_rebin(data, iz, Px_am):
    """Same operations as Likelihood.get_convolved_px, given Px on the fine (theta_a, k_m) grid"""
    B = data.B_A_a.astype(bool)
    out = np.zeros((B.shape[0], data.U_ZaMn.shape[2]))
    for it_A in range(B.shape[0]):
        inds = np.where(B[it_A])[0]
        P_aM = np.einsum('aMn,an->aM', data.U_ZaMn[iz, inds], Px_am[inds])
        V_aM = data.V_ZaM[iz, inds]
        out[it_A] = np.sum(V_aM * P_aM, axis=0) / np.sum(V_aM, axis=0)
    return out


lya_theories, Px_fine = [], []
for iz, z in enumerate(zs):
    th = Theory(z=z, fid_cosmo=cosmo, config={'verbose': False, 'default_lya_model': default_lya_model,
                                              'include_continuum': False})
    like = Likelihood(data=data_tru, theory=th, iz=iz)
    Px_fine.append(like._compute_Px_Zam(params={}))  # (Nt_a, Nk_m), in A
    lya_theories.append(th)
    print('z = {:.1f} done'.format(z))

# %%
# consistency check of the shortcut against the full pipeline, for both models (z = z_ref)
check_params = {'kC_Mpc': 0.012, 'pC': 0.5}
iz = iz_ref
for name in CONT_MODELS:
    th_c = ContTheory(z=zs[iz], fid_cosmo=cosmo, cont_model=name,
                      config={'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': True})
    full = Likelihood(data=data_unc, theory=th_c, iz=iz).get_convolved_px(check_params)
    D_m = CONT_MODELS[name](data_unc.k_m[iz] * dAA_dMpc[iz], **check_params)
    fast = convolve_and_rebin(data_unc, iz, Px_fine[iz] * D_m[None, :])
    print('{:5s}: max |fast/full - 1| = {:.2e}'.format(name, np.max(np.abs(fast / full - 1))))

# %% [markdown]
# ## Measured ratio $P_\times^{\rm uncont} / P_\times^{\rm true\text{-}cont}$
#
# The two stacks are built from the same skewers, so most of their cosmic variance cancels in the ratio.
# The ratio covariance is not available, so the errors below are approximate (`RATIO_ERR`).
# **Absolute χ² values from ratio fits should not be over-interpreted. Use them to compare models and
# to compare window vs no-window.**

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

theta_fit_mask = (theta_A >= THETA_RATIO_FIT[0]) & (theta_A <= THETA_RATIO_FIT[1])
print('theta bins used in ratio fits:', np.round(theta_A[theta_fit_mask], 2))

# %%
cmap = plt.cm.viridis(np.linspace(0, 1, Nt_A))
fig, axs = plt.subplots(1, Nz, figsize=(4.5*Nz, 4.5), sharey=True)
for iz, ax in enumerate(axs):
    for it in range(0, Nt_A, 2):
        ax.errorbar(k_M + 0.0005*it, r_meas[iz, it], s_r[iz, it], color=cmap[it], marker='o', ms=3, lw=1,
                    label=r"$\theta$={:.1f}'".format(theta_A[it]))
    ax.axhline(1, color='k', lw=0.5)
    ax.set_title('z = {:.1f}'.format(zs[iz]))
    ax.set_xlabel(r'$k_\parallel$ [1/A]')
    ax.set_ylim(0.6, 1.1)
axs[0].set_ylabel(r'$P_\times^{\rm uncont}/P_\times^{\rm true}$')
axs[-1].legend(fontsize=8, ncol=2)
plt.tight_layout()

# %% [markdown]
# ## What the window does to the model, at fixed parameters
#
# For each model, at fixed $(k_C, p_C)$, we compare:
#
# 1. **$D(k_M)$**: the model at bin centres, no window (what you get by plotting the formula).
# 2. **$\langle U\,D \rangle$**: the window applied to $D$ alone, ignoring the shape of $P$.
# 3. **$\langle U^{\rm unc}[D P] \rangle / \langle U^{\rm unc} P \rangle$**: the full forward model with the
#    **same** window in numerator and denominator.
# 4. **$\langle U^{\rm unc}[D P] \rangle / \langle U^{\rm tru} P \rangle$**: as 3, but using each stack's own
#    window. This is what the likelihood effectively does when fitting the uncont Px with a model tuned to the true-cont mock.
#
# Differences 1→2 come from the $k$ mixing in the window, 2→3 from the shape of $P$, and 3→4 from the
# two stacks having different windows. Continuum fitting changes the weights, and therefore the window.

# %%
def model_ratio(name, iz, kC, pC, same_window=False):
    """forward-modelled ratio, shape (Nt_A, Nk_M)"""
    D_m = CONT_MODELS[name](data_unc.k_m[iz] * dAA_dMpc[iz], kC, pC)
    num = convolve_and_rebin(data_unc, iz, Px_fine[iz] * D_m[None, :])
    den = convolve_and_rebin(data_unc if same_window else data_tru, iz, Px_fine[iz])
    return num / den

def D_at_centres(name, iz, kC, pC):
    return CONT_MODELS[name](k_M * dAA_dMpc[iz], kC, pC)

def window_on_D(name, iz, kC, pC):
    D_m = CONT_MODELS[name](data_unc.k_m[iz] * dAA_dMpc[iz], kC, pC)
    return convolve_and_rebin(data_unc, iz, np.tile(D_m, (Px_fine[iz].shape[0], 1)))


# reference parameters per model (the defaults for tanh; for model 2 chosen to give a similar
# suppression at the first k_M bin; they get replaced by best fits below)
ref_params = {'tanh': (0.012, 0.5), 'B2': (0.005, 0.8)}

iz = iz_ref
it_show = np.where(theta_fit_mask)[0][len(np.where(theta_fit_mask)[0]) // 2]
fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
for j, name in enumerate(CONT_MODELS):
    kC, pC = ref_params[name]
    curves = {
        r'$D(k_M)$ (no window)': (D_at_centres(name, iz, kC, pC), ':'),
        r'$\langle U D\rangle$': (window_on_D(name, iz, kC, pC)[it_show], '-.'),
        r'$\langle U^{unc}DP\rangle/\langle U^{unc}P\rangle$': (model_ratio(name, iz, kC, pC, True)[it_show], '--'),
        r'$\langle U^{unc}DP\rangle/\langle U^{tru}P\rangle$': (model_ratio(name, iz, kC, pC, False)[it_show], '-'),
    }
    ref = curves[r'$D(k_M)$ (no window)'][0]
    for lab, (y, ls) in curves.items():
        axs[0, j].plot(k_M, y, ls=ls, color=MODEL_COLORS[name], label=lab, marker='.')
        axs[1, j].plot(k_M, y / ref - 1, ls=ls, color=MODEL_COLORS[name], marker='.')
    # fine-grid D for reference
    kf = data_unc.k_m[iz]
    m = kf <= k_M[-1] * 1.1
    axs[0, j].plot(kf[m], CONT_MODELS[name](kf[m] * dAA_dMpc[iz], kC, pC), color='grey', lw=0.8, label=r'$D(k_m)$ fine grid')
    axs[0, j].set_title(MODEL_LABELS[name] + '\n' + r"$k_C$={}, $p_C$={}, z={:.1f}, $\theta$={:.1f}'".format(kC, pC, zs[iz], theta_A[it_show]), fontsize=10)
    axs[0, j].legend(fontsize=9)
    axs[1, j].axhline(0, color='k', lw=0.5)
    axs[1, j].set_xlabel(r'$k_\parallel$ [1/A]')
axs[0, 0].set_ylabel('distortion')
axs[1, 0].set_ylabel(r'relative to $D(k_M)$')
plt.tight_layout()

# %% [markdown]
# ### Where do the window rows put their weight?
#
# Rows of $U_{aMn}$ for the first few $k_M$ bins, at one $\theta_a$, with $D(k_m)$ of both models
# overlaid. For the lowest $k_M$ bins, any weight near $k_m \approx 0$ (where $D \to 0$) or in a long
# tail pulls $\langle U D\rangle$ away from $D(k_M)$.

# %%
iz = iz_ref
ia_show = np.where(data_unc.B_A_a[it_show].astype(bool))[0][0]
kf = data_unc.k_m[iz]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for M in range(4):
    for d, ls, lab in [(data_unc, '-', 'unc'), (data_tru, ':', 'tru')]:
        U = d.U_ZaMn[iz, ia_show, M]
        ax[0].plot(kf, U, ls=ls, color='C{}'.format(M), label=r'$k_M$={:.3f} ({})'.format(k_M[M], lab))
    ax[0].axvline(k_M[M], color='C{}'.format(M), lw=0.5)
    # cumulative weight below the bin's lower edge
    U = data_unc.U_ZaMn[iz, ia_show, M]
    lo = data_unc.k_M_edges[iz][M]
    hi = data_unc.k_M_edges[iz][M + 1]
    print('k_M = {:.4f}: weight below bin = {:.3f}, inside = {:.3f}, above = {:.3f}, weight at k_m=0: {:.3f}'.format(
        k_M[M], U[kf < lo].sum(), U[(kf >= lo) & (kf < hi)].sum(), U[kf >= hi].sum(), U[kf == 0].sum()))
ax[0].set_xlim(0, 0.15)
ax[0].set_xlabel(r'$k_m$ [1/A]')
ax[0].set_ylabel(r'$U_{aMn}$')
ax[0].legend(fontsize=8, ncol=2)
ax[0].set_title(r"window rows, $\theta_a$ = {:.2f}-{:.2f}'".format(data_unc.theta_min_a_arcmin[ia_show], data_unc.theta_max_a_arcmin[ia_show]), fontsize=11)
ax2 = ax[0].twinx()
for name in CONT_MODELS:
    ax2.plot(kf, CONT_MODELS[name](kf * dAA_dMpc[iz], *ref_params[name]), color=MODEL_COLORS[name], lw=2, alpha=0.5)
ax2.set_ylabel('D (thick lines)')
ax2.set_ylim(0, 1.05)
# full rows in log scale, to see the tails
for M in range(0, Nk_M, 3):
    ax[1].semilogy(kf, np.abs(data_unc.U_ZaMn[iz, ia_show, M]), color='C{}'.format(M % 10), label=r'$k_M$={:.3f}'.format(k_M[M]))
ax[1].set_xlim(0, 1.0)
ax[1].set_ylim(1e-6, 1)
ax[1].set_xlabel(r'$k_m$ [1/A]')
ax[1].set_ylabel(r'$|U_{aMn}|$')
ax[1].legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# ### Window difference between the two stacks
#
# $\langle U^{\rm unc} P\rangle / \langle U^{\rm tru} P\rangle - 1$ with **no** distortion. If this is not ~0,
# part of the measured ratio is a window effect, not a continuum effect. The model accounts for this only
# if the likelihood uses the uncont window for the uncont data (it does).

# %%
fig, axs = plt.subplots(1, Nz, figsize=(4.5*Nz, 4), sharey=True)
for iz, ax in enumerate(axs):
    wdiff = convolve_and_rebin(data_unc, iz, Px_fine[iz]) / convolve_and_rebin(data_tru, iz, Px_fine[iz]) - 1
    for it in range(0, Nt_A, 2):
        ax.plot(k_M, wdiff[it], color=cmap[it], label=r"{:.1f}'".format(theta_A[it]))
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title('z = {:.1f}'.format(zs[iz]))
    ax.set_xlabel(r'$k_\parallel$ [1/A]')
axs[0].set_ylabel(r'$\langle U^{unc}P\rangle/\langle U^{tru}P\rangle - 1$')
axs[-1].legend(fontsize=8, ncol=2)
plt.tight_layout()

# %% [markdown]
# ## Fit both models to the measured ratio, with and without the window
#
# For each z and each model we fit $(\log_{10} k_C, p_C)$ to the measured ratio over the
# `THETA_RATIO_FIT` theta bins (all $k_M$), with diagonal errors:
#
# * **no window:** model = $D(k_M)$, the same for all $\theta_A$
# * **window:** model = $\langle U^{\rm unc}[D P]\rangle / \langle U^{\rm tru} P\rangle$
#
# We also take the *no-window* best fit and pass it through the window. That tells us how wrong the
# fitted parameters would be if the window were ignored.

# %%
LOG10KC_BOUNDS = (-5, 0)
PC_BOUNDS = (0.01, 10)

def fit_ratio(name, iz, with_window, theta_mask=theta_fit_mask, x0=None):
    its = np.where(theta_mask)[0]
    y = r_meas[iz, its]
    s = s_r[iz, its]
    good = np.isfinite(y) & np.isfinite(s) & (s > 0)

    def resid(p):
        kC, pC = 10**p[0], p[1]
        if with_window:
            m = model_ratio(name, iz, kC, pC)[its]
        else:
            m = np.broadcast_to(D_at_centres(name, iz, kC, pC), y.shape)
        return ((y - m) / s)[good]

    if x0 is None:
        x0 = [np.log10(ref_params[name][0]), ref_params[name][1]]
    # a few starting points to avoid local minima
    best = None
    for dx in [(0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.3)]:
        start = [np.clip(x0[0] + dx[0], LOG10KC_BOUNDS[0] + 0.01, LOG10KC_BOUNDS[1] - 0.01),
                 np.clip(x0[1] + dx[1], PC_BOUNDS[0] + 0.01, PC_BOUNDS[1] - 0.01)]
        res = least_squares(resid, start, bounds=([LOG10KC_BOUNDS[0], PC_BOUNDS[0]], [LOG10KC_BOUNDS[1], PC_BOUNDS[1]]))
        if best is None or res.cost < best.cost:
            best = res
    # approximate errors from the Jacobian
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac)
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.array([np.nan, np.nan])
    return {'kC': 10**best.x[0], 'pC': best.x[1], 'log10kC_err': err[0], 'pC_err': err[1],
            'chi2': 2 * best.cost, 'ndata': good.sum(), 'ndof': good.sum() - 2}


ratio_fits = {}
for iz in range(Nz):
    for name in CONT_MODELS:
        for ww in [False, True]:
            ratio_fits[(iz, name, ww)] = fit_ratio(name, iz, ww)

print('{:>4s} {:>5s} {:>8s} {:>9s} {:>15s} {:>12s} {:>12s}'.format('z', 'model', 'window', 'kC_Mpc', 'sig(log10 kC)', 'pC', 'chi2/dof'))
for (iz, name, ww), f in ratio_fits.items():
    print('{:4.1f} {:>5s} {:>8s} {:9.5f} {:15.3f} {:6.3f}±{:5.3f} {:7.1f}/{:<4d}'.format(
        zs[iz], name, str(ww), f['kC'], f['log10kC_err'], f['pC'], f['pC_err'], f['chi2'], f['ndof']))

# %% [markdown]
# **Note on Model 2 degeneracy.** For $x = k/k_C \gg 1$,
# $D_2 \approx (1 - 2x^{-3/2})^{p_C} \approx \exp(-2\,p_C\,k_C^{3/2}\,k^{-3/2})$, so in that regime only the combination
# $p_C k_C^{3/2}$ is constrained. If the Model-2 fit hits the `PC_BOUNDS` edge with a tiny $k_C$, it is sliding along
# this direction, and the individual $k_C$, $p_C$ errors are meaningless. Look at $\chi^2$ and at the curves instead.

# %%
for iz in range(Nz):
    for ww in [False, True]:
        f = ratio_fits[(iz, 'B2', ww)]
        print('z = {:.1f}, window = {:5s}: B2 combination pC * kC^1.5 = {:.3e}{}'.format(
            zs[iz], str(ww), f['pC'] * f['kC']**1.5, '   (pC at bound!)' if np.isclose(f['pC'], PC_BOUNDS[1]) else ''))

# %% [markdown]
# ### Best fits vs data, theta-averaged
#
# For each z: the measured ratio (averaged over the fitted $\theta$ bins with inverse-variance weights), and for each model:
#
# * solid: **window** fit, forward-modelled (what the likelihood compares to the data)
# * dotted: underlying $D(k_M)$ of the **window** fit (the "true" distortion it infers)
# * dashed: **no-window** fit, $D(k_M)$
# * dash-dot: **no-window** best-fit parameters passed through the window (error from ignoring the window)

# %%
def theta_avg(arr, iz, its):
    w = 1 / s_r[iz, its]**2
    w = np.where(np.isfinite(w), w, 0)
    return np.sum(w * arr, axis=0) / np.sum(w, axis=0)

its = np.where(theta_fit_mask)[0]
fig, axs = plt.subplots(2, Nz, figsize=(4.8*Nz, 7), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
for iz in range(Nz):
    w = 1 / s_r[iz, its]**2
    r_avg = theta_avg(r_meas[iz, its], iz, its)
    r_err = 1 / np.sqrt(np.sum(w, axis=0))
    axs[0, iz].errorbar(k_M, r_avg, r_err, color='k', marker='o', ls='none', ms=4, label='mocks')
    for name in CONT_MODELS:
        c = MODEL_COLORS[name]
        fw, fn = ratio_fits[(iz, name, True)], ratio_fits[(iz, name, False)]
        m_w = theta_avg(model_ratio(name, iz, fw['kC'], fw['pC'])[its], iz, its)
        m_n_through_w = theta_avg(model_ratio(name, iz, fn['kC'], fn['pC'])[its], iz, its)
        d_w = D_at_centres(name, iz, fw['kC'], fw['pC'])
        d_n = D_at_centres(name, iz, fn['kC'], fn['pC'])
        axs[0, iz].plot(k_M, m_w, '-', color=c)
        axs[0, iz].plot(k_M, d_w, ':', color=c)
        axs[0, iz].plot(k_M, d_n, '--', color=c)
        axs[0, iz].plot(k_M, m_n_through_w, '-.', color=c)
        axs[1, iz].plot(k_M, (r_avg - m_w) / r_err, '-o', color=c, ms=3)
        axs[1, iz].plot(k_M, (r_avg - d_n) / r_err, '--s', color=c, ms=3)
    axs[0, iz].set_title('z = {:.1f}'.format(zs[iz]))
    axs[1, iz].axhline(0, color='k', lw=0.5)
    axs[1, iz].set_xlabel(r'$k_\parallel$ [1/A]')
axs[0, 0].set_ylabel(r'$P^{unc}_\times / P^{tru}_\times$')
axs[1, 0].set_ylabel(r'(data-model)/$\sigma$')
handles = [Line2D([], [], color=MODEL_COLORS[n], label=n) for n in CONT_MODELS] + [
    Line2D([], [], color='k', ls='-', label='window fit (convolved)'),
    Line2D([], [], color='k', ls=':', label=r'window fit, $D(k_M)$'),
    Line2D([], [], color='k', ls='--', label=r'no-window fit, $D(k_M)$'),
    Line2D([], [], color='k', ls='-.', label='no-window fit, convolved')]
axs[0, -1].legend(handles=handles, fontsize=8, loc='lower right')
plt.tight_layout()

# %% [markdown]
# ### Residuals per theta bin (window fits)
#
# The model distortion is the same at every θ, but the window differs between θ bins. If the residuals
# depend on θ in a systematic way, the measured distortion depends on θ in a way the model can't capture.

# %%
for name in CONT_MODELS:
    fig, axs = plt.subplots(1, Nz, figsize=(4.5*Nz, 3.8), sharey=True)
    for iz, ax in enumerate(axs):
        f = ratio_fits[(iz, name, True)]
        m = model_ratio(name, iz, f['kC'], f['pC'])
        for it in its:
            ax.plot(k_M, (r_meas[iz, it] - m[it]) / s_r[iz, it], '-o', ms=3, color=cmap[it], label=r"{:.1f}'".format(theta_A[it]))
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title('{} | z = {:.1f} | $\\chi^2$={:.0f}/{}'.format(name, zs[iz], f['chi2'], f['ndof']), fontsize=11)
        ax.set_xlabel(r'$k_\parallel$ [1/A]')
    axs[0].set_ylabel(r'(data-model)/$\sigma$')
    axs[-1].legend(fontsize=7, ncol=2)
    plt.tight_layout()

# %% [markdown]
# ### Is the distortion θ-dependent? Per-θ-bin fits
#
# Fit each θ bin separately (with window). If $k_C$, $p_C$ drift with θ, no θ-independent $D(k)$ can
# fit all bins, whichever model you use.

# %%
per_theta = {}
for iz in range(Nz):
    for name in CONT_MODELS:
        x0 = [np.log10(ratio_fits[(iz, name, True)]['kC']), ratio_fits[(iz, name, True)]['pC']]
        for it in range(Nt_A):
            mask = np.zeros(Nt_A, dtype=bool)
            mask[it] = True
            per_theta[(iz, name, it)] = fit_ratio(name, iz, True, theta_mask=mask, x0=x0)

fig, axs = plt.subplots(3, Nz, figsize=(4.5*Nz, 9), sharex=True)
for iz in range(Nz):
    for name in CONT_MODELS:
        c = MODEL_COLORS[name]
        f = [per_theta[(iz, name, it)] for it in range(Nt_A)]
        kC = np.array([x['kC'] for x in f])
        kC_err = kC * np.log(10) * np.array([x['log10kC_err'] for x in f])
        axs[0, iz].errorbar(theta_A, kC, kC_err, color=c, marker='o', ms=3, label=name)
        axs[1, iz].errorbar(theta_A, [x['pC'] for x in f], [x['pC_err'] for x in f], color=c, marker='o', ms=3)
        axs[2, iz].plot(theta_A, [x['chi2'] / max(x['ndof'], 1) for x in f], color=c, marker='o', ms=3)
        # joint-fit values
        axs[0, iz].axhline(ratio_fits[(iz, name, True)]['kC'], color=c, ls=':')
        axs[1, iz].axhline(ratio_fits[(iz, name, True)]['pC'], color=c, ls=':')
    for r in range(3):
        axs[r, iz].axvspan(*THETA_RATIO_FIT, color='k', alpha=0.05)
        axs[r, iz].set_xscale('log')
    axs[0, iz].set_yscale('log')
    axs[1, iz].set_ylim(0, 1.1 * PC_BOUNDS[1])
    axs[0, iz].set_title('z = {:.1f}'.format(zs[iz]))
    axs[2, iz].set_xlabel(r"$\theta_A$ [arcmin]")
axs[0, 0].set_ylabel(r'$k_C$ [1/Mpc]')
axs[1, 0].set_ylabel(r'$p_C$')
axs[2, 0].set_ylabel(r'$\chi^2$/dof')
axs[0, 0].legend()
plt.tight_layout()

# %% [markdown]
# ## Full-likelihood fits (as in the real analysis)
#
# The ratio fits above divide out the Lyα model. The real analysis does not: it fits the uncont Px with
# $D \cdot P_{\rm Lya}$ and the full uncont covariance. Here we:
#
# 1. fit bias, beta to the **true-continuum** stack (no continuum model), for $\theta > $ `THETA_MIN_FULL`;
# 2. fix bias/beta to those values and fit $(k_C, p_C)$ to the **uncont** stack, with each model.
#
# If step 1 already has a poor χ², the problem is (at least partly) the Lyα model, not the distortion.
# If step 1 is fine but step 2 is poor, compare with the ratio fits above to see whether it's the model shape.
#
# These cells are slower, since each likelihood evaluation recomputes the Lyα Px. Set `iz_full` to the bins you want.

# %%
iz_full = [iz_ref]
data_cfg_full = {**data_cfg, 'theta_min_cut_arcmin': THETA_MIN_FULL}
data_tru_full = DESI_DR2(config={'data_file': fname_tru, **data_cfg_full})
data_unc_full = DESI_DR2(config={'data_file': fname_unc, **data_cfg_full})
print('theta bins in full fits:', np.round(data_tru_full.theta_centers_arcmin, 1))

# %%
iz_full = [0]

# %%
full_tru = {}
for iz in iz_full:
    z = zs[iz]
    cfg = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': False}
    th = Theory(z=z, fid_cosmo=cosmo, config=cfg)
    free = [FreeParameter(name='bias', min_value=-0.5, max_value=-0.01, ini_value=th.lya_model.default_lya_params['bias'], delta=0.01),
            FreeParameter(name='beta', min_value=0.1, max_value=5.0, ini_value=th.lya_model.default_lya_params['beta'], delta=0.1)]
    like = Likelihood(data=data_tru_full, theory=th, iz=iz)
    mini = Minimizer(Posterior(like, free), config={'verbose': False})
    mini.silence()
    mini.minimize(compute_hesse=True)
    full_tru[iz] = mini
    print('z = {:.1f}: true-cont fit, chi2 = {:.1f}, ndf = {}, best fit = {}'.format(
        z, mini.get_best_fit_chi2(), mini.post.get_ndf(), mini.get_best_fit_params()))
    mini.plot_best_fit(multiply_by_k=False, every_other_theta=True, datalabel='true-cont stack, z={:.1f}'.format(z))

# %%
full_unc = {}
for iz in iz_full:
    z = zs[iz]
    bf = full_tru[iz].get_best_fit_params()
    for name in CONT_MODELS:
        # start from the ratio fit (with window) for this model
        rf = ratio_fits[(iz, name, True)]
        cfg = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': True,
               'bias': bf['bias'], 'beta': bf['beta'], 'kC_Mpc': rf['kC'], 'pC': rf['pC']}
        th = ContTheory(z=z, fid_cosmo=cosmo, config=cfg, cont_model=name)
        # keep the starting point away from the prior edges (Model 2 can run to the pC bound, see above)
        ini_kC = np.clip(rf['kC'], 2e-5, 0.09)
        ini_pC = np.clip(rf['pC'], 0.05, 0.9 * 15.0)
        free = [FreeParameter(name='kC_Mpc', min_value=1e-5, max_value=1e-1, ini_value=ini_kC, delta=0.1 * ini_kC),
                FreeParameter(name='pC', min_value=0.01, max_value=15.0, ini_value=ini_pC, delta=0.02)]
        like = Likelihood(data=data_unc_full, theory=th, iz=iz)
        mini = Minimizer(Posterior(like, free), config={'verbose': False})
        mini.silence()
        mini.minimize(compute_hesse=True)
        full_unc[(iz, name)] = mini
        print('z = {:.1f}, {:5s}: uncont fit, chi2 = {:.1f}, ndf = {}, best fit = {}'.format(
            z, name, mini.get_best_fit_chi2(), mini.post.get_ndf(), mini.get_best_fit_params()))
        mini.plot_best_fit(multiply_by_k=False, every_other_theta=True,
                           datalabel='uncont stack, z={:.1f}'.format(z), theorylabel='{} (windowed)'.format(name))

# %% [markdown]
# ### Compare: full-likelihood vs ratio fits
#
# The full-likelihood $(k_C, p_C)$ should agree with the ratio fits (with window) if the Lyα model
# describes the true-cont stack well. A disagreement means the continuum parameters are absorbing
# Lyα-model residuals.

# %%
print('{:>4s} {:>5s} | {:>22s} | {:>22s} | {:>22s}'.format('z', 'model', 'ratio fit, no window', 'ratio fit, window', 'full likelihood'))
for iz in iz_full:
    for name in CONT_MODELS:
        fn, fw = ratio_fits[(iz, name, False)], ratio_fits[(iz, name, True)]
        bf = full_unc[(iz, name)].get_best_fit_params()
        print('{:4.1f} {:>5s} | kC={:.5f} pC={:.3f}  | kC={:.5f} pC={:.3f}  | kC={:.5f} pC={:.3f}'.format(
            zs[iz], name, fn['kC'], fn['pC'], fw['kC'], fw['pC'], bf['kC_Mpc'], bf['pC']))

# %%
# The underlying D(k) from each fitting method, plus the measured ratio averaged over the full-fit theta bins
its_full = np.where(theta_A >= THETA_MIN_FULL)[0]
fig, axs = plt.subplots(1, len(iz_full), figsize=(6.5*len(iz_full), 5), squeeze=False)
for j, iz in enumerate(iz_full):
    ax = axs[0, j]
    w = 1 / s_r[iz, its_full]**2
    ax.errorbar(k_M, theta_avg(r_meas[iz, its_full], iz, its_full), 1 / np.sqrt(w.sum(0)), color='k', marker='o', ls='none',
                label=r"measured ratio, $\theta>{}'$".format(THETA_MIN_FULL))
    for name in CONT_MODELS:
        c = MODEL_COLORS[name]
        bf = full_unc[(iz, name)].get_best_fit_params()
        fw = ratio_fits[(iz, name, True)]
        ax.plot(k_M, D_at_centres(name, iz, bf['kC_Mpc'], bf['pC']), ':', color=c, label=r'{}: full-like, $D(k_M)$'.format(name))
        ax.plot(k_M, theta_avg(model_ratio(name, iz, bf['kC_Mpc'], bf['pC'])[its_full], iz, its_full), '-', color=c,
                label='{}: full-like, convolved'.format(name))
        ax.plot(k_M, theta_avg(model_ratio(name, iz, fw['kC'], fw['pC'])[its_full], iz, its_full), '--', color=c,
                label='{}: ratio fit, convolved'.format(name))
    ax.set_title('z = {:.1f}'.format(zs[iz]))
    ax.set_xlabel(r'$k_\parallel$ [1/A]')
    ax.set_ylabel(r'$P^{unc}_\times / P^{tru}_\times$')
    ax.legend(fontsize=8)
plt.tight_layout()

# %%
iz = iz_ref
its = its_full
win_ratio = convolve_and_rebin(data_unc, iz, Px_fine[iz]) / convolve_and_rebin(data_tru, iz, Px_fine[iz])
fig, ax = plt.subplots()
ax.plot(k_M, theta_avg(win_ratio[its], iz, its), 'k-', label=r'$\langle U^{unc}P\rangle/\langle U^{tru}P\rangle$ (D=1)')
for name in CONT_MODELS:
  bf = full_unc[(iz, name)].get_best_fit_params()
  ax.plot(k_M, theta_avg(model_ratio(name, iz, bf['kC_Mpc'], bf['pC'], same_window=True)[its], iz, its), '--',
          color=MODEL_COLORS[name], label=f'{name}, same window')
  ax.plot(k_M, theta_avg(model_ratio(name, iz, bf['kC_Mpc'], bf['pC'])[its], iz, its), '-',
          color=MODEL_COLORS[name], label=f'{name}, own windows')
ax.errorbar(k_M, theta_avg(r_meas[iz, its], iz, its), color='grey', marker='o', ls='none', label='measured')
ax.axhline(1, c='k', lw=0.5); ax.legend(fontsize=8)
# check whether the windows are normalised the same way
print('sum_n U, unc vs tru (it_a=0, last few k_M):',
    data_unc.U_ZaMn[iz, 0, -3:].sum(-1), data_tru.U_ZaMn[iz, 0, -3:].sum(-1))

# %%
