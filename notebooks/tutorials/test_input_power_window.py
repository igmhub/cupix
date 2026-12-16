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
# # Testing a known input power through the `cupix` window convolution
#
# This notebook checks the `cupix` forward model against Gaussian mocks generated from a **known input power spectrum**.
# The input is `InputPower` from `cupix/likelihood/test_theory.py`, with a top-hat **spike** added. A sharp feature like this makes the effect of the window matrix easy to see.
#
# Steps:
# 1. Load the measured Px, covariance and window matrices from the mock file with `DESI_DR2`.
# 2. Set up `TestTheory`, which returns the input Px (the same at every separation $\theta$).
# 3. Look at the input power on the FFT grid $k_m$, including the spike.
# 4. Use `Likelihood` to convolve the input with the window $U_{aMn}$ and rebin it in $\theta$ with the weights $V_{aM}$.
# 5. Compare the result to the measurement with `Likelihood.plot_px` and `plotting.plot_px_multiz`.
#
# **Spike definition** (`InputPower.get_power`): a multiplicative top-hat. Starting at the grid point closest to `k_spike`, `spike_width_npix` consecutive points of the k array are multiplied by `spike_height`.
# The spike therefore extends **upward** from `k_spike` and depends on the grid it is evaluated on. Here that is the FFT grid of the measurement, `data.k_m` (spacing $2\pi/L_\mathrm{fft}$), which is the grid the `Likelihood` uses.

# %% [markdown]
# ## 0. Imports and settings

# %%
import numpy as np
import matplotlib.pyplot as plt

from cupix.px_data.data_DESI_DR2 import DESI_DR2
from cupix.likelihood.test_theory import TestTheory
from cupix.likelihood.likelihood import Likelihood
from cupix.likelihood.plotting import plot_px_multiz

# %%
# mock measurement made from the known input power (with spike and sky lines)
data_file = (
    "/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/gaussian/wres/analysis-10/"
    "uncontaminated/2026-12-02_spike_skylines/bf3_binned_out_px-zbins_4-thetabins_20_w_res_w_p1d.hdf5"
)

# input power used to generate the mocks
input_config = {
    "P0": 0.5,
    "k0": 0.1,
    "kF": 1.0,
    "f_px": 0.7,
    "add_spike": True,
    "k_spike": 0.6,
    "spike_width_npix": 16,
    "spike_height": 1.5,
}

# the input Px does not depend on theta, so there is no need to average the theory within theta bins
like_config = {"N_theta_average": 1, "verbose": False}

# %% [markdown]
# ## 1. Load the measurement
#
# No $\theta$ or $k$ cuts are applied, so the full window matrix (all $k_m$ modes) is used.

# %%
data = DESI_DR2({"data_file": data_file})

print("redshifts:", data.z)
print("N_fft = {}, L_fft = {} A, dk = 2pi/L = {:.5f} 1/A".format(data.N_fft, data.L_fft, 2 * np.pi / data.L_fft))
print("fine k_m grid: {} modes, from {:.4f} to {:.4f} 1/A".format(len(data.k_m[0]), data.k_m[0][0], data.k_m[0][-1]))
print("coarse k_M bins:", len(data.k_M_edges[0]) - 1, "from", data.k_M_edges[0][0], "to", data.k_M_edges[0][-1])
print("coarse theta_A bins [arcmin]:")
for tmin, tmax in zip(data.theta_min_A_arcmin, data.theta_max_A_arcmin):
    print("   {:7.3f} - {:7.3f}".format(tmin, tmax))
print("shapes: Px_ZAM", data.Px_ZAM.shape, "| U_ZaMn", data.U_ZaMn.shape, "| V_ZaM", data.V_ZaM.shape)

# %% [markdown]
# **Check:** the file name ends in `w_p1d`. If the first $\theta$ bin printed above starts at 0 (P1D, the auto-power of each skewer), the input for that bin is P1D, **not** $f_\mathrm{px}\,$P1D. `TestTheory` always returns Px, so in that case the model for that bin will be low by a factor `f_px` = 0.7.

# %% [markdown]
# ## 2. Input power on the FFT grid
#
# The spike covers the `spike_width_npix` grid points starting from the point closest to `k_spike`.

# %%
iz_plot = 0
k_m = np.asarray(data.k_m[iz_plot])
theory = TestTheory(z=data.z[iz_plot], config=input_config)
inp = theory.input_power

p1d_m = inp.get_true_p1d(k_m)
px_m = inp.get_true_px(k_m)

# same power without the spike, for reference
inp_nospike = TestTheory(z=data.z[iz_plot], config={**input_config, "add_spike": False}).input_power
px_m_nospike = inp_nospike.get_true_px(k_m)

i0 = np.argmin(np.abs(k_m - input_config["k_spike"]))
i1 = i0 + input_config["spike_width_npix"] - 1
print("spike covers k_m[{}:{}] = {:.4f} to {:.4f} 1/A (width {:.4f} 1/A)".format(
    i0, i1 + 1, k_m[i0], k_m[i1], k_m[i1] - k_m[i0] + (k_m[1] - k_m[0])))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(k_m, k_m * px_m, label="input Px (with spike)")
ax.plot(k_m, k_m * px_m_nospike, ls="--", label="input Px (no spike)")
ax.plot(k_m, k_m * p1d_m, ls=":", label="input P1D (with spike)")
ax.axvspan(k_m[i0], k_m[i1], color="k", alpha=0.1, lw=0)
ax.set_xlim(0, 1.5)
ax.set_xlabel(r"$k_m$ [$\AA^{-1}$]")
ax.set_ylabel(r"$k\,P(k)$")
ax.set_title("Input power on the FFT grid")
ax.legend()
plt.show()

# %% [markdown]
# ## 3. Window-convolved, theta-rebinned prediction
#
# `Likelihood.get_convolved_px` evaluates the theory on the fine $(\theta_a, k_m)$ grid. It then convolves each fine $\theta_a$ bin with its window $U_{aMn}$ and averages the fine bins within each coarse $\theta_A$ bin, weighted by $V_{aM}$.

# %%
likes, theories = {}, {}
for iz in range(len(data.z)):
    theories[iz] = TestTheory(z=data.z[iz], config=input_config)
    likes[iz] = Likelihood(data=data, theory=theories[iz], iz=iz, config=like_config)

like = likes[iz_plot]
px_conv = like.get_convolved_px()          # (N_theta_A, N_k_M)
k_M = 0.5 * (data.k_M_edges[iz_plot][:-1] + data.k_M_edges[iz_plot][1:])
print("convolved prediction shape:", px_conv.shape)

# %% [markdown]
# ### How the window smooths the spike
#
# Compare the input evaluated at the $k_M$ bin centres (no window) with the window-convolved prediction for a few $\theta_A$ bins.

# %%
px_unconv_M = inp.get_true_px(k_M)

fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax[0].plot(k_M, k_M * px_unconv_M, "k--", lw=2, label="input at $k_M$ centres (no window)")
colors = plt.cm.viridis(np.linspace(0, 1, px_conv.shape[0]))
for it_A in range(0, px_conv.shape[0], 3):
    lab = r"window-convolved, $\theta_A$={:.2f}'".format(data.theta_centers_arcmin[it_A])
    ax[0].plot(k_M, k_M * px_conv[it_A], color=colors[it_A], label=lab)
    ax[1].plot(k_M, px_conv[it_A] / px_unconv_M - 1, color=colors[it_A])
for a in ax:
    a.axvspan(k_m[i0], k_m[i1], color="k", alpha=0.1, lw=0)
ax[0].set_ylabel(r"$k\,P_\times$")
ax[1].set_ylabel("convolved / input - 1")
ax[1].set_xlabel(r"$k_M$ [$\AA^{-1}$]")
ax[1].axhline(0, color="k", lw=0.5)
ax[0].set_title("z = {:.2f}".format(data.z[iz_plot]))
ax[0].legend(fontsize="small")
plt.show()

# %% [markdown]
# ## 4. Compare to the measurement with `Likelihood.plot_px`
#
# There are no free parameters (`n_free_p=0`), so the $\chi^2$ and probability test the forward model directly: input power → window → rebinning. Residuals are in units of the measurement's $\sigma$.

# %%
like.plot_px(
    multiply_by_k=False,
    every_other_theta=True,
    include_chi2=True,
    include_probability=True,
    n_free_p=0,
    theorylabel="Input power, windowed",
    datalabel="Gaussian mock",
    title="z = {:.2f}".format(data.z[iz_plot]),
    xshade=[k_m[i0], k_m[i1]],
    connect_residuals=True
)

# %% [markdown]
# The same plot with residuals relative to the theory, to see the fractional mismatch around the spike:

# %%
like.plot_px(
    multiply_by_k=True,
    every_other_theta=True,
    residual_to_theory=True,
    ylim2=[-0.1, 0.1],
    include_chi2=True,
    include_probability=False,
    n_free_p=0,
    theorylabel="Input power, windowed",
    datalabel="Gaussian mock",
    title="z = {:.2f}".format(data.z[iz_plot]),
    xshade=[k_m[i0], k_m[i1]],
)

# %% [markdown]
# ## 5. All redshifts with `plot_px_multiz`

# %%
fig, axes = plot_px_multiz(
    data,
    likelihoods=likes,
    n_free_p=0,
    multiply_by_k=True,
    every_other_theta=True,
    include_chi2=True,
    include_probability=True,
    theorylabel="Input power, windowed",
    datalabel="Gaussian mock",
    xshade=[k_m[i0], k_m[i1]],
)

# %% [markdown]
# ## 6. $\chi^2$ summary per redshift and $\theta_A$ bin
#
# Each $\theta_A$ bin has $N_{k_M}$ data points and no free parameters, so the expected $\chi^2$ per bin is about $N_{k_M}$.

# %%
for iz, lk in likes.items():
    chi2_tot, info = lk.get_chi2(return_info=True)
    chi2_A = -2 * info["log_like_all"]
    n_M = data.Px_ZAM.shape[2]
    print("z = {:.2f}: chi2 = {:.1f} for {} points, prob = {:.3f}".format(
        data.z[iz], chi2_tot, lk.get_ndata(), lk.get_probability()))
    print("    chi2 per theta_A bin (expect ~{}):".format(n_M), np.round(chi2_A, 1))

# %%

# %%
