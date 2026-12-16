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
# # Tutorial: Plot saved results from the minimizer

# %%
import numpy as np
import os
from cupix.inference.minimizer_funcs import plot_ellipse, plot_corner, load_mini_results
from cupix.likelihood.theory import Theory
import matplotlib.pyplot as plt
import copy
from getdist import MCSamples, plots
import h5py as h5
# %load_ext autoreload
# %autoreload 2


# %% [markdown]
# Set the zs and choice of z

# %%
zs = [2.2, 2.4, 2.6, 2.8]

# %%
results_uncont = [None] * 4
freepars_uncont = [None] * 4
theories_uncont = [None] * 4
likes_uncont = [None] * 4

results_trucont = [None] * 4
freepars_trucont = [None] * 4
theories_trucont = [None] * 4
likes_trucont = [None] * 4


for iz in [0,1,2,3]:
    results_stack_directory = "/pscratch/sd/m/mlokken/desi-lya/px/mocks/minimizer_fits/20261215_uncont_bias_beta_kp/"
    if os.path.exists(results_stack_directory+f'iminuit_results_{iz}.npz'):
        # input the results from minimizer_pipeline.py here.
        results_dict, free_params, data, cosmo, theory, like, setup_config, inf_config = load_mini_results(results_stack_directory, filename=f"iminuit_results_{iz}.npz", setup_config_fname=f"setup_config_mini_z{iz}.yaml", inf_config_fname=f"inference_config_mini_z{iz}.yaml")
        results_uncont[iz] = results_dict
        freepars_uncont[iz] = free_params
        theories_uncont[iz] = theory
        likes_uncont[iz] = like
    results_stack_directory = "/pscratch/sd/m/mlokken/desi-lya/px/mocks/minimizer_fits/20261208_trucont_bias_beta_kp/"
    if os.path.exists(results_stack_directory+f'iminuit_results_{iz}.npz'):
        
        
        results_dict, free_params, data, cosmo, theory, like, setup_config, inf_config = load_mini_results(results_stack_directory, filename=f"iminuit_results_{iz}.npz", setup_config_fname=f"setup_config_mini_z{iz}.yaml", inf_config_fname=f"inference_config_mini_z{iz}.yaml")
        results_trucont[iz] = results_dict
        freepars_trucont[iz] = free_params
        theories_trucont[iz] = theory
        likes_trucont[iz] = like

# %%
# ls /pscratch/sd/m/mlokken/desi-lya/px/dr2_analysis/loa/20261030_arinyo_paperbaseline_binfix/

# %%
import os
import numpy as np
import h5py as h5
import yaml
from getdist import MCSamples

# errors from DR2 data inference
data_fits = "/pscratch/sd/m/mlokken/desi-lya/px/dr2_analysis/loa/20261030_arinyo_paperbaseline_binfix/"
dr2_chain_fname = lambda iz: f"chain_z{iz}.h5"   # <-- adjust to the actual per-z file names in data_fits

# plot_ellipse draws Delta chi^2 = 1, 4 ellipses (enclosing 39.3% / 86.5% in 2D);
# use the same mass levels for the MCMC so sizes are directly comparable.
# dr2_contour_mass = [1 - np.exp(-0.5 * s**2) for s in (1, 2)]
# just use regular, they are such different size anyway
dr2_contour_mass = [0.68, 0.95]
def load_dr2_samples(iz, default_burnin_frac=0.3):
    """Read a chain saved as h5 ('chain' dataset of shape (nsteps, nwalkers, npar),
    parameter names in attrs['gdnames']) and return a getdist MCSamples."""
    with h5.File(os.path.join(data_fits, dr2_chain_fname(iz)), "r") as f:
        chain = f["chain"][:]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f.attrs["gdnames"]]

    # burn-in: use the value recorded by the run if it's there, else a fixed fraction
    nburnin = 200
    
    flat = chain[nburnin:].reshape(-1, chain.shape[-1])
    # thin
    thin = 5
    flat = flat[::thin]
    return MCSamples(samples=flat, names=names)

def plot_dr2_contours(ax, iz, px="bias", py="beta", color="black", label=None, center=None):
    """center: dict with px, py values to recentre the posterior mean on (e.g. true_vals).
    Only the position changes; the shape and size of the contours stay the same."""
    samples = load_dr2_samples(iz)
    dens = samples.get2DDensity(px, py)
    levels = np.sort(dens.getContourLevels(dr2_contour_mass))
    x, y = dens.x, dens.y
    if center is not None:
        x = x - samples.mean(px) + center[px]
        y = y - samples.mean(py) + center[py]
    ax.contour(x, y, dens.P, levels=levels, colors=color,
               linestyles=["--", "-"], linewidths=1.2)   # outer dashed, inner solid
    if label is not None:
        ax.plot([], [], color=color, lw=1.2, label=label)   # legend proxy
    # get xlim and ylim a bit outside the contours, trimming outliers
    xmin, xmax = np.percentile(x, [0.5, 99.5])
    ymin, ymax = np.percentile(y, [0.5, 99.5])
    xrange = [xmin - 0.05*(xmax-xmin), xmax + 0.05*(xmax-xmin)]
    yrange = [ymin - 0.05*(ymax-ymin), ymax + 0.05*(ymax-ymin)]
    return xrange, yrange

fig, ax = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False, figsize=[8,8])

for iz in [0,1,2,3]:
    true_val_label = None
    trucont_label = None
    fitted_label = None
    data_like = None
    dr2_label = None
    n = iz % 2
    m = iz // 2
    true_vals = {'bias':theories_trucont[iz].get_param('bias'), 'beta':theories_trucont[iz].get_param('beta'), 'kp':theories_trucont[iz].get_param('kp_Mpc')}
    xsigma = 15
    if iz == 0:
        true_val_label = r"'Truth', $\xi_{{3D}}$ fits"
        trucont_label = "True-cont. stack"
        fitted_label = "Fitted-cont. stack"
        data_like = r'DR2-like 2$\sigma$'
        dr2_label = "DR2 data (MCMC)"
        xlabel=""
    
    
    # xrange = [true_vals['bias'] - xsigma*results_uncont[iz]['bias_err'], true_vals['bias'] + xsigma*results_uncont[iz]['bias_err']]
    # yrange = [true_vals['beta'] - xsigma*results_uncont[iz]['beta_err'], true_vals['beta'] + xsigma*results_uncont[iz]['beta_err']]
    if iz==2 or iz==3:
        xlabel="$b$"
    if iz == 0 or iz == 2:
        ylabel = r'$\beta$'
    else:
        ylabel = ""

    # DR2 MCMC contours first, so they're in the legend and in the file saved by plot_ellipse below
    xrange, yrange = plot_dr2_contours(ax[m,n], iz, color="black", label=dr2_label, center=true_vals)
    if iz==1:
        xrange = [-.17, -.11]
        yrange = [1.1, 2.1]
    plot_ellipse(results_trucont[iz], 'bias','beta', color="green", label=trucont_label, title=f"z={zs[iz]}", ylabel=ylabel, xlabel=xlabel,  ax=ax[m,n], xlim=xrange, ylim=yrange)
    plot_ellipse(results_uncont[iz], 'bias','beta',  true_vals=true_vals, true_val_label=true_val_label, color="orange", label=fitted_label, ylabel=ylabel, xlabel=xlabel, ax=ax[m,n], xlim=xrange, ylim=yrange, outdir='../../plots', outfile='4z_biasbeta_mock_trucont_fitted_toxi3d.pdf')

# %%
fig, ax = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False, figsize=[8,8])


for iz in [0,1,2,3]:
    true_val_label = None
    trucont_label = None
    fitted_label = None
    data_like = None
    n = iz % 2
    m = iz // 2
    true_vals = {'bias':theories_trucont[iz].get_param('bias'), 'beta':theories_trucont[iz].get_param('beta'), 'kp':theories_trucont[iz].get_param('kp_Mpc')}
    
    if iz == 0:
        true_val_label = r"`Truth', $\xi_{{3D}}$ fits"
        trucont_label = "True-cont. stack"
        fitted_label = "Fitted-cont. stack"
        data_like = r'DR2-like 2$\sigma$'
        xlabel=""
    if iz == 1:
        # xrange = [-.17,-0.09]
        # yrange = [1.2,2.0]
        xrange = [-.3,-0.09]
        yrange = [1.2,2.0]
        xlabel=""
    elif iz == 0:
        xrange = [-.15,-.09]
        yrange = [1.2,2.0]
    else:
        xrange = [-.3,-.07]
        yrange = [0,3]
        xlabel="$b$"
    if iz == 0 or iz == 2:
        ylabel = r'$\beta$'
    else:
        ylabel = ""
    
    plot_ellipse(results_trucont[iz], 'bias','beta', color="green", label=trucont_label, title=f"z={zs[iz]}", ylabel=ylabel, xlabel=xlabel,  ax=ax[m,n], xlim=xrange, ylim=yrange)
    plot_ellipse(results_uncont[iz], 'bias','beta',  true_vals=true_vals, true_val_label=true_val_label, color="orange", label=fitted_label, ylabel=ylabel, xlabel=xlabel, ax=ax[m,n], xlim=xrange, ylim=yrange, outdir='../../plots', outfile='4z_biasbeta_mock_trucont_fitted_toxi3d.pdf')
    # plot a contour of the single mock results        


# %%
xranges = []
for iz in [0,1,2,3]:
    if theories_trucont[iz] is not None:
        true_vals = {'bias':theories_trucont[iz].get_param('bias'), 'beta':theories_trucont[iz].get_param('beta'), 'kp':theories_trucont[iz].get_param('kp_Mpc')}
        true_val_label = r"$\xi_{{3D}}$ fit"
        ax1 = plot_ellipse(results_trucont[iz], 'bias','beta', true_vals=true_vals, true_val_label=true_val_label, color="green", label="True-continuum stack", title=f"z={zs[iz]}", ylabel=r'$\beta$', xlabel='$b$', xlim=[-.13,-.09], ylim=[1.5,1.9])
        plot_ellipse(results_uncont[iz], 'bias','beta', ax=ax1, color="orange", label="Fitted-continuum stack", ylabel=r'$\beta$', xlabel='$b$')
        # plot a contour of the single mock results
        plot_ellipse(results_single_mock[iz], 'bias','beta', ax=ax1, color="blue", ylabel=r'$\beta$', xlabel='$b$', linestyle='dashed', fill=False, nsig=1, include_point=False, label=r'DR2-like 1$\sigma$')


# %%
zs

# %%

for iz in [0,1,2,3]:
    likes_trucont[iz].plot_px(params={'bias':results_trucont[iz]['bias'], 'beta':results_trucont[iz]['beta'], 'kp_Mpc':results_trucont[iz]['kp_Mpc']}, theorylabel="True-continuum fit", title=f'z={zs[iz]}')
    # likes_uncont[iz].plot_px(params={'bias':results_uncont[iz]['bias'], 'beta':results_uncont[iz]['beta'], 'kp_Mpc':results_uncont[iz]['kp_Mpc']}, theorylabel="Fitted-continuum fit")

# %%
import matplotlib as mpl
mpl.rcParams.update({'font.size': 15})

# %%
# plot that as a four-panel figure
fig, ax = plt.subplots(2, 2, figsize=(11, 9), sharex=False)
# set font size

for iz in range(4):
    true_vals = {'bias':theories_trucont[iz].get_param('bias'), 'beta':theories_trucont[iz].get_param('beta'), 'kp':theories_trucont[iz].get_param('kp_Mpc')}
    
    ax_i = ax[iz//2, iz%2]
    label1 = None
    label2 = None
    true_label = None
    latex_label_x = ""
    latex_label_y = ""
    if iz ==0:
        label1 = "True-\ncontinuum"
        label2 = "Fitted-\ncontinuum"
        true_label = r"$\xi_{{3D}}$ fit"
        latex_label_y = r'$\beta$'
    elif iz==3 or iz==4:
        latex_label_x = "b"
    elif iz==2:
        latex_label_y = r'$\beta$'
        latex_label_x = "b"
    plot_ellipse(results_trucont[iz], 'bias','beta',ax=ax_i, color="green", label=label1, true_vals=true_vals, true_val_label=true_label, title=f"z={zs[iz]}", latex_label_y=latex_label_y, latex_label_x=latex_label_x)
    plot_ellipse(results_uncont[iz], 'bias','beta', ax=ax_i, color="orange", label=label2, latex_label_y=latex_label_y, latex_label_x=latex_label_x)
plt.tight_layout()


# %%
likes[0].plot_px()

# %%
