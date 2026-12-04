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
# # Tutorial: Plot saved results from the minimizer

# %%
import numpy as np
import os
from cupix.inference.minimizer_funcs import plot_ellipse, plot_corner, load_mini_results
from cupix.likelihood.theory import Theory
import matplotlib.pyplot as plt
import copy
# %load_ext autoreload
# %autoreload 2


# %% [markdown]
# Set the zs and choice of z

# %%
zs = [2.2, 2.4, 2.6, 2.8]

# %%
# ls /pscratch/sd/m/mlokken/desi-lya/px/mocks/minimizer_fits/20261204_trucont_bias_beta_kp_dropk1 -lrth


# %%
# errors from 'single mock' without /sqrt(50) rescaling on the mocks
results_single_mock = []
freepars_single_mock = []
theories_single_mock = []
likes_single_mock = []
for iz in [0,1,2,3]:
    results_directory = "/pscratch/sd/m/mlokken/desi-lya/px/mocks/minimizer_fits/20260914_trucont_bias_beta_kp/"
    results_dict, free_params, data, cosmo, theory, like, setup_config, inf_config = load_mini_results(results_directory, filename=f"iminuit_results_{iz}.npz", setup_config_fname=f"setup_config_mini_z{iz}.yaml", inf_config_fname=f"inference_config_mini.yaml")
    results_single_mock.append(results_dict)
    freepars_single_mock.append(free_params)
    theories_single_mock.append(theory)
    likes_single_mock.append(like)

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
    results_stack_directory = "/pscratch/sd/m/mlokken/desi-lya/px/mocks/minimizer_fits/20260918_uncont_fix_cont/"
    if os.path.exists(results_stack_directory+f'iminuit_results_{iz}.npz'):
        # input the results from minimizer_pipeline.py here.
        results_dict, free_params, data, cosmo, theory, like, setup_config, inf_config = load_mini_results(results_stack_directory, filename=f"iminuit_results_{iz}.npz", setup_config_fname=f"setup_config_mini_z{iz}.yaml", inf_config_fname=f"inference_config_mini_z{iz}.yaml")
        results_uncont[iz] = results_dict
        freepars_uncont[iz] = free_params
        theories_uncont[iz] = theory
        likes_uncont[iz] = like
    results_stack_directory = "/pscratch/sd/m/mlokken/desi-lya/px/mocks/minimizer_fits/20261204_trucont_bias_beta_kp_dropk1/"
    if os.path.exists(results_stack_directory+f'iminuit_results_{iz}.npz'):
        
        
        results_dict, free_params, data, cosmo, theory, like, setup_config, inf_config = load_mini_results(results_stack_directory, filename=f"iminuit_results_{iz}.npz", setup_config_fname=f"setup_config_mini_z{iz}.yaml", inf_config_fname=f"inference_config_mini_z{iz}.yaml")
        results_trucont[iz] = results_dict
        freepars_trucont[iz] = free_params
        theories_trucont[iz] = theory
        likes_trucont[iz] = like

# %%
plot_corner(results_trucont[1], freepars_trucont[1], show_truth=False)

# %%
iz = 1
results_trucont[iz]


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
    results_single_mock_shifted = copy.deepcopy(results_single_mock[iz])
    results_single_mock_shifted['bias'] = true_vals['bias']
    results_single_mock_shifted['beta'] = true_vals['beta']
    
    if iz == 0:
        true_val_label = r"`Truth', $\xi_{{3D}}$ fits"
        trucont_label = "True-cont. stack"
        fitted_label = "Fitted-cont. stack"
        data_like = r'DR2-like 1$\sigma$'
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
    plot_ellipse(results_single_mock_shifted, 'bias','beta',  color="blue", ylabel=ylabel, xlabel=xlabel, linestyle='dashed', fill=False, nsig=2, include_point=False, label=data_like, ax=ax[m,n], xlim=xrange, ylim=yrange)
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
