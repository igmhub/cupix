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
# # Fitting continuum distortion from the stack of many mocks

# %%
import numpy as np
import matplotlib.pyplot as plt
import h5py as h5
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

# %% [markdown]
# ### Read the Px from the stack of 50 mocks

# %%
# ls /global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks_dec_2026/stacked_outputs/uncontaminated

# %%
mockdir = "/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks_dec_2026/stacked_outputs/"
true_fname = mockdir + "tru_cont/tru_cont_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"
unc_fname = mockdir + "uncontaminated/uncontaminated_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"
tru_data = DESI_DR2(config={'data_file':true_fname, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':20.0})
unc_data = DESI_DR2(config={'data_file':unc_fname, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':20.0})

# %%
from matplotlib.lines import Line2D

# check out the differences
# get the central value of each redshift bin, of length Nz
zs = tru_data.z
# get a 1D array of central values of the measured k bins, of length Nk_M
k_M = tru_data.k_M_centers_AA
# get two 1D arrays with the edges of each theta bin, of length Nt_A each
theta_A_min = tru_data.theta_min_A_arcmin
theta_A_max = tru_data.theta_max_A_arcmin
# native binning (no rebinning)
Nz, Nt_a, Nk_M, Nk_m = tru_data.U_ZaMn.shape
print(f"native binning: Nz={Nz}, Nt_a={Nt_a}, Nk_m={Nk_m}")
# rebinned values
Nz, Nt_A, Nk_M = tru_data.Px_ZAM.shape
print(f"rebinned values: Nz={Nz}, Nt_A={Nt_A}, Nk_M={Nk_M}")

def plot_theta_bin(data, iz, it_M, ls = 'solid'):
    colors = plt.get_cmap('tab10')
    label = r"${:.2f}' < \theta < {:.2f}'$".format(theta_A_min[it_M], theta_A_max[it_M])
    # 1D array with measured Px, length Nk_M
    Px = data.Px_ZAM[iz][it_M]
    # get also errorbars
    sig_Px = np.sqrt(np.diagonal(data.cov_ZAM[iz][it_M]))
#    print(len(k_M), len(Px), len(sig_Px))
    plt.errorbar(k_M, Px, sig_Px, label=label, ls=ls, color=colors(it_M))
def plot_z_bin(data, iz, its_M, ls= 'solid', show_legend=True):
    
    for it_M in its_M[::3]:
        plot_theta_bin(data=data, iz=iz, it_M=it_M, ls=ls)
    plt.title('DESI DR2 at z={:.1f}'.format(zs[iz]))
    if show_legend:
        plt.legend(fontsize=10)
    plt.xlabel(r'$k_\parallel$ [1/A]')
    plt.ylabel(r'$P_\times(\theta, k_\parallel)$ [A]')
#    print(len(k_M), len(Px), len(sig_Px))
    if show_legend:
                
        # Get existing legend entries
        handles, labels = plt.gca().get_legend_handles_labels()

        # Add line-style entries
        handles.extend([
            Line2D([0], [0], color='k', linestyle='-',  label='true-cont'),
            Line2D([0], [0], color='k', linestyle='--', label='uncontam'),
            
        ])

        plt.legend(handles=handles)
for iz in range(4):
    
    plt.figure(figsize=[8,3])
    plot_z_bin(tru_data, iz=iz, its_M=range(Nt_A))
    plot_z_bin(unc_data, iz=iz, its_M = range(Nt_A), ls='dashed', show_legend=False)
    


# %% [markdown]
# ### Start by fitting bias/beta from the stack of true-continuum mocks (one-z at a time)

# %%
# define fiducial cosmo
cosmo = cosmology.Cosmology()
# starting point for Lya bias parameters in mocks
default_lya_model = 'best_fit_arinyo_from_colore'

# %%
# set free parameters
bias = FreeParameter(
    name='bias',
    min_value=-0.5,
    max_value=-0.01,
    ini_value=-0.15,
    delta=0.01,   
)
beta = FreeParameter(
    name='beta',
    min_value=0.1,
    max_value=5.0,
    ini_value=1.5,
    delta=0.1,
)
free_params = [bias, beta]
for par in free_params:
    print(par.name, par.ini_value)

# %%
true_minis = []
for iz, z in enumerate(tru_data.z): 
    theory = Theory(z=z, fid_cosmo=cosmo, 
                    config={'verbose': True, 'default_lya_model': default_lya_model, 'include_continuum': False})
    # reset bias/beta 
    assert free_params[0].name == 'bias'
    free_params[0].ini_value = theory.lya_model.default_lya_params['bias']
    assert free_params[1].name == 'beta'
    free_params[1].ini_value = theory.lya_model.default_lya_params['beta'] 
    like = Likelihood(data=tru_data, theory=theory, iz=iz, config={'verbose':True})
    post = Posterior(like, free_params, config={'verbose': True})
    mini = Minimizer(post, config={'verbose':True})
    true_minis.append(mini)

# %%
for mini in true_minis:
    z = mini.post.like.theory.z
    print('--------- z = {:.2f} -------'.format(z))
    # number of data points (per z bin)
    Nz, Nt_A, Nk_M = mini.post.like.data.Px_ZAM.shape
    Ndp = Nt_A * Nk_M
    # silence and minimize
    mini.silence()
    mini.minimize(compute_hesse=True)
    chi2 = mini.get_best_fit_chi2()
    best_fit = mini.get_best_fit_params()
    print('best fit chi2 and params')
    print(z, Ndp, chi2, best_fit)
    mini.plot_ellipse(pname_x='bias', pname_y='beta', nsig=2)
    label=""
    for key, par in mini.get_best_fit_params().items():
        label += "{} = {:.3f}   ".format(key, par)
    mini.plot_best_fit(multiply_by_k=False, theorylabel=label, datalabel='Stack (true continuum)')

# %%
if True:
    z = [ mini.post.like.theory.z for mini in true_minis]
    val = [ mini.get_best_fit_value('bias', return_hesse=True)[0] for mini in true_minis]
    err = [ mini.get_best_fit_value('bias', return_hesse=True)[1] for mini in true_minis]
    plt.errorbar(z, val, err, label='Px fits')
    val = [ mini.post.like.theory.lya_model.default_lya_params['bias'] for mini in true_minis ]
    plt.plot(z, val, 'ro', label='Xi3D fits')
    plt.xlabel('z')
    plt.ylabel('bias')
    plt.legend()

# %%
if True:
    z = [ mini.post.like.theory.z for mini in true_minis]
    val = [ mini.get_best_fit_value('beta', return_hesse=True)[0] for mini in true_minis]
    err = [ mini.get_best_fit_value('beta', return_hesse=True)[1] for mini in true_minis]
    plt.errorbar(z, val, err, label='Px fits')
    val = [ mini.post.like.theory.lya_model.default_lya_params['beta'] for mini in true_minis ]
    plt.plot(z, val, 'ro', label='Xi3D fits')
    plt.xlabel('z')
    plt.ylabel('beta')
    plt.legend()

# %% [markdown]
# ### Now fit continuum-fitted mocks (fixed bias/beta)

# %%
free_params = []
free_params.append(FreeParameter(
    name='kC_Mpc',
    min_value=1e-4,
    max_value=1e-1,
    ini_value=0.01,
    delta=0.001
))
free_params.append(FreeParameter(
    name='pC',
    min_value=0.01,
    max_value=2.0,
    ini_value=1.0,
    delta=0.01
))
for par in free_params:
    print(par.name, par.ini_value)

# %%
unco_minis = []
for iz, z in enumerate(unc_data.z): 
    config={'verbose': True, 'default_lya_model': default_lya_model, 'include_continuum': True}
    config['bias'] = true_minis[iz].get_best_fit_value('bias') 
    config['beta'] = true_minis[iz].get_best_fit_value('beta') 
    theory = Theory(z=z, fid_cosmo=cosmo, config=config)
    like = Likelihood(data=unc_data, theory=theory, iz=iz, config={'verbose':True})
    post = Posterior(like, free_params, config={'verbose': True})
    mini = Minimizer(post, config={'verbose':True})
    print('initial chi2', like.get_chi2())
    unco_minis.append(mini)

# %%
for mini in unco_minis:
    z = mini.post.like.theory.z
    print('--------- z = {:.2f} -------'.format(z))
    # number of data points (per z bin)
    Nz, Nt_A, Nk_M = mini.post.like.data.Px_ZAM.shape
    Ndp = Nt_A * Nk_M
    # silence and minimize
    mini.silence()
    mini.minimize(compute_hesse=True)
    chi2 = mini.get_best_fit_chi2()
    best_fit = mini.get_best_fit_params()
    print('best fit chi2 and params')
    print(z, Ndp, chi2, best_fit)
    mini.plot_ellipse(pname_x='kC_Mpc', pname_y='pC', nsig=2)
    label=""
    for key, par in mini.get_best_fit_params().items():
        label += "{} = {:.3f}   ".format(key, par)
    mini.plot_best_fit(multiply_by_k=False, theorylabel=label, datalabel='Stack (uncontaminated)')

# %%
if True:
    z = [ mini.post.like.theory.z for mini in unco_minis]
    val = [ mini.get_best_fit_value('kC_Mpc', return_hesse=True)[0] for mini in unco_minis]
    err = [ mini.get_best_fit_value('kC_Mpc', return_hesse=True)[1] for mini in unco_minis]
    plt.errorbar(z, val, err, label='Px fits')
    plt.xlabel('z')
    plt.ylabel('kC_Mpc')
    plt.tight_layout()
    plt.savefig('kC_Mpc_z.png')

# %%
if True:
    z = [ mini.post.like.theory.z for mini in unco_minis]
    val = [ mini.get_best_fit_value('pC', return_hesse=True)[0] for mini in unco_minis]
    err = [ mini.get_best_fit_value('pC', return_hesse=True)[1] for mini in unco_minis]
    plt.errorbar(z, val, err, label='Px fits')
    plt.xlabel('z')
    plt.ylabel('pC')
    plt.tight_layout()
    plt.savefig('pC_z.png')

# %%
if True:
    z = [ mini.post.like.theory.z for mini in unco_minis]
    ini_chi2 = [ mini.post.like.get_chi2() for mini in unco_minis]
    best_fit_chi2 = [ mini.get_best_fit_chi2() for mini in unco_minis]
    plt.plot(z, ini_chi2, label=r'initial $\chi^2$')
    plt.plot(z, best_fit_chi2, label=r'best-fit $\chi^2$')
    plt.plot(z, 0.1*Ndp*np.ones_like(z), label='Number of data points / 10')
    plt.xlabel('z')
    plt.legend()

# %%
for mini in unco_minis:
    z = mini.post.like.theory.z
    print(z, mini.get_best_fit_params())

# %%
unco_minis[iz].post.like

# %%
# plot the ratio of uncontaminated to tru-continuum mocks, along with the ratio of the best-fit models
for iz in range(4):
    bestfit_pars_trucont = true_minis[iz].get_best_fit_params()
    bestfit_pars_uncont = unco_minis[iz].get_best_fit_params()
    
    model_ratio = np.average(unco_minis[iz].post.like.get_convolved_px(bestfit_pars_uncont)[0:8] / true_minis[iz].post.like.get_convolved_px(bestfit_pars_trucont)[0:8], axis=0)
    data_ratio  = np.average(unc_data.Px_ZAM[iz][0:8] / tru_data.Px_ZAM[iz][0:8], axis=0)
    
    plt.figure(figsize=[8,3])
    plt.title('z={:.2f}'.format(tru_data.z[iz]))
    plt.plot(k_M, model_ratio, 'k-', label='best-fit model ratio')
    plt.plot(k_M, data_ratio, 'ro', label='data ratio', ls='dashed')
    plt.legend()
    plt.ylim([0.7,1.0])
    plt.xlim([0.0, 0.3])


# %%
cmap = plt.cm.viridis(np.linspace(0, 1, Nt_A))

# plot ratio per theta bin
for iz in range(4):
    bestfit_pars_trucont = true_minis[iz].get_best_fit_params()
    bestfit_pars_uncont = unco_minis[iz].get_best_fit_params()
    
    model_ratio = unco_minis[iz].post.like.get_convolved_px(bestfit_pars_uncont)[0:8] / true_minis[iz].post.like.get_convolved_px(bestfit_pars_trucont)[0:8]
    data_ratio  = unc_data.Px_ZAM[iz][0:8] / tru_data.Px_ZAM[iz][0:8]
    
    plt.figure(figsize=[8,3])
    plt.title('z={:.2f}'.format(tru_data.z[iz]))
    for it_M in range(8):
        plt.plot(k_M, model_ratio[it_M], label='best-fit model ratio' if it_M==0 else "", color=cmap[it_M])
        plt.plot(k_M, data_ratio[it_M], 'ro', label='data ratio' if it_M==0 else "",  color=cmap[it_M])
    plt.legend()
    plt.ylim([0.7,1.0])
    plt.xlim([0.0, 0.15])

# %%
# plot theory-data residuals per theta bin
for iz in range(4):
    bestfit_pars_trucont = true_minis[iz].get_best_fit_params()
    bestfit_pars_uncont = unco_minis[iz].get_best_fit_params()
    
    model_ratio = unco_minis[iz].post.like.get_convolved_px(bestfit_pars_uncont)[0:8] / true_minis[iz].post.like.get_convolved_px(bestfit_pars_trucont)[0:8]
    data_ratio  = unc_data.Px_ZAM[iz][0:8] / tru_data.Px_ZAM[iz][0:8]
    
    plt.figure(figsize=[8,3])
    plt.title('z={:.2f}'.format(tru_data.z[iz]))
    for it_M in range(8):
        plt.plot(k_M, model_ratio[it_M]/data_ratio[it_M]-1, label='best-fit model ratio' if it_M==0 else "", color=cmap[it_M])
    plt.axhline(0.0, color='k', ls='dashed')
    plt.legend()
    plt.ylim([-0.1,0.1])
    plt.xlim([0.0, 0.15])

# %%
#plot best fit parameters as function of redshift
fig, axs = plt.subplots(1, 2, figsize=(11, 4))

axs[0].errorbar(zs, [unco_minis[iz].get_best_fit_params()['kC_Mpc'] for iz in range(4)], [unco_minis[iz].get_best_fit_value('kC_Mpc', return_hesse=True)[1] for iz in range(4)], marker='o')
axs[0].set_ylabel(r'$k_C$ [1/Mpc]')
axs[1].errorbar(zs, [unco_minis[iz].get_best_fit_params()['pC'] for iz in range(4)], [unco_minis[iz].get_best_fit_value('pC', return_hesse=True)[1] for iz in range(4)], marker='o')
axs[1].set_ylabel(r'$p_C$')
for ax in axs:
    ax.set_xlabel('z')
plt.tight_layout()
axs[0].set_ylim([.011,.0195])
axs[1].set_ylim([.5,.8])

# %% [markdown]
# ## After updating the default model, plot the ratios for the paper

# %%
true_fname = mockdir + "tru_cont/tru_cont_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"
unc_fname = mockdir + "uncontaminated/uncontaminated_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50_ncov.hdf5"

tru_data_all = DESI_DR2(config={'data_file':true_fname, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':5.0})
unc_data_all = DESI_DR2(config={'data_file':unc_fname, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':5.0})

# %%
bestfit_kC = [0.0192, 0.014, 0.012, 0.0127]
bestfit_pC = [0.71,0.555, 0.533, 0.547]

# %%
show_fit_from_this_notebook = False
plot_against_dr2_errs = True

# %%

if plot_against_dr2_errs:
    # load the real data
    basedir = "/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/DR2_Px/baseline/wp1d/Dec_2026/"
    fname = basedir + "/bf3_binned_out_px-zbins_4-thetabins_20_w_res_wp1d.hdf5"
    data_dr2 = DESI_DR2(config={'data_file':fname, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':5.0})
    

# also load individual measurements to get the error on the ratio
Px_tru_indiv, Px_unc_indiv = [], []
for i in range(50):
    tru_cont_fname_i = f"/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks_dec_2026/analysis-{i}/tru_cont/bf3_binned_out_px-zbins_4-thetabins_20_w_res.hdf5"
    unc_fname_i = f"/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks_dec_2026/analysis-{i}/uncontaminated/bf3_binned_out_px-zbins_4-thetabins_20_w_res.hdf5"
    tru_data_i = DESI_DR2(config={'data_file':tru_cont_fname_i, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':5.0})
    unc_data_i = DESI_DR2(config={'data_file':unc_fname_i, 'kM_max_cut_AA':0.4, 'km_max_cut_AA':0.5, 'theta_min_cut_arcmin':5.0})
    Px_tru_indiv.append(tru_data_i.Px_ZAM)
    Px_unc_indiv.append(unc_data_i.Px_ZAM)
Px_tru_indiv = np.array(Px_tru_indiv)   # (N_real, Nz, N_theta, N_k)
Px_unc_indiv = np.array(Px_unc_indiv)
N_real = Px_tru_indiv.shape[0]
ratios_indiv = Px_unc_indiv / Px_tru_indiv

# sanity check: same binning as the stacked data used in the plots
assert Px_tru_indiv.shape[1:] == tru_data_all.Px_ZAM.shape, (Px_tru_indiv.shape, tru_data_all.Px_ZAM.shape)

# (1) per-theta error on the stacked ratio: scatter of individual ratios / sqrt(N)
ratio_err_ZAM = ratios_indiv.std(axis=0, ddof=1) / np.sqrt(N_real)            # (Nz, N_theta, N_k)

# (2) error on the theta-averaged ratio, built the same way as in the plot
#     (ratio of theta-averaged Px, per realisation)
ratio_avg_indiv = Px_unc_indiv.mean(axis=2) / Px_tru_indiv.mean(axis=2)       # (N_real, Nz, N_k)
ratio_avg_err_ZM = ratio_avg_indiv.std(axis=0, ddof=1) / np.sqrt(N_real)     # (Nz, N_k)

# (optional) jackknife version, matching the stacked estimator (ratio of means) exactly;
#     more robust if individual ratios are noisy where Px is close to zero
jk_ratio = np.array([
    Px_unc_indiv[np.arange(N_real)!=j].mean(axis=0) / Px_tru_indiv[np.arange(N_real)!=j].mean(axis=0)
    for j in range(N_real)])                                                  # (N_real, Nz, N_theta, N_k)
ratio_err_ZAM_jk = np.sqrt((N_real-1)/N_real * ((jk_ratio - jk_ratio.mean(axis=0))**2).sum(axis=0))


# %%
cmap = 'viridis'
zs = [2.2, 2.4, 2.6, 2.8]
config_continuum={'verbose': True, 'default_lya_model': default_lya_model, 'include_continuum': True}
config_nocontinuum={'verbose': True, 'default_lya_model': default_lya_model, 'include_continuum': False}
which_ks = np.where(k_M<0.3)[0]
fig, axs = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
for iz in range(4):
    pars = {}
    if show_fit_from_this_notebook:
        pars = {'kC_Mpc': bestfit_kC[iz], 'pC': bestfit_pC[iz]}
    theory = Theory(z=zs[iz], fid_cosmo=cosmo, config=config_continuum)
    like_unc = Likelihood(data=unc_data_all, theory=theory, iz=iz, config={'verbose':True})
    theory_nocont = Theory(z=zs[iz], fid_cosmo=cosmo, config=config_nocontinuum)
    like_tru = Likelihood(data=tru_data_all, theory=theory_nocont, iz=iz, config={'verbose':True})
    avg_unc_data = np.average(unc_data_all.Px_ZAM[iz][:,which_ks], axis=0)
    avg_unc_th = np.average(like_unc.get_convolved_px(pars)[:,which_ks], axis=0)
    avg_tru_data = np.average(tru_data_all.Px_ZAM[iz][:,which_ks], axis=0)
    avg_tru_th = np.average(like_tru.get_convolved_px(pars)[:,which_ks], axis=0)
    avg_tru_data_err = np.sqrt(np.diagonal(tru_data_all.cov_ZAM[iz], axis1=1, axis2=2)[:,which_ks]).mean(axis=0)
    avg_unc_data_err = np.sqrt(np.diagonal(unc_data_all.cov_ZAM[iz], axis1=1, axis2=2)[:,which_ks]).mean(axis=0)
    model_ratio = avg_unc_th / avg_tru_th
    data_ratio = avg_unc_data / avg_tru_data
    data_ratio_err = ratio_avg_err_ZM[iz][which_ks]
    axs[0].plot(k_M[which_ks]+.001*iz, model_ratio, ls='--', c=plt.get_cmap(cmap)(iz/4))
    axs[0].errorbar(k_M[which_ks]+.001*iz, data_ratio, data_ratio_err, label='z={:.1f}'.format(zs[iz]), marker='o', linestyle='none', c=plt.get_cmap(cmap)(iz/4))
    
    
    axs[1].plot(k_M[which_ks]+.001*iz, (model_ratio-data_ratio)/data_ratio_err, ls='--',  c=plt.get_cmap(cmap)(iz/4))
    print((model_ratio-data_ratio)/data_ratio_err)
axs[1].set_xlabel(r'$k_\parallel$ [1/A]', fontsize=16)
axs[0].set_ylabel(r'$P_\times^{\rm dist}/P_\times^{\rm undist}$', fontsize=16)
axs[1].set_ylabel(r'$(P_\times^{\rm model}-P_\times^{\rm data})/\sigma_{\rm data}$', fontsize=16)
axs[0].set_ylim([0.7, 1.05])
axs[1].set_ylim([-25, 25])
axs[1].set_xlim([0.015,.2])
axs[0].axhline(1.0, color='grey', ls='-', alpha=.5)
handles, labels = axs[0].get_legend_handles_labels()
labels_extra = ["Model ratio","Data ratio"]
handles_extra = [plt.Line2D([0], [0], color='k', ls='--', label=labels_extra[1]), plt.Line2D([0], [0], color='k', ls='None', marker='o', label=labels_extra[0])]
axs[0].legend(handles=handles_extra+handles, labels=labels_extra+labels, ncol=2, loc='lower right', fontsize=16)
# lower vspace
plt.subplots_adjust(hspace=0.05)
if not show_fit_from_this_notebook:
    plt.savefig("../../plots/Px_ratio_uncontaminated_to_trucont_ratiofit.pdf")

# %%
if plot_against_dr2_errs:
    cmap = plt.get_cmap('viridis')
    zs = [2.2, 2.4, 2.6, 2.8]
    config_cont = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': True}
    config_nocont = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': False}
    which_ks = np.where(k_M < 0.3)[0]

    fig, axs = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    for iz, z in enumerate(zs):
        assert np.isclose(data_dr2.z[iz], z) and data_dr2.Px_ZAM[iz].shape == unc_data_all.Px_ZAM[iz].shape
        c = cmap(iz / 4)
        k = k_M[which_ks] + 0.001 * iz      # small offset so the redshifts don't overlap
        pars = {'kC_Mpc': bestfit_kC[iz], 'pC': bestfit_pC[iz]} if show_fit_from_this_notebook else {}

        # convolved theory with / without continuum distortion, shape (N_theta, N_k)
        like_unc = Likelihood(data=unc_data_all, theory=Theory(z=z, fid_cosmo=cosmo, config=config_cont), iz=iz)
        like_tru = Likelihood(data=tru_data_all, theory=Theory(z=z, fid_cosmo=cosmo, config=config_nocont), iz=iz)
        unc_th = like_unc.get_convolved_px(pars)[:, which_ks]
        tru_th = like_tru.get_convolved_px(pars)[:, which_ks]
        unc_d = unc_data_all.Px_ZAM[iz][:, which_ks]
        tru_d = tru_data_all.Px_ZAM[iz][:, which_ks]

        # top: theta-averaged ratios
        model_ratio = unc_th.mean(axis=0) / tru_th.mean(axis=0)
        data_ratio = unc_d.mean(axis=0) / tru_d.mean(axis=0)
        axs[0].plot(k, model_ratio, ls='--', c=c)
        axs[0].errorbar(k, data_ratio, ratio_avg_err_ZM[iz][which_ks], marker='o', ls='none', c=c, label=f'$z={z:.1f}$')

        # bottom: per-theta fractional mismatch, propagated to DR2
        frac = (unc_th / tru_th - unc_d / tru_d) / (unc_d / tru_d)       # (N_theta, N_k)
        dp = frac * data_dr2.Px_ZAM[iz][:, which_ks]                   # ideally a smooth DR2 best-fit model
        cov = data_dr2.cov_ZAM[iz][:, which_ks][:, :, which_ks]
        sig = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        resid = np.sign(dp.sum(axis=0)) * np.sqrt(((dp / sig)**2).sum(axis=0))   # combined over theta
        axs[1].plot(k, resid, ls='--', c=c)

        dchi2 = sum(dp[A] @ np.linalg.solve(cov[A], dp[A]) for A in range(dp.shape[0]))
        print(f'z={z:.1f}: delta chi2 vs DR2 = {dchi2:.2f} over {dp.size} points')

    axs[0].axhline(1.0, color='grey', alpha=.5)
    axs[1].axhline(0.0, color='grey', alpha=.5)
    axs[0].set_ylim([0.7, 1.05])
    axs[1].set_xlim([0.015, 0.2])
    axs[0].set_ylabel(r'$P_\times^{\rm dist}/P_\times^{\rm undist}$', fontsize=16)
    axs[1].set_ylabel(r'Resid. / $\sigma_{\rm DR2}$', fontsize=16)
    axs[1].set_xlabel(r'$k_\parallel$ [1/A]', fontsize=16)
    style = [plt.Line2D([0], [0], color='k', ls='--'), plt.Line2D([0], [0], color='k', ls='none', marker='o')]
    handles, labels = axs[0].get_legend_handles_labels()
    axs[0].legend(style + handles, ['Model ratio', 'Data ratio'] + labels, ncol=2, loc='lower right', fontsize=14)
    plt.subplots_adjust(hspace=0.05)
    axs[1].set_ylim([-2,2])
    if not show_fit_from_this_notebook:
        plt.savefig("../../plots/Px_ratio_uncontaminated_to_trucont_ratiofit_to_dr2.pdf", bbox_inches='tight')


# %%
data_dr2.cov_ZAM.shape

# %%
pars

# %%
itheta = 5
if plot_against_dr2_errs:
    cmap = plt.get_cmap('viridis')
    zs = [2.2, 2.4, 2.6, 2.8]
    config_cont = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': True}
    config_nocont = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': False}
    which_ks = np.where(k_M < 0.3)[0]

    fig, axs = plt.subplots(2, 1, figsize=(7, 10), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
    for iz, z in enumerate(zs):
        assert np.isclose(data_dr2.z[iz], z) and data_dr2.Px_ZAM[iz].shape == unc_data_all.Px_ZAM[iz].shape
        c = cmap(iz / 4)
        k = k_M[which_ks] + 0.001 * iz      # small offset so the redshifts don't overlap
        pars = {'bias':true_minis[iz].get_best_fit_params()['bias'], 'beta':true_minis[iz].get_best_fit_params()['beta']}
        if show_fit_from_this_notebook:
            pars['kC_Mpc']=bestfit_kC[iz], pars['pC']=bestfit_pC[iz] # add fit-continuum-dist pars from this notebook, otherwise use defaults

        # convolved theory with / without continuum distortion, shape (N_theta, N_k)
        like_unc = Likelihood(data=unc_data_all, theory=Theory(z=z, fid_cosmo=cosmo, config=config_cont), iz=iz)
        like_tru = Likelihood(data=tru_data_all, theory=Theory(z=z, fid_cosmo=cosmo, config=config_nocont), iz=iz)
        unc_th = like_unc.get_convolved_px(pars)[:, which_ks]
        tru_th = like_tru.get_convolved_px(pars)[:, which_ks]
        unc_d = unc_data_all.Px_ZAM[iz][:, which_ks]
        tru_d = tru_data_all.Px_ZAM[iz][:, which_ks]

        # top: theta-averaged ratios
        model_ratio = unc_th.mean(axis=0) / tru_th.mean(axis=0)
        data_ratio = unc_d.mean(axis=0) / tru_d.mean(axis=0)
        axs[0].plot(k, model_ratio, ls='--', c=c)
        axs[0].errorbar(k, data_ratio, ratio_avg_err_ZM[iz][which_ks], marker='o', ls='none', c=c, label=f'$z={z:.1f}$')

        # bottom: difference in model with distortion vs uncontaminated mocks / sigma_DR2
        diff = unc_th[itheta] - unc_d[itheta]
        sig = np.sqrt(np.diagonal(data_dr2.cov_ZAM[iz,itheta,:,:])[which_ks])
        axs[1].plot(k, diff / sig, ls='--', c=c, label='corrected for distortion' if iz==0 else "")
        # for reference, show what it would have been without the distortion model
        diff_nodist = tru_th[itheta] - unc_d[itheta]
        axs[1].plot(k, diff_nodist / sig, ls='-', c=c, label='baseline model' if iz==0 else "")
        dchi2 = sum(dp[A] @ np.linalg.solve(cov[A], dp[A]) for A in range(dp.shape[0]))
        print(f'z={z:.1f}: delta chi2 vs DR2 = {dchi2:.2f} over {dp.size} points')

    axs[0].axhline(1.0, color='grey', alpha=.5)
    axs[1].axhline(0.0, color='grey', alpha=.5)
    axs[0].set_ylim([0.7, 1.05])
    axs[1].set_xlim([0.015, 0.2])
    axs[0].set_ylabel(r'$P_\times^{\rm dist}/P_\times^{\rm undist}$', fontsize=16)
    axs[1].set_ylabel(rf'$(M-D^\mathrm{{cf}}) / \sigma_{{\rm DR2}}$ ($\theta={tru_data_all.theta_centers_arcmin[itheta]:.0f}^\prime$)', fontsize=16)
    axs[1].set_xlabel(r'$k_\parallel$ [1/A]', fontsize=16)
    axs[1].legend(fontsize=12)
    style = [plt.Line2D([0], [0], color='k', ls='--'), plt.Line2D([0], [0], color='k', ls='none', marker='o')]
    handles, labels = axs[0].get_legend_handles_labels()
    axs[0].legend(style + handles, ['Model ratio', 'Data ratio'] + labels, ncol=2, loc='lower right', fontsize=14)
    plt.subplots_adjust(hspace=0.05)
    axs[1].set_ylim([-1,5])
    if not show_fit_from_this_notebook:
        plt.savefig("../../plots/Px_ratio_uncontaminated_to_trucont_ratiofit_to_dr2.pdf", bbox_inches='tight')


# %%
tru_data.theta_centers_arcmin

# %%
import matplotlib as mpl

# %%
# per-theta residuals: (model ratio - data ratio) / sigma, one panel per z, one line per theta bin
theta_cmap = 'plasma'
thetas = unc_data_all.theta_centers_arcmin
NA = len(thetas)
fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
axs = axs.flatten()
for iz in range(4):
    pars = {}
    if show_fit_from_this_notebook:
        pars = {'kC_Mpc': bestfit_kC[iz], 'pC': bestfit_pC[iz]}
    theory = Theory(z=zs[iz], fid_cosmo=cosmo, config=config_continuum)
    theory_nocont = Theory(z=zs[iz], fid_cosmo=cosmo, config=config_nocontinuum)
    like_unc = Likelihood(data=unc_data_all, theory=theory, iz=iz, config={'verbose': False})
    like_tru = Likelihood(data=tru_data_all, theory=theory_nocont, iz=iz, config={'verbose': False})
    # shape (N_theta, N_k)
    unc_th = like_unc.get_convolved_px(pars)[:, which_ks]
    tru_th = like_tru.get_convolved_px(pars)[:, which_ks]
    unc_d = unc_data_all.Px_ZAM[iz][:, which_ks]
    tru_d = tru_data_all.Px_ZAM[iz][:, which_ks]
    unc_err = np.sqrt(np.diagonal(unc_data_all.cov_ZAM[iz], axis1=1, axis2=2)[:, which_ks])
    tru_err = np.sqrt(np.diagonal(tru_data_all.cov_ZAM[iz], axis1=1, axis2=2)[:, which_ks])
    model_ratio = unc_th / tru_th
    data_ratio = unc_d / tru_d
    data_ratio_err = ratio_err_ZAM[iz][:, which_ks] # or ratio_err_ZAM_jk[iz][:, which_ks]
    # np.abs(data_ratio) * np.sqrt((unc_err/unc_d)**2 + (tru_err/tru_d)**2)
    resid = (model_ratio - data_ratio) / data_ratio_err
    ax = axs[iz]
    for iA in range(NA):
        ax.plot(k_M[which_ks], resid[iA], color=plt.get_cmap(theta_cmap)(iA/NA), lw=1.2)
    ax.axhline(0, color='grey', alpha=.5)
    ax.set_title(r'$z={:.1f}$'.format(zs[iz]), fontsize=14)
    ax.set_xlim([0.015, .2])
for ax in axs[2:]:
    ax.set_xlabel(r'$k_\parallel$ [1/A]', fontsize=14)
for ax in axs[::2]:
    ax.set_ylabel(r'$(R^{\rm model}-R^{\rm data})/\sigma_R$', fontsize=14)
    ax.set_ylim([-10, 10])
# colorbar for theta
sm = plt.cm.ScalarMappable(cmap=theta_cmap, norm=mpl.colors.Normalize(vmin=0, vmax=NA))
cbar = fig.colorbar(sm, ax=axs, ticks=np.arange(NA)+0.5)
cbar.ax.set_yticklabels(['{:.1f}'.format(t) for t in thetas], fontsize=9)
cbar.set_label(r'$\theta$ [arcmin]', fontsize=14)


# %%
