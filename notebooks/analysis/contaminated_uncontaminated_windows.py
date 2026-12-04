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

# %%
# ls /global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks/stacked_outputs/contaminated/

# %%
# path to mocks
mockdir = "/global/cfs/cdirs/desi/users/sindhu_s/Lya_Px_measurements/mocks/stacked_outputs/"
#fname = mockdir + "tru_cont/tru_cont_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50.hdf5"
uncont_fname = mockdir + "uncontaminated/uncontaminated_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50.hdf5"
cont_fname = mockdir + "contaminated/contaminated_bao_unblinding_binned_out_bf3_px-zbins_4-thetabins_20_w_res_avg50.hdf5"

iz = 2
data_uncont = DESI_DR2(config = {'data_file':uncont_fname, 'theta_min_cut_arcmin':5, 'kM_min_cut_AA':.03, 'km_max_cut_AA':.77, 'kM_max_cut_AA':.7})
data_cont = DESI_DR2(config = {'data_file':cont_fname, 'theta_min_cut_arcmin':5, 'kM_min_cut_AA':.03, 'km_max_cut_AA':.77, 'kM_max_cut_AA':.7})
z = data_cont.z[iz]
print('analyze zbin {}, z = {}'.format(iz, z))

# %%
plt.plot(data_uncont.k_M_centers_AA, data_uncont.Px_ZAM[iz, 0, :], label='uncontaminated')
plt.plot(data_cont.k_M_centers_AA, data_cont.Px_ZAM[iz, 0, :], label='contaminated', ls='dashed')
plt.legend()

# %%
# check out two of the window matrices
plt.imshow(data_uncont.U_ZaMn[0,0] / data_cont.U_ZaMn[0,0])
plt.colorbar()
plt.show()
plt.clf()

# %%
# setup cosmology defuault
cosmo = cosmology.Cosmology()
# starting point for Lya bias parameters in mocks
# default_lya_model = 'best_fit_p1d_from_dr1'
default_lya_model = 'best_fit_arinyo_from_colore'

theory_config = {'verbose': False, 'default_lya_model': default_lya_model, 'include_continuum': False, 'include_hcd':False}
theory = Theory(z=z, fid_cosmo=cosmo, config=theory_config)
print(theory.lya_model.default_lya_params)
print(theory.cont_model.default_continuum_params)

# %%

like_cont = Likelihood(data=data_cont, theory=theory, iz=iz, config={'verbose':False})
like_uncont = Likelihood(data=data_uncont, theory=theory, iz=iz, config={'verbose':False})


# %%
# like_cont.plot_px(every_other_theta=True, xlim=[0, 0.5], theorylabel='contaminated window matrix', datalabel='contaminated mock', ylim=[0,.0012])

# %%
# like_uncont.plot_px(every_other_theta=True, xlim=[0, 0.5], theorylabel='uncontaminated window matrix', datalabel='Uncontaminated mock', ylim=[0,.0012])

# %%
model_px_cont = like_cont.get_convolved_px()
model_px_uncont = like_uncont.get_convolved_px()


# %%
theta_arc = data_cont.theta_centers_arcmin
k_AA = data_cont.k_M_centers_AA
Px_model_pure = theory.get_px_obs(theta_arc=theta_arc, k_AA=k_AA)


# %%
k_AA = like_cont.data.k_M_centers_AA

# %%
plt.style.use("../../plots/pxpaper.mplstyle")

# %%
cmap = plt.get_cmap('tab10')

# plot residuals
# get a continuous colormap

for theta_A in range(5):
    # if theta_A%2==0:
    plt.plot(k_AA, (model_px_cont[theta_A]  / Px_model_pure[theta_A])-1, label=rf"$\theta = {like_cont.data.theta_centers_arcmin[theta_A]:.1f}^\prime$", color=cmap(theta_A/5))
    plt.plot(k_AA, (model_px_uncont[theta_A]  / Px_model_pure[theta_A])-1, label=rf"$\theta = {like_cont.data.theta_centers_arcmin[theta_A]:.1f}^\prime$", color=cmap(theta_A/5), ls='dotted')


plt.ylabel(r'$P_\mathrm{\times}^\mathrm{cwin}\;/\;P_\mathrm{\times}^\mathrm{uwin}$-1', fontsize=14)

# plt.title("Windowed theory with vs. without masking", fontsize=16)
plt.axhline(1, color='k', linestyle='dashed', alpha=.5)
plt.xlabel(r'$k [\AA^{-1}$]')
plt.legend(fontsize=12, ncol=2)
plt.ylim([-.2,.8])
plt.xlim([0,0.7])
plt.axhline(0, color='k', linestyle='dashed', alpha=.5)
# plt.savefig("../../plots/cont_uncont_windows.pdf", bbox_inches='tight')

# %%
cmap = plt.get_cmap('tab10')

# plot residuals
# get a continuous colormap

for theta_A in range(5):
    # if theta_A%2==0:
    plt.plot(k_AA, (model_px_cont[theta_A]  / model_px_uncont[theta_A])-1, label=rf"$\theta = {like_cont.data.theta_centers_arcmin[theta_A]:.1f}^\prime$", color=cmap(theta_A/5))

plt.xlim([0, 0.77])
plt.ylabel(r'$P_\mathrm{\times}^\mathrm{cwin}\;/\;P_\mathrm{\times}^\mathrm{uwin}$-1', fontsize=14)

# plt.title("Windowed theory with vs. without masking", fontsize=16)
plt.axhline(1, color='k', linestyle='dashed', alpha=.5)
plt.xlabel(r'$k [\AA^{-1}$]')
plt.legend(fontsize=12, ncol=2)
plt.ylim([-.002,.026])
plt.xlim([0,0.7])
plt.axhline(0, color='k', linestyle='dashed', alpha=.5)
# plt.savefig("../../plots/cont_uncont_windows.pdf", bbox_inches='tight')

# %%
cmap = plt.get_cmap('tab20')
fig, ax = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(6, 8), gridspec_kw={'height_ratios': [2, 1]})
has_label = False
for theta_A in range(8):
    if not has_label:
        labelun = 'With uncontaminated window'
        labelcont = 'With contaminated window'
        has_label = True
        purelabel = 'pure theory'
    else:
        labelun = None
        labelcont = None
        purelabel = None
    ax[0].plot(k_AA, k_AA*Px_model_pure[theta_A], label=purelabel,   linestyle='dashed', color=cmap(theta_A/len(model_px_cont)))
    ax[0].plot(k_AA, k_AA*model_px_uncont[theta_A], label=labelun,   linestyle='solid', color=cmap(theta_A/len(model_px_cont)))
    ax[0].plot(k_AA, k_AA*model_px_cont[theta_A], label=labelcont, linestyle='dotted', color='k')
    ax[1].plot(k_AA, (model_px_cont[theta_A]  / model_px_uncont[theta_A]-1), label=rf"$\theta = {like_cont.data.theta_centers_arcmin[theta_A]:.1f}^\prime$", color=cmap(theta_A/len(model_px_cont)))
ax[0].set_ylabel(r'$k P_\mathrm{\times}[\AA]$', fontsize=14)
ax[1].set_xlim([0,0.7])
ax[1].set_ylabel(r'$P_\mathrm{\times}^\mathrm{cont}\;/\;P_\mathrm{\times}^\mathrm{uncont}$-1', fontsize=14)
ax[1].set_xlabel(r'$k [\AA^{-1}$]')
ax[0].legend(fontsize=12)
ax[1].legend(loc="upper left", ncol=3, fontsize=10)
# remove vspace
plt.subplots_adjust(hspace=0.05)
plt.savefig("../../plots/cont_uncont_windows.pdf", bbox_inches='tight')

# %%

# %%
# colors = ['C{}'.format(i) for i in range(len(model_px_cont))]
has_label = False
for theta_A in range(len(model_px_cont)):
    if not has_label:
        labelun = 'uncontaminated'
        labelcont = 'contaminated'
        has_label = True
    else:
        labelun = None
        labelcont = None
    plt.plot(k_AA, k_AA**2*model_px_uncont[theta_A], label=labelun,   linestyle='solid')
    plt.plot(k_AA, k_AA**2*model_px_cont[theta_A], label=labelcont, color='k', linestyle='dotted')
    print(data_cont.theta_centers_arcmin[theta_A])
plt.xlim([0, 0.6])
plt.ylabel(r'$k^2 P_\times(k)$')
plt.legend()

# %%
# plot both


# %%

# %%
for a in range(10):
    plt.imshow(data_cont.U_ZaMn[0,a,:,:]/data_cont.U_ZaMn[0,a,:,:])
    plt.colorbar()
    break
# plt.imshow(data_cont.U_ZaMn[0,0,:,:])

# %%
