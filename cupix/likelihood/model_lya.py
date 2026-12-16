import copy
from warnings import warn
import numpy as np
from astropy.io import fits
import pandas as pd
# our modules below
import forestflow
from forestflow import priors
# from forestflow.emulator.p3d_cinn import P3DEmulator
from cupix.utils.utils import get_path_repo
from lace.cosmo import cosmology
from lace.cosmo.thermal_broadening import thermal_broadening_kms
from scipy.interpolate import CubicSpline
from forestflow.emulator import load_emulator




class LyaModel(object):
    """Help the theory with pure / clean Lya P3D. 
       It can work with IGM parameters, or directly with Lya parameters.
    """

    def __init__(self, z, config={'verbose':False}):
        """Create object from dictionary"""
        self.z = z
        self.lr_lya = 1215.67 # could be read from elsewhere
        self._setup_from_config(config)
        return 


    def _setup_from_config(self, config):
        """Setup from a dictionary"""

        self.verbose = config.get('verbose', False)
        if self.verbose: print('LyaModel::setup_from_config')
        no_unrecognized_default_models(config) # make sure the default lya model is known
        # setup default values for parameters
        self.default_lya_model = config.get('default_lya_model', 'best_fit_arinyo_from_p1d')
        if 'igm' in self.default_lya_model:
            # default values of mF, T0, gamma and kF_kms
            self.default_igm_params = self.get_default_igm_params(config)
            self.default_lya_params = None
            # setup emulator
            self.emulator_label = config.get('emulator_label', 'forest_mpg_cinn')
            print("Setting up emulator as", self.emulator_label)
            if self.emulator_label not in ['forest_mpg_cinn', 'forest_mpg_gp']:
                raise ValueError("unknown emulator_label", self.emulator_label)
            self.Nrealizations = config.get('Nrealizations', 2048)
            self.delayload_emulator = config.get('delay_load_emu', False)
            self.compile_emu_model_early = config.get('compile_emu_model_early', False) #set to False unless evaluating many times
            if not self.delayload_emulator:
                self.emulator = self.get_emulator(self.emulator_label, self.Nrealizations)
                # self.hull = self.get_convex_hull()
            else:
                self.emulator = None
                # self.hull = None
                

        elif 'arinyo' in self.default_lya_model:
            # default values of Lya params (bias, beta, arinyo)
            self.default_lya_params = self.get_default_lya_params(config)
            self.default_igm_params = None
            self.emulator = None
        else:
            raise ValueError("unknown default_lya_model", self.default_lya_model)

        return


    def get_default_igm_params(self, config):
        # here we get the default values based on default_lya_model string and z
        if self.verbose: print('LyaModel::get_default_igm_params')
        if 'p1d' in self.default_lya_model.lower():
            prior_info = priors.get_IGM_priors(z=self.z, tag='DESI_DR1_P1D')
            igm_params = prior_info['mean']
        elif 'gadget' in self.default_lya_model.lower():
            prior_info = get_priors_gadget(z=self.z, model='igm', verbose=self.verbose)
            igm_params = {par: prior_info[par]['mean'] for par in prior_info}
        else:
            raise ValueError("unknown default_lya_model", self.default_lya_model)
        
        if 'gaikwad' in self.default_lya_model.lower(): # fix particular params
            prior_info_gaikwad = get_priors_gaikwad(z=self.z)
            for par in prior_info_gaikwad:
                # replace with Gaikwad+ 2021 values for T0 and gamma
                igm_params[par] = prior_info_gaikwad[par]['mean']
        
        # update parameters if present in config
        for par in igm_params:
            if par in config:
                igm_params[par] = config[par]
        if self.verbose: print('default values', igm_params)
        return igm_params


    def get_default_lya_params(self, config):
        if self.verbose: print('LyaModel::get_default_lya_params')

        if 'colore' in self.default_lya_model.lower():
            prior_info = get_priors_colore(self.z)
            ff_params = {par: prior_info[par]['mean'] for par in prior_info}
            if 'pressure_only' in self.default_lya_model.lower():
                ff_params['q1'] = 0.0
                ff_params['q2'] = 0.0
                if np.isclose(self.z, 2.2):
                    ff_params['kp'] = 0.325
                elif np.isclose(self.z, 2.4):
                    ff_params['kp'] = 0.315
                else:
                    ff_params['kp'] = 0.300

        elif 'p1d' in self.default_lya_model.lower():
            prior_info = priors.get_arinyo_priors(z=self.z, tag='DESI_DR1_P1D')
            ff_params = prior_info['mean']

        elif 'gadget' in self.default_lya_model.lower():
            # apply the best-fit model from the central gadget sims
            prior_info = get_priors_gadget(z=self.z, model='arinyo', verbose=self.verbose)
            ff_params = {par: prior_info[par]['mean'] for par in prior_info}

        else:
            raise ValueError("unknown default_lya_model", self.default_lya_model)

        if self.verbose: print('initial values', ff_params)
        lya_params = self.lya_params_from_forestflow_params(ff_params)

        # update parameters if present in config
        for par in lya_params:
            if par in config:
                lya_params[par] = config[par]

        if self.verbose: print('final values', lya_params)

        return lya_params



    def get_emulator(self, emulator_label, Nrealizations):
        """Setup the ForestFlow emulator"""

        
        if emulator_label == "forest_mpg_cinn":
            emulator = load_emulator(
                emulator_label=self.emulator_label,
                Nrealizations=Nrealizations,
                compile_model=self.compile_emu_model_early # compile the model for speed, but this takes a few minutes the first time
            )
        elif emulator_label == "forest_mpg_gp":
            # no Nrealizations needed; cannot pass None
            emulator = load_emulator(
                emulator_label=self.emulator_label
            )
        else:
            raise ValueError("implement emulator_label", emulator_label)

        return emulator


    def get_lya_params(self, cosmo, params):
        """Get the complete list of lya parameters (bias, beta, arinyo)
        from defaults and input params, potentially using the emulator"""
        # check whether you are working with IGM parameters (and emulator)
        if self.default_igm_params is not None:
            assert self.emulator is not None, "need emulator for IGM params"
            # updated IGM params
            igm_params = copy.deepcopy(self.default_igm_params)
            for key in igm_params:
                if key in params:
                    igm_params[key] = params[key]
            # get Lya params from IGM params with emulator
            lya_params = self.emulate_lya_params(cosmo, igm_params)
            
            # here we could look for Lya params also in input params... not sure

        else:
            lya_params = copy.deepcopy(self.default_lya_params)
            # update Lya params
            for key in lya_params:
                if key in params:
                    lya_params[key] = params[key]
        assert lya_params['bias'] < 0, "Lya bias must be negative."
        return lya_params
    
    def emulate_lya_params(self, cosmo, igm_params):
        """Use emulator to translate IGM params and cosmo to Lya params"""
        # emu params include igm and cosmo params
        emu_params = {}
        emu_params['mF'] = igm_params['mF']
        emu_params['gamma'] = igm_params['gamma']
        emu_params['sigT_Mpc'] = igm_params['sigT_Mpc']
        emu_params['kF_Mpc'] = igm_params['kF_Mpc']
        
        ### MARTINE: these lines are no longer needed if our defualts are sigT_Mpc already. commenting them in case we want in the future again. ###
        # these igm params are not in the correct units for the emulator
        # dkms_dMpc = cosmo.get_dkms_dMpc(self.z)
        # sigT_kms = thermal_broadening_kms(igm_params['T0'])
        # emu_params['sigT_Mpc'] = sigT_kms / dkms_dMpc
        # emu_params['kF_Mpc'] = igm_params['kF_kms'] * dkms_dMpc
        #####

        # amplitude and slope of linear power at kp = 0.7 1/Mpc
        #kp_Mpc = self.emulator.kp_Mpc
        kp_Mpc = 0.7
        linP_params = cosmo.get_linP_Mpc_params(z=self.z, kp_Mpc=kp_Mpc)
        emu_params['Delta2_p'] = linP_params['Delta2_p']
        emu_params['n_p'] = linP_params['n_p']
        
        # use emulator to estimate Lya params
        ff_params = self.emulator.evaluate(emu_params=emu_params)
        if self.verbose:
            print('igm params', igm_params)
            print('emu params', emu_params)
            print('ff params', ff_params)

        # we use slightly different names in cupix
        lya_params = self.lya_params_from_forestflow_params(ff_params, cosmo)
        if self.verbose:
            print('lya params', lya_params)

        return lya_params

    def no_conflicting_params(self, params):
        """ Accepts a dictionary of params,
        checks that the parameter names are all allowed given the default model."""
        if self.default_lya_model is not None:
            if 'igm' in self.default_lya_model:
                for par in allowed_lya_params():
                    assert par not in params, f"you cannot provide lya parameter {par} if default_lya_model is an igm model"
            elif 'arinyo' in self.default_lya_model:
                for par in allowed_igm_params():
                    assert par not in params, f"you cannot provide igm parameter {par} if default_lya_model is an arinyo model"

    def get_convex_hull(self):
        """ sets up the convex hull from training simulations for the case of igm parameters """
        from scipy.spatial import ConvexHull        
        from forestflow.archive import GadgetArchive3D
        igm_pars = ['Delta2_p', 'n_p', 'mF', 'gamma', 'sigT_Mpc', 'kF_Mpc', 'T0']
        if self.emulator_label == 'forest_mpg_cinn' or self.emulator_label == 'forest_mpg_gp':
            # Figure out the ForestFlow training central simulation
            path_program = get_path_repo("forestflow")
            Archive3D = GadgetArchive3D(
                path_program
            )
            sim_dict_central =  Archive3D.get_testing_data("mpg_central")
            training_data = Archive3D.training_data
            gadget_zs = []
            for sim_z in sim_dict_central:
                gadget_zs.append(sim_z['z']) # save the redshifts
            gadget_zs = np.asarray(gadget_zs)
            sim_select_i = np.argmin(np.abs(gadget_zs - self.z)) # get the closest sim
            points = []

            nsims = int(len(training_data) / len(gadget_zs))
            nz = len(gadget_zs)
            for i in range(nsims):
                nsim = int(i * nz + sim_select_i)
                points_thissim = []
                for par in igm_pars:
                    points_thissim.append(training_data[nsim][par])
                points.append(points_thissim)
            points = np.asarray(points)
            self.hull = ConvexHull(points)
        else:
            raise NotImplementedError("implement emulator_label", self.emulator_label)


    def in_hull(self, params):
        """ Ensures that the parameters are within the convex hull the emulator was trained with. """

        return
    

    def lya_params_from_forestflow_params(self, ff_params, cosmo=None, params={}):
        lya_params = ff_params.copy()
        lya_params['kp_Mpc'] = lya_params.pop('kp')
        kvav = lya_params.pop('kvav')
        lya_params['kv_Mpc'] = np.exp( np.log(kvav) / lya_params['av'] )
        if 'beta' not in lya_params:
            assert 'bias_eta' in lya_params, "beta or bias_eta must be in ff_params"
            # compute beta = bias_eta * f / bias BEFORE any sign change of the bias:
            # ForestFlow defines bias_eta = bias * beta / f, so bias and bias_eta share a sign
            # convention, and flipping only the bias first would flip the sign of beta
            lya_params['beta'] = self.beta_from_b_eta(lya_params['bias_eta'], lya_params['bias'], cosmo=cosmo)
            # remove bias_eta
            lya_params.pop('bias_eta')
        if np.any(np.asarray(lya_params['bias']) > 0): # some versions of Forestflow might output a positive bias
            lya_params['bias'] = -1.0 * lya_params['bias'] # change sign to match cupix convention
        if np.any(np.asarray(lya_params['beta']) < 0):
            warn(f"Negative Lya beta={lya_params['beta']} from ForestFlow parameters; check the sign convention of bias / bias_eta.")
        return lya_params


    def beta_from_b_eta(self, b_eta, bias, cosmo=None):
        f = cosmo.compute_growth_rate(self.z)
        beta = b_eta * f / bias
        return beta
    

def get_priors_gadget(z, model, verbose=False, extra_params=[]):
    ''' Get the min/max values for the gadget simulations. If you pass named_param,
    you will only get the min/max for that param.'''
    igm_parnames = ['Delta2_p', 'n_p', 'mF', 'gamma', 'sigT_Mpc', 'kF_Mpc']
    ff_parnames = ['bias', 'beta', 'q1', 'kvav', 'av', 'bv', 'kp', 'q2']
    if 'igm' in model:
        parnames = igm_parnames
    elif 'arinyo' in model:
        parnames = ff_parnames
    else:
        raise ValueError("Error in get_priors_gadget: model should include either 'igm' or 'arinyo'")
    # apply the model from the central gadget sims
    gadget_short_info_file = get_path_repo('cupix') + '/data/emulator/ff_training_info.csv'
    train_test_info = pd.read_csv(gadget_short_info_file)
    # set up a smooth function of z for the mean, min, and max values of desired params
    z_all = train_test_info['z'].to_numpy()    
    sortidx = np.argsort(z_all)
    z_all = z_all[sortidx]
    priors_dict = {}
    for par in parnames+extra_params:
        if par+"_central" in train_test_info.columns:
            cs_central = CubicSpline(z_all, train_test_info[par+"_central"][sortidx])
            cs_min = CubicSpline(z_all, train_test_info[par+"_min"][sortidx])
            cs_max = CubicSpline(z_all, train_test_info[par+"_max"][sortidx])
            par_central_interp = cs_central(z)
            par_min_interp = cs_min(z)
            par_max_interp = cs_max(z)
            if verbose: print(f"for parameter {par}, interpolated central value is {par_central_interp}, min is {par_min_interp}, max is {par_max_interp}")
            priors_dict[par] = {
                "mean": par_central_interp,
                "std": 0.5*(par_max_interp - par_min_interp), # approximation
                "max": par_max_interp,
                "min": par_min_interp
            }
        else:
            print("Parameter", par, "not found in training info file for redshift", z)
    if 'arinyo' in model:
        # replace with known minima/maxima where needed
        priors_dict['q1']['min'] = max(0, priors_dict['q1']['min']) # q1 should be positive or zero
        priors_dict['q2']['min'] = max(0, priors_dict['q2']['min']) # q2 should be positive or zero
        priors_dict['av']['min'] = max(0, priors_dict['av']['min']) # av should be positive or zero
        priors_dict['bv']['min'] = max(0, priors_dict['bv']['min']) # bv should be positive or zero
        priors_dict['beta']['min'] = max(0, priors_dict['beta']['min']) # beta should be positive
        priors_dict['bias']['max'] = min(0, priors_dict['bias']['max']) # bias should be negative
    
    return priors_dict

def get_priors_gaikwad(z):
    """ Gaikwad+ 2021 IGM parameters """
    # From Table 2 in https://arxiv.org/pdf/2009.00016:
    zs = np.array([2.2, 2.4, 2.6, 2.8])
    T0 = np.array([11000, 12750, 13500, 14750])
    T0_errs = np.array([1028, 1132, 1390, 1341])
    gamma = np.array([1.425, 1.325, 1.275, 1.250])
    gamma_errs = np.array([0.133, 0.122, 0.122, 0.109])
    # set up a smooth function of z for the mean, min, and max values of desired params
    T0_interp = np.interp(z, zs, T0)
    T0_err_interp = np.interp(z, zs, T0_errs)
    
    # convert T0 to sigmaT
    # just use a Planck 18 cosmo
    cosmo = cosmology.Cosmology()
    dkms_dMpc = cosmo.get_dkms_dMpc(z)
    sigT_kms = thermal_broadening_kms(T0_interp)
    sigT_Mpc = sigT_kms / dkms_dMpc
    sigT_kms_err = thermal_broadening_kms(T0_interp + T0_err_interp) - sigT_kms
    sigT_Mpc_err = sigT_kms_err / dkms_dMpc
    gamma_interp = np.interp(z, zs, gamma)
    gamma_err_interp = np.interp(z, zs, gamma_errs)
    priors_dict = {'sigT_Mpc':{}, 'gamma':{}}
    priors_dict['sigT_Mpc']['mean'] = sigT_Mpc
    priors_dict['sigT_Mpc']['std'] = sigT_Mpc_err
    priors_dict['sigT_Mpc']['min'] = sigT_Mpc - 5*sigT_Mpc_err
    priors_dict['sigT_Mpc']['max'] = sigT_Mpc + 5*sigT_Mpc_err
    priors_dict['gamma']['mean'] = gamma_interp
    priors_dict['gamma']['std'] = gamma_err_interp
    priors_dict['gamma']['min'] = gamma_interp - 5*gamma_err_interp
    priors_dict['gamma']['max'] = gamma_interp + 5*gamma_err_interp

    return priors_dict

def get_priors_colore(z, as_lyaparams=False):
    assert np.any(np.isclose(z, [2.2, 2.4, 2.6, 2.8])), f"We only have CoLoRe fits for redshifts in [2.2, 2.4, 2.6, 2.8], got z={z}"
    ff_parnames = ['bias', 'beta', 'q1', 'kvav', 'av', 'bv', 'kp', 'q2']
    # Load Laura's CF fits for all redshifts
    priors_dict = {}
    
    
    with fits.open(get_path_repo('cupix')+f"/data/colore_xi/bin_{z:.1f}/lyaxlya.fits") as zbin_cf_file:
        bestfit_params = {}
        for par in ff_parnames:
            if par == "bias":
                val = zbin_cf_file[1].header['bias_LYA']
            elif par == "beta":
                val = zbin_cf_file[1].header['beta_LYA']
            elif par == "q1":
                val = zbin_cf_file[1].header['dnl_arinyo_q1']
            elif par == "kvav":
                val = zbin_cf_file[1].header['dnl_arinyo_kv']**zbin_cf_file[1].header['dnl_arinyo_av']
            elif par == "av":
                val = zbin_cf_file[1].header['dnl_arinyo_av']
            elif par == "bv":
                val = zbin_cf_file[1].header['dnl_arinyo_bv']
            elif par == "kp":
                val = zbin_cf_file[1].header['dnl_arinyo_kp']
            elif par == "q2":
                if 'dnl_arinyo_q2' in zbin_cf_file[1].header:
                    val = zbin_cf_file[1].header['dnl_arinyo_q2']
                else:
                    val = 0
            bestfit_params[par] = val
    if as_lyaparams:
        bestfit_params = lya_params_from_arinyo_params(bestfit_params)
    for par in bestfit_params:
        val = bestfit_params[par]
        priors_dict[par] = {
            "mean": val,
            "std": 0.5*np.abs(val), # arbitrary
            "max": val + 5 * 0.5*np.abs(val), # arbitrary
            "min": val - 5 * 0.5*np.abs(val), # arbitrary

        }
    # replace with known minima
    priors_dict['q1']['min'] = max(0, priors_dict['q1']['min']) # q1 should be positive or zero
    priors_dict['q2']['min'] = max(0, priors_dict['q2']['min']) # q2 should be positive or zero
    priors_dict['av']['min'] = max(0, priors_dict['av']['min']) # av should be positive or zero
    priors_dict['bv']['min'] = max(0, priors_dict['bv']['min']) # bv should be positive or zero
    priors_dict['beta']['min'] = max(0, priors_dict['beta']['min']) # beta should be positive
    priors_dict['bias']['max'] = min(0, priors_dict['bias']['max']) # bias should be negative
    
    return priors_dict
        

def no_unrecognized_lya_params(config):
    " Check that the config does not contain any unrecognized parameters "
    for par in config:
        assert par in allowed_lya_params(), f"lya_param {par} not recognized, allowed parameters are {allowed_lya_params}"
    
def no_unrecognized_igm_params(config):
    " Check that the config does not contain any unrecognized parameters "
    if config is not None:
        for par in config:
            assert par in allowed_igm_params(), f"igm_param {par} not recognized, allowed parameters are {allowed_igm_params}"

def allowed_lya_params():
    return ['bias', 'beta', 'q1', 'kv_Mpc', 'av', 'bv', 'kp_Mpc', 'q2']

def allowed_igm_params():
    return ['Delta2_p', 'n_p', 'mF', 'gamma', 'sigT_Mpc', 'kF_Mpc']

def no_conflicting_params(config):
    """ Accepts a dictionary of theory config parameters,
    checks that the parameter names are all allowed and that the
    user is not trying to pass parameters for multiple model types at once """
    
    
    if 'default_lya_model' in config:
        no_unrecognized_default_models(config)
        # make sure the default lya model does not conflict with input parameters
        if 'igm' in config['default_lya_model']:
            for par in allowed_lya_params():
                assert par not in config, f"you cannot provide lya parameter {par} if default_lya_model is an igm model"
        elif 'arinyo' in config['default_lya_model']:
            for par in allowed_igm_params():
                assert par not in config, f"you cannot provide igm parameter {par} if default_lya_model is an arinyo model"
    # make sure the input parameters do not conflict with each other
    for par in allowed_lya_params():
        if par in config:
            for igm_par in allowed_igm_params():
                assert igm_par not in config, f"you cannot provide both lya parameter {par} and igm parameter {igm_par}"

def allowed_default_lya_models():
    """Single list of supported default_lya_model values, used by every check."""
    return [
        'best_fit_arinyo_from_p1d',
        'best_fit_arinyo_from_colore',
        'pressure_only_arinyo_from_colore',
        'gadget_arinyo_central',
        'best_fit_igm_from_p1d',
        'best_fit_igm_from_p1d_plus_gaikwad',
        'gadget_igm_central',
        'best_fit_igm_from_gadget_plus_gaikwad',
    ]

def no_unrecognized_default_models(config):
    if 'default_lya_model' in config:
        assert config['default_lya_model'] in allowed_default_lya_models(), (
            f"default_lya_model {config['default_lya_model']} not recognized. "
            f"The options are {allowed_default_lya_models()}"
        )

def lya_params_from_arinyo_params(ar_params):
    lya_params = ar_params.copy()
    lya_params['kp_Mpc'] = lya_params.pop('kp')
    kvav = lya_params.pop('kvav')
    lya_params['kv_Mpc'] = np.exp( np.log(kvav) / lya_params['av'] )
    if lya_params['bias'] > 0: # some versions of Forestflow might output a positive bias
        lya_params['bias'] = -1.0 * lya_params['bias'] # change sign to match cupix convention
    assert 'beta' in lya_params, "beta must be in Arinyo params"
    return lya_params