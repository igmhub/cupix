import copy
from warnings import warn
import numpy as np



class ContaminantsModel(object):
    """Help the theory with contaminants (HCDs, metals, sky, continuum...)"""

    def __init__(self, z, config={'verbose':False}):
        """Create object from a dictionary"""
        self.z_lya = z
        self.lr_SiIII = 1206.52 # SiIII for now
        self.lr_SiII_1193 = 1193.3
        self.lr_SiII_1190 = 1190.4
        self.lr_SiII_1260 = 1260.42
        
        self.setup_from_config(config)
        return 


    def setup_from_config(self, config):
        """Setup from a dictionary"""
        self.verbose = config.get('verbose', False)
        if self.verbose: print('ContaminantsModel::setup_from_config')

        # set meaningful default values for all parameters
        self.default_hcd_params = self.get_default_hcd_params(config)
        self.default_metal_params = self.get_default_metal_params(config)
        self.default_sky_params = self.get_default_sky_params(config)
        self.default_continuum_params = self.get_default_continuum_params(config)

        # read the function xi_noise(theta) needed for the sky contamination
        self.xi_noise = self.read_xi_noise(config)

        return


    def get_default_hcd_params(self, config):
        # here we should get the default values based on the config and z
        # L_H in Mpc, not Mpc/h
        hcd_params = {'b_H': -0.02, 'beta_H': 0.5, 'L_H_Mpc': 5.0/0.67}

        # update parameters if present in config
        for par in hcd_params:
            if par in config:
                hcd_params[par] = config[par]

        return hcd_params


    def get_default_metal_params(self, config):
        # here we should get the default values based on the config and z
        metal_params = {'b_SiIII': -0.005, 'beta_SiIII': 0.5, 'b_SiII': -0.005, 'beta_SiII': 0.5}

        # update parameters if present in config
        for par in metal_params:
            if par in config:
                metal_params[par] = config[par]

        return metal_params


    def get_default_sky_params(self, config):
        # here we should get the default values based on the config and z

        # here we are mapping values from xi3d (Guy et al. 2024)
        a_noise = 3.8e-4
        # get b_noise in Mpc, using the bin width in Mpc/h, converting from Kronecker delta
        Delta_rp = 4 / 0.67
        sky_params = {'b_noise_Mpc': a_noise * Delta_rp}

        # update parameters based on preliminary fits of DESI DR2
        if np.isclose(self.z_lya, 2.2):
            sky_params['b_noise_Mpc'] = 0.0045
        elif np.isclose(self.z_lya, 2.4):
            sky_params['b_noise_Mpc'] = 0.0035
        elif np.isclose(self.z_lya, 2.6):
            sky_params['b_noise_Mpc'] = 0.0036
        elif np.isclose(self.z_lya, 2.8):
            sky_params['b_noise_Mpc'] = 0.0029
        elif 'b_noise_Mpc' not in config:
            warn(f"No DESI DR2 default b_noise_Mpc for z={self.z_lya} (only for z=2.2, 2.4, 2.6, 2.8); "
                 f"using the generic default {sky_params['b_noise_Mpc']:.4g}.")
        # update parameters if present in config
        for par in sky_params:
            if par in config:
                sky_params[par] = config[par]

        return sky_params


    def get_default_continuum_params(self, config):

        # here we should get the default values based on the config and z
        continuum_params = {'kC_Mpc': 0.012, 'pC': .5}

        # for now, use these values obtained from preliminary fits on mocks
        # first are fits to uncontaminated mocks, second are fits to ratio
        if np.isclose(self.z_lya, 2.2):
            continuum_params['kC_Mpc'] = 0.0193
            continuum_params['pC'] = 0.781
        elif np.isclose(self.z_lya, 2.4):
            continuum_params['kC_Mpc'] = 0.0152
            continuum_params['pC'] = 0.687
        elif np.isclose(self.z_lya, 2.6):
            continuum_params['kC_Mpc'] = 0.0129
            continuum_params['pC'] = 0.584
        elif np.isclose(self.z_lya, 2.8): 
            continuum_params['kC_Mpc'] = 0.0133
            continuum_params['pC'] = 0.613
        else:
            if not (
                'kC_Mpc' in config and 'pC' in config
            ):
                warn(f"No mock-fit default continuum parameters for z={self.z_lya} (only for z=2.2, 2.4, 2.6, 2.8); "
                     f"using kC_Mpc=0.012, pC=0.5.")
        # update parameters if present in config
        for par in continuum_params:
            if par in config:
                continuum_params[par] = config[par]

        return continuum_params


    def get_hcd_params(self, params):
        """Get the complete list of HCD parameters from defaults and input"""

        hcd_params = copy.deepcopy(self.default_hcd_params)
        for key in hcd_params:
            if key in params:
                hcd_params[key] = params[key]

        return hcd_params


    def get_metal_params(self, params):
        """Get the complete list of metal parameters from defaults and input"""

        metal_params = copy.deepcopy(self.default_metal_params)
        for key in metal_params:
            if key in params:
                metal_params[key] = params[key]

        return metal_params


    def get_sky_params(self, params):
        """Get the complete list of sky parameters from defaults and input"""

        sky_params = copy.deepcopy(self.default_sky_params)
        for key in sky_params:
            if key in params:
                sky_params[key] = params[key]

        return sky_params


    def get_continuum_params(self, params):
        """Get the complete list of continuum parameters from defaults and input"""

        continuum_params = copy.deepcopy(self.default_continuum_params)
        for key in continuum_params:
            if key in params:
                continuum_params[key] = params[key]

        return continuum_params


    def read_xi_noise(self, config):
        """Read function xi_noise(theta) for sky contamination"""

        from scipy.interpolate import interp1d
        from astropy.table import Table
        import cupix

        cupixpath = cupix.__path__[0].rsplit('/', 1)[0]
        fname=cupixpath+"/data/desi_instrument/desi-instrument-syst-for-forest-auto-correlation_arcmin.csv"
        syst_table = Table.read(fname)
        syst_interp = interp1d(syst_table["theta_arc"], syst_table["xi_noise"], kind='linear')

        return syst_interp


    def get_xi_noise(self, theta_arc):
        """Evaluate xi_noise at theta_arc"""

        return self.xi_noise(theta_arc)

def no_unrecognized_cont_params(config):
    " Check that the contaminant_config have the right names"
    allowed_cont_params = allowed_hcd_params() + allowed_metal_params() + allowed_sky_params() + allowed_continuum_params()
    if config is not None:
        for par in config:
            assert par in allowed_cont_params, f"contaminant_param {par} not recognized, allowed parameters are {allowed_cont_params}"
        
def allowed_sky_params():
    return ['b_noise_Mpc']

def allowed_hcd_params():
    return ['b_H', 'beta_H', 'L_H_Mpc']

def allowed_metal_params():
    return ['b_SiIII', 'beta_SiIII', 'b_SiII', 'beta_SiII']

def allowed_continuum_params():
    return ['kC_Mpc', 'pC']
