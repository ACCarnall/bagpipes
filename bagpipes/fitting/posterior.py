from __future__ import print_function, division, absolute_import

import numpy as np

import os
import h5py

from copy import deepcopy

from .fitted_model import fitted_model
from .prior import dirichlet

from ..models.star_formation_history import star_formation_history
from ..models.model_galaxy import model_galaxy

from .. import utils
from .. import config


class posterior(object):
    """ Provides access to the outputs from fitting models to data and
    calculating posterior predictions for derived parameters (e.g. for
    star-formation histories, rest-frane magnitudes etc).

    Parameters
    ----------
    galaxy : bagpipes.galaxy
        A galaxy object containing the photomeric and/or spectroscopic
        data you wish to fit.

    run : string - optional
        The subfolder into which outputs will be saved, useful e.g. for
        fitting more than one model configuration to the same data.

    n_samples : float - optional
        The number of posterior samples to generate for each quantity.
    """

    def __init__(self, gal_list, run=".", n_samples=500):

        self.gal_list = gal_list
        self.run = run
        self.n_samples = n_samples

        # assign orider to the galaxy objects
        for i,gal in enumerate(self.gal_list):
            gal.order = i+1

        fname = "pipes/posterior/" + self.run + "/" + self.gal_list[0].ID + ".h5"

        # Check to see whether the object has been fitted.
        if not os.path.exists(fname):
            raise IOError("Fit results not found for " + self.gal_list[0].ID + ".")

        # Reconstruct the fitted model.
        file = h5py.File(fname, "r")

        fit_info_str = file.attrs["fit_instructions"]
        fit_info_str = fit_info_str.replace("array", "np.array")
        fit_info_str = fit_info_str.replace("float", "np.float")
        fit_info_str = fit_info_str.replace("np.np.", "np.")
        self.fit_instructions = eval(fit_info_str)

        self.fitted_model = fitted_model(self.gal_list, self.fit_instructions)

        # 2D array of samples for the fitted parameters only.
        self.samples2d = np.array(file["samples2d"])

        # If fewer than n_samples exist in posterior, reduce n_samples
        if self.samples2d.shape[0] < self.n_samples:
            self.n_samples = self.samples2d.shape[0]

        # Randomly choose points to generate posterior quantities
        self.indices = np.random.choice(self.samples2d.shape[0],
                                        size=self.n_samples, replace=False)

        self.samples = {}  # Store all posterior samples

        dirichlet_comps = []  # Do any parameters follow Dirichlet dist

        # Add 1D posteriors for fitted params to the samples dictionary
        for i in range(self.fitted_model.ndim):
            param_name = self.fitted_model.params[i]

            if "dirichlet" in param_name:
                dirichlet_comps.append(param_name.split(":")[0])

            self.samples[param_name] = self.samples2d[self.indices, i]

        self.get_dirichlet_tx(dirichlet_comps)

        self.get_basic_quantities()

    def get_dirichlet_tx(self, dirichlet_comps):
        """ Calculate tx vals for any Dirichlet distributed params. """

        if len(dirichlet_comps) > 0:
            comp = dirichlet_comps[0]

            r_samples = []

            # Pull out the values of the fitted "r" parameters
            for i in range(len(self.fitted_model.params)):
                split = self.fitted_model.params[i].split(":")
                if (split[0] == comp) and ("dirichlet" in split[1]):
                    r_samples.append(self.samples2d[:, i])

            r_values = np.c_[r_samples].T
            self.samples[comp + ":r"] = r_values
            self.samples[comp + ":tx"] = np.zeros_like(r_values)

            # Convert the fitted "r" params into tx values.
            for i in range(self.samples2d.shape[0]):
                alpha = self.fit_instructions[comp]["alpha"]
                r = self.samples[comp + ":r"][i, :]
                self.samples[comp + ":tx"][i, :] = dirichlet(r, alpha)[:-1]

            # Get the age of the Universe to convert tx into Gyr.
            if "redshift" in self.fitted_model.params:
                redshift_ind = self.fitted_model.params.index("redshift")
                age_of_universe = np.interp(self.samples2d[:, redshift_ind],
                                            utils.z_array, utils.age_at_z)
                age_of_universe = np.expand_dims(age_of_universe, axis=1)

            else:
                age_of_universe = np.interp(self.fit_instructions["redshift"],
                                            utils.z_array, utils.age_at_z)

            self.samples[comp + ":tx"] *= age_of_universe

    def get_basic_quantities(self):
        """Calculates basic posterior quantities, these are fast as they
        are derived only from the SFH model, not the spectral model. """

        if "stellar_mass" in list(self.samples):
            return

        self.fitted_model._update_model_components(self.samples2d[0, :])
        self.sfh = star_formation_history(self.fitted_model.model_components)

        quantity_names = ["stellar_mass", "formed_mass", "sfr", "ssfr", "nsfr",
                          "mass_weighted_age", "tform", "tquench",
                          "mass_weighted_zmet"]

        for q in quantity_names:
            self.samples[q] = np.zeros(self.n_samples)

        self.samples["sfh"] = np.zeros((self.n_samples,
                                        self.sfh.ages.shape[0]))

        quantity_names += ["sfh"]

        for i in range(self.n_samples):
            param = self.samples2d[self.indices[i], :]
            self.fitted_model._update_model_components(param)
            self.sfh.update(self.fitted_model.model_components)

            for q in quantity_names:
                self.samples[q][i] = getattr(self.sfh, q)

    def get_advanced_quantities(self):
        """Calculates advanced derived posterior quantities, these are
        slower because they require the full model spectra. """

        if "spectrum_full" in list(self.samples):
            return

        self.fitted_model._update_model_components(self.samples2d[0, :])
        self.model_gal_list = []
        for gal in self.gal_list:
            self.model_gal_list.append(
                model_galaxy(
                    self.fitted_model.model_components,
                    filt_list=gal.filt_list,
                    spec_wavs=gal.spec_wavs,
                    index_list=gal.index_list,
                    spec_units=gal.out_units,
                    phot_units=gal.out_units
                )
            )

        general_quantities = ["uvj"]

        obs_specific_quantities = ["photometry", "spectrum", "spectrum_full", "indices"]

        # create empty arrays for quantities that are not specific to the observation
        for q in general_quantities:
            size = getattr(self.model_gal_list[0], q).shape[0]
            self.samples[q] = np.zeros((self.n_samples, size))

        if "dla" in list(self.fitted_model.model_components):
            size = self.model_gal_list[0].spectrum_full.shape[0]
            self.samples["dla_transmission"] = np.zeros((self.n_samples, size))

        if "dust" in list(self.fitted_model.model_components):
            size = self.model_gal_list[0].spectrum_full.shape[0]
            self.samples["dust_curve"] = np.zeros((self.n_samples, size))

        if "nebular" in list(self.fitted_model.model_components):
            blank_arrays = [np.zeros(self.n_samples)
                            for i in range(len(config.line_names))]
            line_post_dict = dict(zip(config.line_names, blank_arrays))
            self.samples["line_fluxes"] = line_post_dict

        # now create empty arrays for the quantities that are specific to the observation
        for i,gal,model_gal in zip(range(len(self.gal_list)),self.gal_list,self.model_gal_list):
            quantity_names = [q for q in obs_specific_quantities if q in dir(model_gal)]

            for q in quantity_names:
                size = getattr(model_gal, q).shape[0]
                self.samples[f'{q}{i+1}'] = np.zeros((self.n_samples, size))

            # commented chisq_phot out because this quantity is no longer saved
            # per object in fitted_model._lnlike_phot, so it cannot be accessed
            #if gal.photometry_exists:
            #    self.samples["chisq_phot"] = np.zeros(self.n_samples)

            if f"calib{i+1}" in list(self.fitted_model.model_components):
                size = model_gal.spectrum.shape[0]
                self.samples[f"calib{i+1}"] = np.zeros((self.n_samples, size))

            if f"noise{i+1}" in list(self.fitted_model.model_components):
                type = self.fitted_model.model_components[f"noise{i+1}"]["type"]
                if type.startswith("GP"):
                    size = model_gal.spectrum.shape[0]
                    self.samples[f"noise{i+1}"] = np.zeros((self.n_samples, size))

        for i in range(self.n_samples):
            param = self.samples2d[self.indices[i], :]
            self.fitted_model._update_model_components(param)
            self.fitted_model.lnlike(param)

            # fill in values for quantities not specific to observation
            
            if "dla" in list(self.fitted_model.model_components):
                dla_trans = self.fitted_model.model_gal.dla_trans
                self.samples["dla_transmission"][i] = dla_trans

            if "dust" in list(self.fitted_model.model_components):
                dust_curve = self.fitted_model.model_gal_list[0].dust_atten.A_cont
                self.samples["dust_curve"][i] = dust_curve

            if "nebular" in list(self.fitted_model.model_components):
                for key in config.line_names:
                    line_flux = self.fitted_model.model_gal_list[0].line_fluxes[key]
                    self.samples["line_fluxes"][key][i] = line_flux

            for q in general_quantities:
                self.samples[q][i] = getattr(self.fitted_model.model_gal_list[0], q)

            # fill in values for quantities specific to observation
            for j,gal,model_gal in zip(range(len(self.gal_list)),self.gal_list,self.model_gal_list):
                quantity_names = [q for q in obs_specific_quantities if q in dir(model_gal)]

                # if self.gal.photometry_exists:
                #     self.samples["chisq_phot"][i] = self.fitted_model.chisq_phot

                if f"calib{j+1}" in list(self.fitted_model.model_components):
                    self.samples[f"calib{j+1}"][i] = gal.calib.model

                if f"noise{j+1}" in list(self.fitted_model.model_components):
                    type = self.fitted_model.model_components[f"noise{j+1}"]["type"]
                    if type.startswith("GP"):
                        self.samples[f"noise{j+1}"][i] = gal.noise.mean()

                for q in quantity_names:
                    if q == "spectrum":
                        spectrum = getattr(self.fitted_model.model_gal_list[j], q)[:, 1]
                        self.samples[f'{q}{j+1}'][i] = spectrum
                        continue

                    self.samples[f'{q}{j+1}'][i] = getattr(self.fitted_model.model_gal_list[j], q)

    def predict(self, filt_list=None, spec_wavs=None, spec_units="ergscma",
                phot_units="ergscma", index_list=None):
        """Obtain posterior predictions for new observables not included
        in the data. """

        self.prediction = {}

        self.fitted_model._update_model_components(self.samples2d[0, :])
        model = model_galaxy(self.fitted_model.model_components,
                             filt_list=filt_list, phot_units=phot_units,
                             spec_wavs=spec_wavs, index_list=index_list)

        all_names = ["photometry", "spectrum", "indices"]

        all_model_keys = dir(model)
        quantity_names = [q for q in all_names if q in all_model_keys]

        for q in quantity_names:
            size = getattr(model, q).shape[0]
            self.prediction[q] = np.zeros((self.n_samples, size))

        for i in range(self.n_samples):
            param = self.samples2d[self.indices[i], :]
            self.fitted_model._update_model_components(param)
            model.update(self.fitted_model.model_components)

            for q in quantity_names:
                if q == "spectrum":
                    spectrum = getattr(model, q)[:, 1]
                    self.prediction[q][i] = spectrum
                    continue

                self.prediction[q][i] = getattr(model, q)

    def predict_basic_quantities_at_redshift(self, redshift,
                                             sfh_type="dblplaw"):
        """ Predicts basic (SFH-based) quantities at a specified higher
        redshift. This is a bit experimental, there's probably a better
        way. Only works for models with a single SFH component. """

        self.prediction_at_z = {}

        #if "stellar_mass" in list(self.prediction_at_z):
        #    return

        self.fitted_model._update_model_components(self.samples2d[0, :])
        self.sfh = star_formation_history(self.fitted_model.model_components)

        quantity_names = ["stellar_mass", "formed_mass", "sfr", "ssfr", "nsfr",
                          "mass_weighted_age", "tform", "tquench"]

        for q in quantity_names:
            self.prediction_at_z[q] = np.zeros(self.n_samples)

        self.prediction_at_z["sfh"] = np.zeros((self.n_samples,
                                                self.sfh.ages.shape[0]))

        quantity_names += ["sfh"]

        for i in range(self.n_samples):
            param = self.samples2d[self.indices[i], :]
            self.fitted_model._update_model_components(param)
            self.sfh.update(self.fitted_model.model_components)

            formed_mass_at_z = self.sfh.massformed_at_redshift(redshift)

            model_comp = deepcopy(self.fitted_model.model_components)

            model_comp["redshift"] = redshift
            model_comp[sfh_type]["massformed"] = formed_mass_at_z

            self.sfh.update(model_comp)

            for q in quantity_names:
                self.prediction_at_z[q][i] = getattr(self.sfh, q)
