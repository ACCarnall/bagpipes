from __future__ import print_function, division, absolute_import

import numpy as np

try:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

except RuntimeError:
    pass

from .general import *
from .plot_galaxy import (plot_galaxy, add_observed_photometry,
                          add_observed_photometry_linear)
from .plot_spectrum import add_spectrum


def plot_spectrum_posterior(fit, figsize=None, show=False, save=True):
    """ Plot the observational data and posterior from a fit object.

    If only photometry was fitted, this shows the observed and fitted
    photometry, with the posterior model spectrum in the background.

    If a spectrum was fitted, the figure has a main panel showing the
    observed and fitted spectrum (and any photometry, and AGN
    component), with smaller panels below showing the residuals, the
    fitted Gaussian process noise (if fitted) and the calibration
    polynomial (if fitted). If photometry was also fitted, a separate
    panel at the bottom shows the observed and fitted photometry.

    Parameters
    ----------
    fit : bagpipes.fit
        The fit object to plot.

    figsize : tuple - optional
        Size of the figure. By default, this depends on the number of
        panels.

    show : bool - optional
        Whether to show the figure.

    save : bool - optional
        Whether to save the figure to pipes/plots/[run]/[ID]_fit.pdf.

    Returns
    -------
    fig : matplotlib.figure.Figure

    axes : list
        The matplotlib axes. For photometry only fits, these are the
        axes returned by plot_galaxy. Otherwise, they are the main
        spectrum panel, the residual panel, then the noise and
        calibration panels (if present), then the photometry panel
        (if present).
    """

    fit.posterior.get_advanced_quantities()

    update_rcParams()

    if not fit.galaxy.spectrum_exists:
        fig, axes, y_scale = plot_galaxy(fit.galaxy, show=False,
                                         return_y_scale=True)

        add_photometry_posterior(fit, axes[-1], zorder=2,
                                 y_scale=y_scale[-1])

        _save_show(fit, fig, save, show)

        return fig, axes

    phot_panel = fit.galaxy.photometry_exists
    noise_panel = "noise" in list(fit.posterior.samples)
    calib_panel = "calib" in list(fit.posterior.samples)

    if tex_on:
        wavelength_label = "$\\lambda / \\mathrm{\\AA}$"
        calib_label = "$P(\\lambda)$"

    else:
        wavelength_label = "lambda / A"
        calib_label = "P(lambda)"

    # Set up the stack of spectroscopic panels, with no gaps between
    # them, and a separate photometry panel below if needed.
    names = ["spec", "res"]
    if noise_panel:
        names.append("noise")

    if calib_panel:
        names.append("calib")

    # Panel heights are set at the end, once the y ranges are known.
    ratios = [3] + [1]*(len(names) - 1)
    user_figsize = figsize is not None

    if figsize is None:
        figsize = (15, 1.2*np.sum(ratios) + 1.2*4*phot_panel)

    fig = plt.figure(figsize=figsize)

    if phot_panel:
        outer = fig.add_gridspec(2, 1, height_ratios=[np.sum(ratios), 3],
                                 hspace=0.3, top=1., bottom=0.)
        spec_gs = outer[0].subgridspec(len(names), 1, height_ratios=ratios,
                                       hspace=0.)

    else:
        spec_gs = fig.add_gridspec(len(names), 1, height_ratios=ratios,
                                   hspace=0., top=1., bottom=0.)

    ax = {}
    for i, name in enumerate(names):
        ax[name] = fig.add_subplot(spec_gs[i],
                                   sharex=(ax["spec"] if i else None))

    if phot_panel:
        ax["phot"] = fig.add_subplot(outer[1])

    spectrum = fit.galaxy.spectrum
    wavs = spectrum[:, 0]

    # Masked pixels have their uncertainties set to a very large value.
    masked = ~np.isfinite(spectrum[:, 2]) | (spectrum[:, 2] > 1e50)
    obs_noise = np.where(masked, np.nan, spectrum[:, 2])

    # Main panel: observed spectrum, fitted spectrum, and the physical
    # model before any calibration polynomial or GP noise is applied.
    # Don't show masked pixels in the main panel.
    shown = np.copy(spectrum)
    shown[masked, 1:] = np.nan
    ymax = 1.05*np.nanmax(spectrum[~masked, 1])
    y_scale = add_spectrum(shown, ax["spec"], ymax=ymax,
                           label=_tex("Observed spectrum"))
    add_spectrum_posterior(fit, ax["spec"], zorder=6, y_scale=y_scale,
                           label=_tex("Posterior model"))

    if noise_panel or calib_panel:
        before = ("calibration and GP noise" if noise_panel and calib_panel
                  else "GP noise" if noise_panel else "calibration")
        add_physical_spec(ax["spec"], fit, y_scale=y_scale,
                          label=_tex("Physical model (before " + before
                                     + ")"))

    if noise_panel:
        ax["spec"].legend(loc="lower right", fontsize=12, framealpha=1.)

    # Start the y axis at zero, and tighten the upper limit around the
    # unmasked part of the spectrum.
    good_flux = spectrum[~masked, 1]*10**-y_scale
    top = ax["spec"].get_ylim()[1]
    ax["spec"].set_ylim(0., min(top, 1.1*good_flux.max()))

    if phot_panel:
        add_observed_photometry_linear(fit.galaxy, ax["spec"],
                                       y_scale=y_scale)
        y_scale_phot = add_observed_photometry(fit.galaxy, ax["phot"])
        add_photometry_posterior(fit, ax["phot"], zorder=2,
                                 y_scale=y_scale_phot)

    if "agn" in fit.fit_instructions:
        agn = _agn_spectrum_samples(fit)*10**-y_scale
        agn_post = np.percentile(agn, (16, 50, 84), axis=0)

        ax["spec"].plot(wavs, agn_post[1], color="maroon", zorder=5)
        ax["spec"].fill_between(wavs, agn_post[0], agn_post[2],
                                color="pink", alpha=0.7, zorder=4,
                                linewidth=0)

    # Residual panel.
    residuals = get_residual_spec(fit, y_scale)
    residuals[masked] = np.nan

    ax["res"].axhline(0., color="black", ls="--", lw=1)
    ax["res"].plot(wavs, residuals, color="sandybrown", zorder=1)
    _panel_label(ax["res"], "$\\mathrm{Residual}$")
    unc_lines = add_obs_unc(fit, ax["res"], obs_noise, y_scale)
    ax["res"].legend(loc="upper right", fontsize=11, framealpha=1.,
                     ncol=len(unc_lines))
    ax["res"].set_ylim(_padded_limits([residuals] + unc_lines))

    # GP noise panel.
    if noise_panel:
        noise = np.percentile(fit.posterior.samples["noise"],
                              (16, 50, 84), axis=0)*10**-y_scale

        ax["noise"].axhline(0., color="black", ls="--", lw=1)
        ax["noise"].plot(wavs, noise[1], color="sandybrown", zorder=1)
        ax["noise"].fill_between(wavs, noise[0], noise[2],
                                 color="navajowhite", zorder=-1, linewidth=0)
        _panel_label(ax["noise"], "$\\mathrm{GP\\ noise}$")
        unc_lines = add_obs_unc(fit, ax["noise"], obs_noise, y_scale)
        ax["noise"].set_ylim(_padded_limits([noise] + unc_lines))

    # Calibration polynomial panel.
    if calib_panel:
        calib = np.percentile(fit.posterior.samples["calib"],
                              (16, 50, 84), axis=0)

        ax["calib"].axhline(1., color="black", ls="--", lw=1)
        ax["calib"].plot(wavs, calib[1], color="sandybrown", zorder=1)
        ax["calib"].fill_between(wavs, calib[0], calib[2],
                                 color="navajowhite", zorder=-1, linewidth=0)
        ax["calib"].set_ylabel(calib_label, fontsize="small")

    # Shade masked regions.
    for name in names:
        draw_vertical_mask_regions(ax[name], wavs, masked)

    # Only the bottom spectroscopic panel gets x tick labels.
    ax["spec"].set_xlim(wavs.min(), wavs.max())
    for name in names[:-1]:
        ax[name].tick_params(labelbottom=False)
        ax[name].set_xlabel("")

    auto_x_ticks(ax[names[-1]])
    ax[names[-1]].set_xlabel(wavelength_label)

    # Make the spectrum, residual and noise panels (which share the same
    # y units) have the same vertical scale. The spectrum panel is
    # 3.6 inches tall by default, but made taller (up to 6 inches) if
    # needed to keep the residual panel at least 1 inch tall. The
    # calibration panel has its own units, so is always 1.2 inches.
    def y_range(name):
        return np.diff(ax[name].get_ylim())[0]

    unit_height = 1.2
    inches_per_unit = 3*unit_height/y_range("spec")
    inches_per_unit = max(inches_per_unit, 1./y_range("res"))
    inches_per_unit = min(inches_per_unit, 6./y_range("spec"))
    heights = []
    for name in names:
        if name == "calib":
            heights.append(unit_height)

        else:
            heights.append(y_range(name)*inches_per_unit)

    spec_gs.set_height_ratios(heights)

    if phot_panel:
        outer.set_height_ratios([np.sum(heights), 4*unit_height])

    if not user_figsize:
        fig.set_size_inches(figsize[0],
                            np.sum(heights) + 4*unit_height*phot_panel)

    for axis in ax.values():
        axis.set_position(axis.get_subplotspec().get_position(fig))

    # Stop tick labels on neighbouring panels overlapping, using fewer
    # ticks on thinner panels, and only the zero line on very thin ones.
    for name in names[1:]:
        height = ax[name].get_position().height*fig.get_size_inches()[1]
        if height < 0.6:
            ax[name].set_yticks([1. if name == "calib" else 0.])

        else:
            nbins = max(2, int(height/0.3))
            locator = mpl.ticker.MaxNLocator(nbins=nbins)
            low, high = ax[name].get_ylim()
            margin = 0.15*(high - low)
            ticks = locator.tick_values(low, high)
            ax[name].set_yticks(ticks[(ticks > low + margin)
                                      & (ticks < high - margin)])
            ax[name].set_ylim(low, high)

    # The main panel's y label also applies to the residual and noise
    # panels, so centre it on all three, to the left of their tick
    # labels. The calibration panel's label is aligned with it.
    flux_names = [name for name in names if name != "calib"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = min(ax[name].yaxis.get_tightbbox(renderer).x0
               for name in flux_names
               if ax[name].yaxis.get_tightbbox(renderer) is not None)

    spec_box = ax["spec"].get_window_extent()
    bottom = ax[flux_names[-1]].get_window_extent().y0
    to_axes = ax["spec"].transAxes.inverted()
    x, y_top = to_axes.transform((left, spec_box.y1))
    _, y_bottom = to_axes.transform((left, bottom))

    ax["spec"].yaxis.set_label_coords(x - 0.005, (y_top + y_bottom)/2.)
    ax["spec"].yaxis.label.set_horizontalalignment("center")
    ax["spec"].yaxis.label.set_verticalalignment("bottom")

    if calib_panel:
        ax["calib"].yaxis.set_label_coords(x - 0.005, 0.5)
        ax["calib"].yaxis.label.set_verticalalignment("bottom")

    axes = [ax[name] for name in names]
    if phot_panel:
        axes.append(ax["phot"])

    _save_show(fit, fig, save, show)

    return fig, axes


def _tex(text):
    """ Format text to match the other (LaTeX) labels. """

    return "$\\mathrm{" + text.replace(" ", "\\ ") + "}$"


def _panel_label(ax, label):
    """ Label a small panel with text in its top left corner. """

    ax.text(0.005, 0.92, label, transform=ax.transAxes, ha="left",
            va="top", fontsize=14, zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.))


def _save_show(fit, fig, save, show):
    if save:
        plotpath = "pipes/plots/" + fit.run + "/" + fit.galaxy.ID + "_fit.pdf"
        plt.savefig(plotpath, bbox_inches="tight")
        plt.close(fig)

    if show:
        plt.show()
        plt.close(fig)


def add_photometry_posterior(fit, ax, zorder=4, y_scale=None, color1=None,
                             color2=None, skip_no_obs=False,
                             background_spectrum=True, label=None):

    if color1 is None:
        color1 = "navajowhite"

    if color2 is None:
        color2 = "darkorange"

    mask = (fit.galaxy.photometry[:, 1] > 0.)
    upper_lims = fit.galaxy.photometry[:, 1] + fit.galaxy.photometry[:, 2]
    ymax = 1.05*np.max(upper_lims[mask])

    if not y_scale:
        y_scale = float(int(np.log10(ymax))-1)

    # Calculate posterior median redshift.
    if "redshift" in fit.fitted_model.params:
        redshift = np.median(fit.posterior.samples["redshift"])

    else:
        redshift = fit.fitted_model.model_components["redshift"]

    # Plot the posterior photometry and full spectrum.
    log_wavs = np.log10(fit.posterior.model_galaxy.wavelengths*(1.+redshift))
    log_eff_wavs = np.log10(fit.galaxy.filter_set.eff_wavs)

    if background_spectrum:
        spec_post = np.percentile(fit.posterior.samples["spectrum_full"],
                                  (16, 84), axis=0).T*10**-y_scale

        spec_post = spec_post.astype(float)  # fixes weird isfinite error

        ax.plot(log_wavs, spec_post[:, 0], color=color1,
                zorder=zorder-1, label=label)

        ax.plot(log_wavs, spec_post[:, 1], color=color1,
                zorder=zorder-1)

        ax.fill_between(log_wavs, spec_post[:, 0], spec_post[:, 1],
                        zorder=zorder-1, color=color1, linewidth=0)

    phot_post = np.percentile(fit.posterior.samples["photometry"],
                              (16, 84), axis=0).T

    for j in range(fit.galaxy.photometry.shape[0]):

        if skip_no_obs and fit.galaxy.photometry[j, 1] == 0.:
            continue

        phot_band = fit.posterior.samples["photometry"][:, j]
        mask = (phot_band > phot_post[j, 0]) & (phot_band < phot_post[j, 1])
        phot_1sig = phot_band[mask]*10**-y_scale
        wav_array = np.zeros(phot_1sig.shape[0]) + log_eff_wavs[j]

        if phot_1sig.min() < ymax*10**-y_scale:
            ax.scatter(wav_array, phot_1sig, color=color2,
                       zorder=zorder, alpha=0.05, s=100, rasterized=True)


def add_spectrum_posterior(fit, ax, zorder=4, y_scale=None, label=None):

    ymax = 1.05*np.max(fit.galaxy.spectrum[:, 1])

    if not y_scale:
        y_scale = float(int(np.log10(ymax))-1)

    wavs = fit.galaxy.spectrum[:, 0]
    spec_post = np.copy(fit.posterior.samples["spectrum"])

    if "calib" in list(fit.posterior.samples):
        spec_post /= fit.posterior.samples["calib"]

    if "noise" in list(fit.posterior.samples):
        spec_post += fit.posterior.samples["noise"]

    post = np.percentile(spec_post, (16, 50, 84), axis=0).T*10**-y_scale

    ax.plot(wavs, post[:, 1], color="sandybrown", zorder=zorder, lw=1.5,
            label=label)
    ax.fill_between(wavs, post[:, 0], post[:, 2], color="sandybrown",
                    zorder=zorder, alpha=0.75, linewidth=0)


def draw_vertical_mask_regions(ax, wavs, masked, color="lightgray"):
    """ Shade the masked regions of a spectrum on the passed axes. """

    if not np.any(masked):
        return

    edges = np.diff(np.r_[0, masked.astype(int), 0])
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1

    for start, end in zip(starts, ends):
        ax.axvspan(wavs[start], wavs[end], color=color, zorder=2, lw=0)


def get_residual_spec(fit, y_scale):
    """ The observed spectrum minus the posterior median fitted
    spectrum (including any calibration polynomial and GP noise). """

    spec_post = np.copy(fit.posterior.samples["spectrum"])

    if "calib" in list(fit.posterior.samples):
        spec_post /= fit.posterior.samples["calib"]

    if "noise" in list(fit.posterior.samples):
        spec_post += fit.posterior.samples["noise"]

    post_median = np.median(spec_post, axis=0)

    return (fit.galaxy.spectrum[:, 1] - post_median)*10**-y_scale


def add_physical_spec(ax, fit, y_scale=None, color="magenta", lw=1.,
                      label=None):
    """ Plot the posterior median model spectrum before any calibration
    polynomial or GP noise is applied. """

    if not y_scale:
        ymax = 1.05*np.max(fit.galaxy.spectrum[:, 1])
        y_scale = float(int(np.log10(ymax))-1)

    post_median = np.median(fit.posterior.samples["spectrum"], axis=0)
    ax.plot(fit.galaxy.spectrum[:, 0], post_median*10**-y_scale,
            color=color, lw=lw, zorder=4, label=label)


def add_obs_unc(fit, ax, obs_noise, y_scale, freeze_ylims=False):
    """ Plot the observational uncertainties on the passed axes, and
    the scaled uncertainties if the noise scaling was fitted. Returns
    a list of the plotted lines' y values. """

    wavs = fit.galaxy.spectrum[:, 0]
    ylims = ax.get_ylim()

    lines = [obs_noise*10**-y_scale]
    ax.plot(wavs, lines[0], color="steelblue", lw=1, zorder=4,
            label=_tex("Observed uncertainty"))

    if "noise:scaling" in list(fit.posterior.samples):
        scaling = np.median(fit.posterior.samples["noise:scaling"])
        lines.append(lines[0]*scaling)
        ax.plot(wavs, lines[1], color="cyan", lw=1, zorder=4, ls="--",
                label=_tex("Scaled uncertainty"))

    if freeze_ylims:
        ax.set_ylim(ylims)

    return lines


def _padded_limits(arrays, pad=0.25):
    """ y limits enclosing the passed arrays (and zero), with a margin
    of pad times the range above and below. """

    low = min(0., np.min([np.nanmin(a) for a in arrays]))
    high = max(0., np.max([np.nanmax(a) for a in arrays]))
    margin = pad*(high - low)

    return low - margin, high + margin


def _agn_spectrum_samples(fit):
    """ The AGN contribution to the fitted spectrum for each posterior
    sample, calculated in the same way as in model_galaxy (including
    any AGN dust attenuation and the calibration polynomial). """

    if "agn_spectrum" in list(fit.posterior.samples):
        return fit.posterior.samples["agn_spectrum"]

    post = fit.posterior
    fitted_model = post.fitted_model
    m = fitted_model.model_galaxy
    agn = np.zeros((post.n_samples, fit.galaxy.spectrum.shape[0]))

    for i in range(post.n_samples):
        fitted_model._update_model_components(post.samples2d[post.indices[i]])
        comp = fitted_model.model_components

        m.agn.update(comp["agn"])
        agn_spec = m.agn.spectrum*m.igm.trans(comp["redshift"])

        if m.agn_dust_atten:
            m.agn_dust_atten.update(comp["agn_dust"])
            A_cont = m.agn_dust_atten.A_cont
            agn_spec *= 10**(-comp["agn_dust"]["Av"]*A_cont/2.5)

        zplus1 = comp["redshift"] + 1.
        agn[i] = np.interp(m.spec_wavs, m.wavelengths*zplus1,
                           agn_spec/zplus1, left=0, right=0)

    if "calib" in list(post.samples):
        agn /= post.samples["calib"]

    post.samples["agn_spectrum"] = agn

    return agn
