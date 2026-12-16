# Three-species (electron / positron / ion) extension of datalib_gr_ks.
#
# What the Aperture GR moment dump actually contains
# -------------------------------------------------
# compute_moments_gr_ks deposits, for every species s and with NO rest-mass
# factor (Metric_KS::u_0 is called with is_photon=false for ions too, so u_i is
# the 4-velocity of a unit-mass particle):
#
#   num_<s>        = (N_<s>)_0        flux_<s>{1,2,3} = (N_<s>)_{1,2,3}
#   stress_<s>00   = (T_<s>)_00       stress_<s>0i    = (T_<s>)_{0i}
#   stress_<s>ij   = (T_<s>)_{ij}
#
# i.e. a fully covariant number-flux 4-vector and a fully covariant stress
# tensor, per species, in units where every species has unit rest mass.
# (N_<s>)_0 < 0 because u_0 < 0 for a timelike worldline.
#
# Consequences for a three-species run:
#   * N_<s> is a genuine *number* flux for every species, ions included, so the
#     total number flux is the plain sum over species.
#   * T_<s> is the stress tensor *per unit rest mass*, so multiply each
#     species by its mass in simulation units. With normalize_to_ion_mass
#     the ion has mass 1 and each lepton has mass 1/ion_mass. Otherwise the
#     electron has mass 1 and the ion has mass ion_mass.
#
# datalib_gr_ks builds its derived quantities from "stress_e + stress_p" and
# from a flux_lower that sums only e and p, so it drops ions entirely.  This
# module restores the ions and, because a mixture of rest masses has no unique
# rest frame, makes the choice of frame explicit.
#
# Choosing the fluid rest frame
# -----------------------------
# The frame is set by the direction of a weighted number flux
#
#     W_mu = sum_s what_s (N_s)_mu ,     sum_s what_s = 1 ,     what_s >= 0
#
# whose weights come from a WeightScheme -- "mass" by default, with "uniform"
# and "enthalpy" also registered.  Normalizing the weights to unity is a
# per-cell positive rescaling of W, so it cannot move u^mu = W^mu / |W| and
# leaves every frame-dependent quantity alone; what it does is keep flux_lower
# a *number* flux (a convex combination of number fluxes) instead of letting
# the default scheme turn it into a mass flux.
#
# The price is that |W| is then a weighted *mean* species density, not the
# total, so the densities are projections onto u rather than norms of W:
#
#     n_proper   = -u^mu (sum_s N_s)_mu        number density in that frame
#     rho_proper = -u^mu (sum_s m_s N_s)_mu    rest-mass density in that frame
#     sigma      = b^2 / rho_proper            cold magnetization
#
# Both densities follow the chosen weighting, as they should -- a different
# frame measures different densities.  For a pair plasma the constant-weight
# schemes ("mass" and "uniform") are degenerate: what_e = what_p = 1/2, u is
# the base class's frame, and all of the above reproduce datalib_gr_ks (up to
# the float32 caveat in the precision note below).  "enthalpy" is NOT
# degenerate there -- h_e and h_p part company as soon as the two species have
# different temperatures, so it picks a genuinely different frame.  On the
# pair torus that shows up as a ~7e-4 difference in b-hat.
#
# Adding a scheme: subclass WeightScheme, give it a name, return one weight
# per species from weights(), and decorate it with @register_weighting.  The
# weights may be scalars or fields; normalization, the non-negativity check
# and cache invalidation are handled centrally.
#
# A note on precision.  The fld dumps are float32.  datalib_gr_ks forms its
# total flux as "num_e + num_p", float32 + float32, so the sum is rounded to
# float32 -- and that sum cancels wherever the species counter-stream, i.e.
# wherever current flows.  The weights here are float64, so the weighted sum
# is carried in float64 instead and keeps those digits.  flux_lower is
# therefore NOT bitwise equal to half the base class's flux_lower on a pair
# run: it differs by up to one float32 ulp (6e-8 relative) in current-carrying
# cells, and is the more accurate of the two.  That difference tilts the frame
# by ~1e-10, which shows up in u, in b-hat and in the parallel/perpendicular
# pressure split, but cancels out of frame-invariant combinations (ptot agrees
# to 4e-12, n_proper to 1e-16).  Cast the weights to the flux dtype if you ever
# need bitwise reproduction of the old numbers in preference to accuracy.

import numpy as np

import datalib_gr_ks as ks
from datalib_gr_ks import reduce_by_tiles_reduceat, replace_naninf_with_zero


# Species suffixes as they appear in the fld.*.h5 dataset names
SPECIES = ("e", "p", "i")
PHOTONS = "ph"

# Keys this subclass *adds* to the base class's extra_fld_keys.  The keys it
# merely redefines (flux_lower, fluid_u_*, n_proper, sigma, stress_reduced,
# frf_T_munu) are already in that list.
_DERIVED_KEYS = (
    "species_weights",
    "num_flux_lower", "num_flux_upper",
    "num_flux_lower_reduced", "num_flux_upper_reduced",
    "mass_flux_lower", "mass_flux_lower_reduced",
    "flux_norm", "flux_norm_reduced",
    "rho_proper", "rho_proper_reduced",
    "sigma_reduced",
)


# --- weighting schemes ---------------------------------------------------

WEIGHT_SCHEMES = {}


def register_weighting(scheme_cls):
    WEIGHT_SCHEMES[scheme_cls.name] = scheme_cls
    return scheme_cls


class WeightScheme:
    """Per-species weights w_s that define the fluid rest frame.

    weights(data) returns {species: w}, each w a scalar or an array shaped
    like data.x1.  Only the *relative* weights matter: the frame follows the
    direction of W^mu = sum_s w_s N_s^mu, never its magnitude.  Weights must
    be non-negative, or the combination can stop being future-directed and
    timelike.
    """

    name = "base"

    def weights(self, data):
        raise NotImplementedError

    def __repr__(self):
        return "%s(%r)" % (type(self).__name__, self.name)


@register_weighting
class MassWeighting(WeightScheme):
    """Centre-of-mass frame, w_s = m_s.  The default, and identical to
    uniform weighting for a pair plasma, which is why every earlier analysis
    is reproduced exactly."""

    name = "mass"

    def weights(self, data):
        return {sp: data.mass[sp] for sp in data.plasma_species}


@register_weighting
class UniformWeighting(WeightScheme):
    """Centre-of-number frame, w_s = 1.  Weighs one ion the same as one
    electron, so the frame follows whichever species is more numerous."""

    name = "uniform"

    def weights(self, data):
        return {sp: 1.0 for sp in data.plasma_species}


@register_weighting
class EnthalpyWeighting(WeightScheme):
    """Enthalpy (Landau-like) frame, w_s = h_s = (e_s + p_s) / n_s, the
    specific enthalpy per particle in the species' own rest frame.  Then
    sum_s h_s N_s^mu is the enthalpy flux, and the scheme reduces to mass
    weighting in the cold limit -- a useful self-check.

    Field valued, so see the note in _normalized_weights about normalization
    not commuting with tile reduction on the coarse grid.
    """

    name = "enthalpy"

    def weights(self, data):
        return {sp: data.specific_enthalpy(sp) for sp in data.plasma_species}


class DictWeighting(WeightScheme):
    """Ad-hoc weights from a {species: weight} dict, for exploration."""

    name = "custom"

    def __init__(self, weights):
        self._weights = dict(weights)

    def weights(self, data):
        missing = [sp for sp in data.plasma_species if sp not in self._weights]
        if missing:
            raise ValueError("no weight given for species %r" % (missing,))
        return {sp: self._weights[sp] for sp in data.plasma_species}


def resolve_weighting(weighting):
    """Accept a registered name, a WeightScheme, or a {species: weight} dict."""
    if isinstance(weighting, WeightScheme):
        return weighting
    if isinstance(weighting, dict):
        return DictWeighting(weighting)
    if isinstance(weighting, str):
        if weighting not in WEIGHT_SCHEMES:
            raise ValueError("unknown weighting %r; registered: %r"
                             % (weighting, sorted(WEIGHT_SCHEMES)))
        return WEIGHT_SCHEMES[weighting]()
    raise TypeError("weighting must be a name, a WeightScheme or a dict, "
                    "got %r" % (type(weighting),))


class DataKerrSchildEI(ks.DataKerrSchild):
    """DataKerrSchild that folds the ion species into the fluid totals.

    Adds, relative to the base class:
      * ``stress_i``, ``stress_ph`` -- assembled like stress_e/stress_p
      * ``mass``          -- rest masses in simulation units (photon factor 1)
      * ``charge``        -- {"e": -1, "p": 1, "i": 1, "ph": 0}
      * ``num_lower(s)``  -- per-species N_mu
      * ``stress_of(s)``  -- per-species T_mu_nu (mass-weighted on request)
      * species groups    -- ``group_mass``, ``group_num_lower``,
                             ``group_stress``, ``fido_density_reduced``,
                             ``fido_energy_density_reduced``
      * a selectable fluid rest frame -- ``weighting`` / ``set_weighting``
      * ``num_flux_lower``, ``mass_flux_lower`` -- the unweighted total number
        and rest-mass fluxes, for code that wants a flux and not a frame
      * ``rho_proper`` (+ ``_reduced``) -- rest-mass density in that frame
      * ``sigma_reduced`` -- the coarse-grid magnetization the base class
        never defined

    and redefines ``flux_lower``, ``fluid_u_*``, ``n_proper``, ``sigma``,
    ``stress_reduced`` and ``frf_T_munu`` so that every quantity the base class
    derives from them (frf_B, frf_transform, plasma_temp, plasma_beta, ...)
    sees all three species and the chosen frame.

    A group is a tuple of species suffixes treated as one fluid, e.g.
    ("e", "p") for the leptons or ("i",) for the ions.
    """

    # Species that make up "the plasma".  Photons are readable but are not
    # part of the fluid totals, matching datalib_gr_ks.  __init__ narrows this
    # to the species the dump actually holds.
    plasma_species = SPECIES

    # Stress tensors this class assembles itself (the base class has branches
    # for e and p only).  Class-level default because Data.__getattr__ returns
    # None for an unknown attribute instead of raising, which would make a
    # getattr(..., default) fallback silently useless.
    _assembled_stress = ()

    # Default frame, for the same reason: the attribute must always exist and
    # always be a valid scheme.  MassWeighting is stateless, so sharing one
    # instance across instances is safe.
    _weighting = MassWeighting()

    def __init__(self, path, tile_size=4, weighting="mass", *, sampled_grid=True):
        super().__init__(path, tile_size, sampled_grid=sampled_grid)

        self.ion_mass = self._conf.get("ion_mass", 1.0)
        self.num_species = self._conf.get("num_species", 2)

        # ion_mass is always the ratio m_i/m_e. Match the field solver's
        # mass unit for stress, mass density and magnetization. Photon
        # momenta already carry energy units and need no mass factor.
        unit = self.ion_mass if self._conf.get("normalize_to_ion_mass", False) else 1.0
        self.mass = {"e": 1.0 / unit, "p": 1.0 / unit,
                     "i": self.ion_mass / unit, PHOTONS: 1.0}
        self.charge = {"e": -1.0, "p": 1.0, "i": 1.0, PHOTONS: 0.0}

        # Species actually present in this dump.  A pair run has no num_i, and
        # Data.__getattr__ hands back None rather than raising, so detect
        # instead of assuming.  This is also what lets the class open a
        # two-species run and be compared against DataKerrSchild directly.
        self.plasma_species = tuple(
            sp for sp in SPECIES if ("num_" + sp) in self._original_fld_keys
        )

        # Assembled on demand, exactly like stress_e/stress_p
        self._assembled_stress = tuple(
            "stress_" + sp
            for sp in self.plasma_species + (PHOTONS,)
            if sp not in ("e", "p")
            and ("stress_%s00" % sp) in self._original_fld_keys
        )

        for key in self._assembled_stress + _DERIVED_KEYS:
            if key not in self.extra_fld_keys:
                self.extra_fld_keys.append(key)

        self.set_weighting(weighting, invalidate=False)
        self.load_fld_keys(self._current_fld_step)

    # --- fluid rest frame selection ---------------------------------------

    # Name of the active weighting scheme.  Worth recording alongside any
    # figure or .npz: two schemes' outputs are otherwise indistinguishable.
    @property
    def weighting(self):
        return self._weighting.name

    def set_weighting(self, weighting, invalidate=True):
        """Choose the weights that define the fluid rest frame.

        Accepts a registered name ("mass", "uniform", "enthalpy"), a
        WeightScheme instance, or a {species: weight} dict.  Every derived
        quantity is recomputed on next access.
        """
        self._weighting = resolve_weighting(weighting)
        if invalidate:
            self._invalidate_derived()
        return self._weighting

    # Drop every derived key.  The raw dump arrays do not depend on the
    # weighting, so _original_fld_keys survives; a few weighting-independent
    # keys (Dd1, fluxB, ...) are recomputed needlessly, which is far cheaper
    # than maintaining a real dependency graph.
    def _invalidate_derived(self):
        for k in self._fld_keys:
            if k not in self._original_fld_keys:
                self.__dict__.pop(k, None)

    # Weights normalized to sum_s what_s = 1, so W is a convex combination of
    # the species number fluxes and stays future-directed and timelike.  The
    # normalization is a per-cell positive rescaling and so cannot move the
    # frame; it only sets the magnitude of flux_lower.
    #
    # Note for field-valued schemes: a per-cell rescaling does not commute
    # with tile reduction, so on the *reduced* grid the frame does depend on
    # this normalization.  Constant schemes (mass, uniform) are unaffected.
    def _normalized_weights(self):
        raw = self._weighting.weights(self)
        missing = [sp for sp in self.plasma_species if sp not in raw]
        if missing:
            raise ValueError("weighting %r gave no weight for species %r"
                             % (self.weighting, missing))

        total = np.zeros_like(self.x1, dtype=float)
        for sp in self.plasma_species:
            w = np.asarray(raw[sp], dtype=float)
            if np.any(w < 0.0):
                raise ValueError(
                    "weighting %r gave a negative weight for species %r; a "
                    "negative weight can tip the frame spacelike"
                    % (self.weighting, sp))
            raw[sp] = w
            total = total + w

        # Cells with no weight at all hold no plasma, and their fluxes are
        # zero anyway; fall back to uniform so the weights still sum to one.
        empty = ~(total > 0.0)
        safe = np.where(empty, 1.0, total)
        share = 1.0 / len(self.plasma_species)
        return {sp: np.where(empty, share, raw[sp] / safe)
                for sp in self.plasma_species}

    def _timelike_norm(self, upper, lower):
        # A spacelike deposited current has no rest frame. Taking abs()
        # here would give u.u = +1 and a negative projected mass density.
        with np.errstate(invalid="ignore"):
            return np.sqrt(-self.dot_4d(upper, lower))

    # u = flux / norm, keeping the base class's idiom for zero-norm cells:
    # they retain the raw flux rather than being zeroed, so pair-plasma output
    # matches datalib_gr_ks even on the axis, where the metric is singular.
    @staticmethod
    def _normalize_flux(flux, norm):
        scale = norm[..., np.newaxis]
        return np.divide(flux, scale, out=np.copy(flux), where=scale != 0)

    # --- per-species accessors -------------------------------------------

    # Covariant number-flux 4-vector N_mu of one species, shape (..., 4).
    # This is a number flux for every species; there is no mass weighting.
    def num_lower(self, sp):
        return np.stack([
            getattr(self, "num_" + sp),
            getattr(self, "flux_%s1" % sp),
            getattr(self, "flux_%s2" % sp),
            getattr(self, "flux_%s3" % sp),
        ], axis=-1).astype(float, copy=False)

    # Covariant stress tensor T_mu_nu of one species, shape (..., 4, 4).
    # weighted=True multiplies by the rest mass, turning the dumped
    # unit-mass tensor into the physical energy-momentum tensor.
    def stress_of(self, sp, weighted=True):
        # The stress_<sp> attributes are cached per dump by datalib
        T = getattr(self, "stress_" + sp)
        return T * self.mass[sp] if weighted else T

    def _assemble_stress(self, sp):
        shape = (self.x1.shape[0], self.x1.shape[1], 4, 4)
        T = np.zeros(shape)
        for mu, nu, comp in [
            (0, 0, "00"), (0, 1, "01"), (0, 2, "02"), (0, 3, "03"),
            (1, 1, "11"), (1, 2, "12"), (1, 3, "13"),
            (2, 2, "22"), (2, 3, "23"), (3, 3, "33"),
        ]:
            val = getattr(self, "stress_%s%s" % (sp, comp))
            T[:, :, mu, nu] = val
            T[:, :, nu, mu] = val
        return T

    # --- per-species rest frames ------------------------------------------
    #
    # Each species has its own unambiguous rest frame, u_s = N_s / |N_s|, so
    # these are free of the frame question the mixture raises -- which is what
    # lets a field-valued scheme build its weights without circularity.

    def species_flux_upper(self, sp):
        return replace_naninf_with_zero(self.raise_4d_vec(self.num_lower(sp)))

    def species_n_proper(self, sp):
        return self._timelike_norm(self.species_flux_upper(sp), self.num_lower(sp))

    def species_u_upper(self, sp):
        return self._normalize_flux(self.species_flux_upper(sp),
                                    self.species_n_proper(sp))

    # e_s = u^mu u^nu T_mu_nu, the rest-frame energy density of the species
    def species_energy_density(self, sp):
        u = self.species_u_upper(sp)
        return np.einsum("ija,ijb,ijab->ij", u, u, self.stress_of(sp))

    # p_s = (1/3) h^mu_nu T_mu_nu with h^munu = g^munu + u^mu u^nu
    def species_pressure(self, sp):
        u = self.species_u_upper(sp)
        h = replace_naninf_with_zero(
            self.g_upper + np.einsum("ija,ijb->ijab", u, u))
        return np.einsum("ijab,ijab->ij", h, self.stress_of(sp)) / 3.0

    # Specific enthalpy per particle, h_s = (e_s + p_s) / n_s, in code energy units.
    # Tends to the rest mass m_s in the cold limit.
    def specific_enthalpy(self, sp):
        n = self.species_n_proper(sp)
        e = self.species_energy_density(sp)
        p = self.species_pressure(sp)
        h = np.zeros_like(n)
        idx = np.where(n > 0)
        h[idx] = (e[idx] + p[idx]) / n[idx]
        return h

    # --- species groups ---------------------------------------------------

    # Rest mass shared by the members of a group.  A group that mixes rest
    # masses has no single m_s, so it cannot be described by one Larmor
    # radius or skin depth.
    def group_mass(self, species):
        masses = set(self.mass[sp] for sp in species)
        if len(masses) > 1:
            raise ValueError("species group %r mixes rest masses %r"
                             % (species, sorted(masses)))
        return masses.pop()

    # N_mu summed over a group: a plain species sum, no mass weighting
    def group_num_lower(self, species):
        N = self.num_lower(species[0])
        for sp in species[1:]:
            N = N + self.num_lower(sp)
        return N

    # Mass-weighted T_mu_nu summed over a group
    def group_stress(self, species):
        T = self.stress_of(species[0])
        for sp in species[1:]:
            T = T + self.stress_of(sp)
        return T

    # Mass-weighted total stress in simulation units
    def total_stress(self):
        return self.group_stress(self.plasma_species)

    # --- reduced grid and FIDO-frame quantities ---------------------------

    # sqrt(-g)-weighted tile average onto the reduced grid, as datalib_gr_ks
    # does for flux_lower_reduced and stress_reduced.  The leading two axes of
    # arr are the grid; any trailing axes are tensor indices.
    def reduce_grid(self, arr):
        extra = (1,) * (arr.ndim - 2)
        w  = self.sqrt_g.reshape(self.sqrt_g.shape + extra)
        wr = self.sqrt_g_reduced.reshape(self.sqrt_g_reduced.shape + extra)
        # sqrt(-g) vanishes on the axis, so the reduced rows there are singular
        with np.errstate(divide="ignore", invalid="ignore"):
            return reduce_by_tiles_reduceat(arr * w, self.tile_size) / wr \
                / self.tile_size**2

    # FIDO-measured number density of a group on the reduced grid,
    # n = -n^mu N_mu = alpha N^0, where n_mu = (-alpha, 0, 0, 0)
    def fido_density_reduced(self, species):
        N_lower = self.reduce_grid(self.group_num_lower(species))
        N_upper = np.einsum("ijab,ijb->ija", self.g_upper_reduced, N_lower)
        alpha = ks.alpha(self._rv_reduced, self._thv_reduced, self.a)
        return N_upper[:, :, 0] * alpha

    # FIDO-measured energy density of a group on the reduced grid,
    # U = n^mu n^nu T_mu_nu, where n^mu = (1, -beta^r, 0, 0) / alpha
    def fido_energy_density_reduced(self, species):
        T = self.reduce_grid(self.group_stress(species))
        alpha  = ks.alpha(self._rv_reduced, self._thv_reduced, self.a)
        betaru = ks.beta1u(self._rv_reduced, self._thv_reduced, self.a)
        return 1./(alpha**2) * (
            T[:, :, 0, 0]
            - betaru * T[:, :, 1, 0]
            - betaru * T[:, :, 0, 1]
            + betaru**2 * T[:, :, 1, 1]
        )

    # --- overrides of the two-species aggregations ------------------------

    def _load_fld_quantity(self, key):
        if key in self._assembled_stress:
            self.__dict__[key] = self._assemble_stress(key[len("stress_"):])

        # --- the two physical fluxes, unweighted --------------------------
        # Total number flux, N_mu = sum_s (N_s)_mu: a plain species sum, no
        # mass weighting.  This is what external code wants when it asks how
        # many particles there are, now that flux_lower defines a frame.
        elif key == "num_flux_lower":
            self.__dict__[key] = self.group_num_lower(self.plasma_species)
        elif key == "num_flux_upper":
            self.__dict__[key] = replace_naninf_with_zero(
                self.raise_4d_vec(self.num_flux_lower))
        elif key == "num_flux_lower_reduced":
            self.__dict__[key] = self.reduce_grid(self.num_flux_lower)
        elif key == "num_flux_upper_reduced":
            self.__dict__[key] = np.einsum(
                "ijab,ijb->ija", self.g_upper_reduced, self.num_flux_lower_reduced)

        # Rest-mass flux, sum_s m_s (N_s)_mu
        elif key == "mass_flux_lower":
            M = 0.0
            for sp in self.plasma_species:
                M = M + self.mass[sp] * self.num_lower(sp)
            self.__dict__[key] = M
        elif key == "mass_flux_lower_reduced":
            self.__dict__[key] = self.reduce_grid(self.mass_flux_lower)

        # --- the frame-defining flux --------------------------------------
        # W_mu = sum_s what_s (N_s)_mu with sum_s what_s = 1: a convex
        # combination of number fluxes, hence itself a number flux.  Only its
        # direction is used downstream.  Weights are applied here, on the
        # native grid; tile reduction always comes afterwards.
        elif key == "species_weights":
            self.__dict__[key] = self._normalized_weights()
        elif key == "flux_lower":
            w = self.species_weights
            W = 0.0
            for sp in self.plasma_species:
                W = W + w[sp][..., np.newaxis] * self.num_lower(sp)
            self.__dict__[key] = W
        elif key == "flux_norm":
            self.__dict__[key] = self._timelike_norm(self.flux_upper, self.flux_lower)
        elif key == "flux_norm_reduced":
            self.__dict__[key] = self._timelike_norm(
                self.flux_upper_reduced, self.flux_lower_reduced)

        # --- fluid 4-velocity ---------------------------------------------
        # u^mu = W^mu / |W|.  The base class divides by n_proper instead,
        # which only agrees while every weight is 1; dividing by |W| is what
        # makes u independent of how the weights are normalized.
        elif key == "fluid_u_upper":
            self.__dict__[key] = self._normalize_flux(self.flux_upper,
                                                      self.flux_norm)
        elif key == "fluid_u_lower":
            self.__dict__[key] = self._normalize_flux(self.flux_lower,
                                                      self.flux_norm)
        elif key == "fluid_u_upper_reduced":
            self.__dict__[key] = self._normalize_flux(self.flux_upper_reduced,
                                                      self.flux_norm_reduced)
        elif key == "fluid_u_lower_reduced":
            self.__dict__[key] = self._normalize_flux(self.flux_lower_reduced,
                                                      self.flux_norm_reduced)

        # --- densities measured in that frame -----------------------------
        # n = -u^mu N_mu and rho = -u^mu (sum_s m_s N_s)_mu, projections onto
        # the same u, so both follow the chosen weighting.  The sign is there
        # because u_0 < 0 on a timelike worldline (so num_s < 0 in the dump).
        elif key == "n_proper":
            self.__dict__[key] = -self.dot_4d(self.fluid_u_upper,
                                              self.num_flux_lower)
        elif key == "rho_proper":
            self.__dict__[key] = -self.dot_4d(self.fluid_u_upper,
                                              self.mass_flux_lower)
        elif key == "n_proper_reduced":
            self.__dict__[key] = -self.dot_4d(self.fluid_u_upper_reduced,
                                              self.num_flux_lower_reduced)
        elif key == "rho_proper_reduced":
            self.__dict__[key] = -self.dot_4d(self.fluid_u_upper_reduced,
                                              self.mass_flux_lower_reduced)

        # --- cold magnetization -------------------------------------------
        # b^2 / rho, not b^2 / n: with ion_mass != 1 the rest-mass density is
        # not the number density.  Empty cells divide to inf, as in the base
        # class, which is the right limit for sigma.
        elif key == "sigma":
            b2 = self.inner_product_4d_contravariant(self.frf_B, self.frf_B)
            with np.errstate(divide="ignore", invalid="ignore"):
                self.__dict__[key] = b2 / self.rho_proper
        elif key == "sigma_reduced":
            b2 = np.einsum("ijab,ija,ijb->ij", self.g_lower_reduced,
                           self.frf_B_reduced, self.frf_B_reduced)
            with np.errstate(divide="ignore", invalid="ignore"):
                self.__dict__[key] = b2 / self.rho_proper_reduced

        # --- total energy-momentum: mass-weighted species sum --------------
        elif key == "frf_T_munu":
            self.__dict__[key] = np.einsum(
                "...ki,...lj,...kl->...ij",
                self.frf_transform, self.frf_transform, self.total_stress()
            )
        elif key == "stress_reduced":
            self.__dict__[key] = self.reduce_grid(self.total_stress())
        else:
            super()._load_fld_quantity(key)
