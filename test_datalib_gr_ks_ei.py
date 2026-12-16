"""Regression tests for the three-species Kerr-Schild moment reader."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import toml

from datalib_gr_ks import DataKerrSchild
from datalib_gr_ks_ei import DataKerrSchildEI


class TestKerrSchildEI(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.conf = dict(N=[16, 16], guard=[2, 2], downsample=2, lower=[1., .1],
                         size=[1., 2.8], bh_spin=.9, num_species=3, ion_mass=8.)
        ones = np.ones((8, 8), dtype=np.float32)
        with h5py.File(self.path / 'grid.h5', 'w') as f:
            f['x1'] = ones
            f['x2'] = ones
        with h5py.File(self.path / 'fld.00000.h5', 'w') as f:
            for sp, n in zip('epi', (3., 1., 2.)):
                f['num_' + sp] = -n * ones
                for k in range(1, 4):
                    f[f'flux_{sp}{k}'] = 0 * ones
                for i in range(4):
                    for j in range(i, 4):
                        f[f'stress_{sp}{i}{j}'] = n * (i == j) * ones
            for k in range(1, 4):
                f[f'B{k}'] = (k == 2) * ones
                f[f'E{k}'] = 0 * ones

    def read(self, **kwargs):
        (self.path / 'config.toml').write_text(toml.dumps(self.conf))
        return DataKerrSchildEI(self.path, tile_size=2, **kwargs)

    def test_mass_units(self):
        electron = self.read(sampled_grid=True)
        self.conf['normalize_to_ion_mass'] = True
        ion = self.read(sampled_grid=True)
        self.assertEqual(electron.mass['i'], 8.)
        self.assertEqual(ion.mass['i'], 1.)
        self.assertEqual(ion.mass['p'], .125)
        np.testing.assert_allclose(ion.total_stress()[..., 0, 0], 2.5)
        np.testing.assert_allclose(ion.mass_flux_lower[..., 0], -2.5)
        np.testing.assert_allclose(ion.num_flux_lower[..., 0], -6.)
        for suffix in ('', '_reduced'):
            for key, factor in [('rho_proper', 1/8), ('sigma', 8),
                                ('n_proper', 1), ('num_flux_upper', 1),
                                ('fluid_u_upper', 1), ('frf_T_munu', 1/8)]:
                np.testing.assert_allclose(getattr(ion, key + suffix),
                                           factor * getattr(electron, key + suffix))

    def test_spacelike_flux_has_no_rest_frame(self):
        with h5py.File(self.path / 'fld.00000.h5', 'a') as f:
            f['flux_i2'][3, 4] = 1000.
        d = self.read(sampled_grid=True)
        self.assertTrue(np.isnan(d.species_n_proper('i')[3, 4]))
        self.assertTrue(np.isnan(d.rho_proper[3, 4]))
        self.assertTrue(np.isnan(d.sigma[3, 4]))
        self.assertTrue(np.isfinite(d.rho_proper[3, 5]))

    def test_pair_dump(self):
        self.conf['num_species'] = 2
        del self.conf['ion_mass']
        with h5py.File(self.path / 'fld.00000.h5', 'a') as f:
            for key in list(f):
                if key.startswith(('num_i', 'flux_i', 'stress_i')):
                    del f[key]
        pair = self.read(sampled_grid=True)
        self.assertEqual(pair.plasma_species, ('e', 'p'))
        np.testing.assert_allclose(pair.total_stress(), pair.stress_e + pair.stress_p)
        np.testing.assert_allclose(pair.rho_proper, pair.n_proper)
        np.testing.assert_allclose(pair.num_flux_upper_reduced, 2 * pair.flux_upper_reduced)

    def test_grid_defaults_and_legacy_opt_out(self):
        (self.path / 'config.toml').write_text(toml.dumps(self.conf))
        for reader in (DataKerrSchild, DataKerrSchildEI):
            with self.subTest(reader=reader.__name__):
                sampled = reader(self.path, tile_size=2)
                offsets = (2*np.arange(8) + .5)/16
                np.testing.assert_allclose(np.log(sampled._r), 1. + offsets)
                np.testing.assert_allclose(sampled._theta, .1 + offsets*2.8)
                centers = offsets.reshape(-1, 2).mean(1)
                np.testing.assert_allclose(np.log(sampled._rs_reduced), 1. + centers)
                np.testing.assert_allclose(sampled._ths_reduced, .1 + centers*2.8)
                legacy = reader(self.path, tile_size=2, sampled_grid=False)
                np.testing.assert_allclose(legacy._theta, np.linspace(.1, 2.9, 8))
                np.testing.assert_allclose(np.log(legacy._rs_reduced), np.linspace(1., 2., 4))

    def test_inverse(self):
        sampled = self.read()
        np.testing.assert_allclose(sampled.frf_transform_inv[3, 4] @ sampled.frf_transform[3, 4],
                                   np.eye(4), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
