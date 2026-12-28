"""(V2-7c, #580) MACv2's aerosol climatology (Kinne 2019, Tellus B 71, 1623639; reference year 2005) on the model's radiation bands:
the fine and coarse modes' optical depth, scattering and asymmetry by month, the coarse mode's longwave absorption (the source gives the
infrared's aerosol as the coarse mode's), and each mode's vertical profile, cumulative over 20 heights above sea level (ECHAM's). Read from
cache/macv2/ (ftp://ftp-projects.mpimet.mpg.de/aerocom/climatology/MACv2_2018/for_ICON/: spec_2005/aeropt_kinne_sw_b14_coa.nc, _fin_2005.nc,
aeropt_kinne_lw_b16_coa.nc; altitude/aeropt_fin_alt_km20.nc, aeropt_coa_alt_km20.nc), averaged to 2 degrees, written beside them
(the source states no licence, so its data stays out of the repository). Run: python tools/make_aerosol.py"""
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ncclassic
from make_mars_dust import LW_BANDS, SW_BANDS, planck

DIR = Path(os.environ.get('INSILICA_CACHE', Path(__file__).resolve().parent.parent / 'cache')) / 'macv2'
SW_NM = np.array([230, 300, 400, 550, 700, 1000, 1270, 1460, 1780, 2050, 2320, 2790, 3470, 8000.])
LW_NM = np.array([3600, 4000, 4200, 4600, 5200, 6150, 7000, 7850, 8850, 9750, 11200, 13200, 15100, 18000, 30000, 90000.])


def coarsen(x):
    """1 to 2 degrees, latitude rising."""
    x = x[..., ::-1, :]
    return x.reshape(x.shape[:-2] + (90, 2, 180, 2)).mean((-3, -1))


def weights(nm, edges, T):
    """Bands x wavelengths: linear interpolation in log wavelength, Planck-weighted at T over each band."""
    W = np.zeros((len(edges), len(nm)))
    for b, (lo, hi) in enumerate(edges):
        nu = np.linspace(lo, hi, 401)[:-1] + (hi - lo) / 800
        w = planck(nu, T)
        y = np.clip(np.interp(np.log(1e7 / nu), np.log(nm), np.arange(len(nm))), 0, len(nm) - 1 - 1e-9)
        j = y.astype(int)
        np.add.at(W[b], j, w * (1 - (y - j)))
        np.add.at(W[b], j + 1, w * (y - j))
        W[b] /= W[b].sum()
    return W


def mode(name):
    v = ncclassic.read(DIR / name)[2]
    a, s, g = (v[k].data().astype(np.float64) for k in ('aod', 'ssa', 'asy'))
    return a, a * s, a * s * g                                      # additive: extinction, scattering, scattering x asymmetry


def main():
    ws = weights(SW_NM, SW_BANDS, 5778.0)
    wl = weights(LW_NM, list(zip(LW_BANDS[:-1], LW_BANDS[1:])), 280.0)
    out = {}
    a550 = {}
    for m, f in (('f', 'aeropt_kinne_sw_b14_fin_2005.nc'), ('c', 'aeropt_kinne_sw_b14_coa.nc')):
        x = mode(f)
        a550[m] = x[0][3], x[1][3]
        out[f'sw_{m}'] = np.stack([np.tensordot(ws, coarsen(y), 1) for y in x], 1).astype(np.float32)      # band, (ext, sca, sca g), month, lat, lon
    a, s, _ = mode('aeropt_kinne_lw_b16_coa.nc')
    out['lw_c'] = np.tensordot(wl, coarsen(a - s), 1).astype(np.float32)
    for m, f, k in (('f', 'aeropt_fin_alt_km20.nc', 'zkm_aer_fine_mo'), ('c', 'aeropt_coa_alt_km20.nc', 'zkm_aer_coarse_mo')):
        v = ncclassic.read(DIR / f)[2]
        y = coarsen(v[k].data().astype(np.float64))                 # month, height, lat, lon
        c = np.cumsum(y, 1)
        out[f'cum_{m}'] = (c / np.maximum(c[:, -1:], 1e-9)).astype(np.float32)
    lat = np.arange(-89, 90, 2.0)
    np.savez(DIR / 'aerosol_bands.npz', lat=lat, lon=np.arange(-179, 180, 2.0), ztop=v['ztop'].data().astype(float),
             day=np.array([14, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349.]), **out)
    w = np.cos(np.radians(v['lat'].data()))[:, None] * np.ones(360)
    av = lambda x: float((x.mean(0) * w).sum() / w.sum())
    print('global mean at 550 nm: fine %.4f, coarse %.4f; absorbing %.4f' % (av(a550['f'][0]), av(a550['c'][0]), av(a550['f'][0] - a550['f'][1] + a550['c'][0] - a550['c'][1])))


if __name__ == '__main__':
    main()
