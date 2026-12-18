"""(#498) Ozone by latitude for the radiation (`-DO3LAT`): the AFGL standard atmospheres' ozone (Anderson et al. 1986; cache/afgl: tropical,
US standard, subarctic winter) on the longwave tables' pressures, written to src/insilica/data/o3_afgl.npz. The model blends them by
latitude (radiation.o3_by_lat): the tropical profile to 15 degrees, US standard at 45, subarctic winter from 70."""
import numpy as np
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); import afgl
ROOT = Path(__file__).resolve().parents[1]
t = np.load(ROOT / 'src' / 'insilica' / 'data' / 'lw_ktables.npz')
P = t['P']
out = {}
for name in ('tropical', 'us_standard', 'subarctic_winter'):
    pr = afgl.profile(name)
    out[name] = np.interp(np.log(P), np.log(pr['p']), pr['vmr']['O3']).astype(np.float32)
np.savez_compressed(ROOT / 'src' / 'insilica' / 'data' / 'o3_afgl.npz', P=P, **out)
# the columns (Dobson units) as a check: 2.687e20 molecules/m^2 per DU
for name in out:
    pr = afgl.profile(name); p = pr['p']; x = pr['vmr']['O3']
    du = np.sum(0.5 * (x[1:] + x[:-1]) * np.diff(p)) / 9.80665 / 28.9647e-3 * 6.02214076e23 / 2.687e20
    print(name, f'{du:.0f} DU', 'the US standard table equal to the model\'s' if name == 'us_standard' and np.allclose(out[name], t['o3']) else '')
