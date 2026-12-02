"""(#370; tools/bomex.py's out_tr.npz) the deep plume's ascent in BOMEX's columns, from bxtr's trace: where it stops (mass-weighted by its closure mass mc), and the
mean profile (over the cells whose plume stops in each layer) of its virtual theta against the environment's at each layer's top. Args: tr.npz"""
import sys, numpy as np
d = np.load(sys.argv[1]); hrs = list(d['hr']); G = 9.80665; VF = 0.608
for i, hr in enumerate(hrs):
    th, q, h = d[f'th_{i}'], d[f'q_{i}'], d[f'h_{i}']
    L = th.shape[0]; kd, mc, ptd, tp, qp, Mp, A = (d[f'{k}_{i}'] for k in ('kd', 'mc', 'ptd', 'tp', 'qp', 'Mp', 'A'))
    pb = np.cumsum(h, 0) * G; pt = pb - h * G; pm = pt + h * G / 2
    on = mc > 0
    print(f'===== hour {hr}: plumes in {on.sum()} of {len(mc)} cells, mean mc {mc.mean() * 1e3:.3f} g/m2/step, mean A {A[on].mean() if on.any() else 0:.2f}')
    # where they stop: mass share by layer, and the stop pressure below the plume's start (the bottom layer's top)
    tot = mc.sum()
    print('  stop layer: ' + '  '.join(f'{k}:{mc[kd == k].sum() / tot:.2f}' for k in range(L) if mc[kd == k].sum() > 0.005 * tot))
    dps = (pt[L - 1] - ptd)[on]
    print(f'  stop height above the root layer top, mc-weighted: {np.average(dps, weights=mc[on]) / 100:.0f} hPa; quartiles '
          + ' '.join(f'{np.percentile(dps, p_) / 100:.0f}' for p_ in (25, 50, 75)))
    # the mean column of the cells with plumes: env layer mean theta_v, edge (mean of adjacent layers) theta_v, plume theta_v at each top
    w = mc / mc.sum() if tot > 0 else np.ones_like(mc) / len(mc)
    print('   layer   p_top    th_env  q_env  RH_env | edge thv  plume thv  B(K)   plume q  Mp   (cells reaching)')
    for k in range(L - 1, 2, -1):
        T = th[k] * (pm[k] / 1e5) ** 0.2857; es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)); rh = q[k] / (0.622 * es / (pm[k] - 0.378 * es))
        edge = 0.5 * (th[k] * (1 + VF * q[k]) + th[k - 1] * (1 + VF * q[k - 1]))
        rch = tp[k] > 0
        wr = w * rch; s = wr.sum()
        pv = (tp[k] * (1 + VF * qp[k]) @ wr) / s if s > 0 else np.nan
        ev = (edge @ wr) / s if s > 0 else np.nan
        print(f'   {k:3d} {pt[k] @ w / 100:7.0f}  {th[k] @ w:8.2f} {q[k] @ w * 1e3:6.2f} {rh @ w:6.2f}  | {edge @ w:8.2f}  {pv:8.2f}  {pv - ev:+6.2f}  {(qp[k] @ wr) / max(s, 1e-30) * 1e3:6.2f} {(Mp[k] @ wr) / max(s, 1e-30):5.2f}  ({rch.sum()})')
