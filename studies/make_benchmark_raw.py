import sys, os
import numpy as np

NP     = 4096
SW     = 5000.0
DW_MS  = 1000.0 / SW
T_HOLD = 50.0
T0     = 200.0
RAMP   = 20.0
T2STAR = 50.0
NSEED  = 5

NOECC = "P88064.7_c17_zf_noecc_12_20_pro.sdf"
ECC   = "P88064.7_c17_zf_ecc_12_20_pro.sdf"

def load(path):
    a = np.fromfile(path, dtype="<f4")
    c = a[0::2] + 1j * a[1::2]
    assert c.size == 81 * NP, "expected %d complex points, got %d" % (81*NP, c.size)
    return c.reshape(81, NP)

def write_raw(path, fid, ident):
    with open(path, "w") as f:
        f.write(" $NMID\n")
        f.write(" ID='%s'\n" % ident)
        f.write(" FMTDAT='(2E30.5)'\n")
        f.write(" VOLUME=     4.500000\n")
        f.write(" TRAMP=            1\n")
        f.write(" $END\n")
        for v in fid:
            f.write("    %20.5f         %20.5f\n" % (v.real, v.imag))

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(out, exist_ok=True)

    d_no = load(os.path.join(src, NOECC))
    d_ec = load(os.path.join(src, ECC))
    t = np.arange(NP) * DW_MS

    u = d_ec / d_no
    assert abs(np.abs(u).max() - 1) < 1e-5, "u is not unit modulus"
    phi = np.unwrap(np.angle(u), axis=-1)
    ih = int(round(T_HOLD / DW_MS))
    phi_hold = phi.copy()
    phi_hold[:, ih:] = phi[:, ih - 1][:, None]
    base_vox = d_no * np.exp(1j * phi_hold)

    ramp = np.clip((t - T0) / RAMP, 0.0, 1.0)
    keep = 1.0 - ramp

    cond = {}
    cond["base"]  = base_vox.sum(axis=0)
    cond["trunc"] = (base_vox * keep[None, :]).sum(axis=0)
    cond["apod"]  = base_vox.sum(axis=0) * np.exp(-t / T2STAR)
    for s in range(NSEED):
        rng = np.random.default_rng(1000 + s)
        th = rng.uniform(0, 2 * np.pi, 81)[:, None]
        cond["rand_s%d" % s] = (base_vox * np.exp(1j * th * ramp[None, :])).sum(axis=0)

    scale = 1e5 / np.abs(cond["base"]).max()
    tail = t > 400
    print("%-12s %14s %12s" % ("condition", "|FID(0)|", "rms tail"))
    for name, fid in cond.items():
        fid = fid * scale
        write_raw(os.path.join(out, "bench_%s.RAW" % name), fid, "bench_%s" % name)
        print("%-12s %14.1f %12.2f" % (name, abs(fid[0]),
              np.sqrt((np.abs(fid[tail])**2).mean())))
    print("\nT_HOLD=%g T0=%g RAMP=%g scale=%.4g" % (T_HOLD, T0, RAMP, scale))
    print("wrote %d files to %s" % (len(cond), out))

main()
