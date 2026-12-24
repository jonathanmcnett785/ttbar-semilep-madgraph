import sys, itertools
import numpy as np
import awkward as ak
import uproot
import matplotlib.pyplot as plt

# usage: python analyze_semilep.py FILE.root XSEC_PB [LUMI_FB]
FILE = sys.argv[1]
XSEC = float(sys.argv[2])                      # cross section in pb, from the MG5 run
LUMI = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0   # fb^-1

t = uproot.open(FILE)["Delphes"]
N = t.num_entries
w = XSEC * LUMI * 1000.0 / N                   # pb * fb^-1 -> events per MC event

jpt, jeta, jphi, jm, jb = (t[f"Jet.{b}"].array() for b in ("PT", "Eta", "Phi", "Mass", "BTag"))
ept, eeta, ephi = (t[f"Electron.{b}"].array() for b in ("PT", "Eta", "Phi"))
mpt, meta, mphi = (t[f"Muon.{b}"].array() for b in ("PT", "Eta", "Phi"))
met  = ak.to_numpy(ak.flatten(t["MissingET.MET"].array()))
mphi_ = ak.to_numpy(ak.flatten(t["MissingET.Phi"].array()))

# --- selection -----------------------------------------------------------
good_e = ept > 25; good_m = mpt > 25
n_lep  = ak.sum(good_e, axis=1) + ak.sum(good_m, axis=1)
good_j = jpt > 25
n_jet  = ak.sum(good_j, axis=1)
n_b    = ak.sum(good_j & (jb > 0), axis=1)

cuts = [
    ("All events",           np.ones(N, bool)),
    ("Exactly 1 lepton",     ak.to_numpy(n_lep == 1)),
    (">= 4 jets (pT>25)",    ak.to_numpy(n_jet >= 4)),
    (">= 2 b-tags",          ak.to_numpy(n_b >= 2)),
    ("MET > 30 GeV",         met > 30),
]
mask = np.ones(N, bool)
print(f"{'Cut':<22}{'MC events':>10}{'Eff':>8}{'Expected @':>12} {LUMI:g}/fb")
for name, c in cuts:
    mask &= c
    print(f"{name:<22}{mask.sum():>10}{mask.sum()/N:>8.3f}{mask.sum()*w:>12.0f}")

# --- observables for selected events -------------------------------------
def p4(pt, eta, phi, m):
    px, py = pt*np.cos(phi), pt*np.sin(phi)
    pz = pt*np.sinh(eta)
    return np.array([np.sqrt(px*px+py*py+pz*pz+m*m), px, py, pz])
def mass(p): return np.sqrt(max(p[0]**2-p[1]**2-p[2]**2-p[3]**2, 0.0))

mt_w, m_top, m_w, lep_pt = [], [], [], []
for i in np.where(mask)[0]:
    # lepton (the single one above 25 GeV)
    if ak.sum(good_e[i]) == 1:
        k = int(np.argmax(ak.to_numpy(good_e[i]))); l_pt, l_phi = ept[i][k], ephi[i][k]
    else:
        k = int(np.argmax(ak.to_numpy(good_m[i]))); l_pt, l_phi = mpt[i][k], mphi[i][k]
    lep_pt.append(l_pt)
    mt_w.append(np.sqrt(max(2*l_pt*met[i]*(1-np.cos(l_phi-mphi_[i])), 0.0)))

    pts, etas, phis, ms, bs = jpt[i], jeta[i], jphi[i], jm[i], jb[i]
    idx = [j for j in range(len(pts)) if pts[j] > 25][:6]
    best = None
    for combo in itertools.combinations(idx, 3):
        for b in [j for j in combo if bs[j] > 0]:
            q = [j for j in combo if j != b]
            wm = mass(p4(pts[q[0]], etas[q[0]], phis[q[0]], ms[q[0]]) +
                      p4(pts[q[1]], etas[q[1]], phis[q[1]], ms[q[1]]))
            if best is None or abs(wm-80.4) < best[0]:
                tm = mass(sum(p4(pts[j], etas[j], phis[j], ms[j]) for j in combo))
                best = (abs(wm-80.4), tm, wm)
    if best: m_top.append(best[1]); m_w.append(best[2])

# --- plots ---------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
def h(a, x, rng, xl, bins=40):
    a.hist(x, bins=bins, range=rng, weights=np.full(len(x), w)); a.set_xlabel(xl); a.set_ylabel(f"Events / {LUMI:g} fb$^{{-1}}$")
h(ax[0,0], lep_pt, (0, 250), "Lepton pT [GeV]")
h(ax[0,1], met[mask], (0, 250), "MET [GeV]")
h(ax[0,2], mt_w, (0, 200), "Leptonic W transverse mass [GeV]")
h(ax[1,0], m_w, (0, 200), "Hadronic W mass [GeV]")
h(ax[1,1], m_top, (50, 350), "Hadronic top mass [GeV]")
ax[1,2].hist(ak.to_numpy(n_jet[mask]), bins=range(4, 12)); ax[1,2].set_xlabel("Jet multiplicity (selected)")
plt.tight_layout(); plt.savefig("semilep_plots.png", dpi=150)
print("Saved semilep_plots.png | top mass mean/median:",
      round(float(np.mean(m_top)),1), round(float(np.median(m_top)),1))
