"""
Post-process the last cardiac cycle (100 pulsatile frames) of a run's raw
per-timestep fluid VTUs to compute the TransWSS/WSS fraction (same
normalized definition as svfsi.py's extract_transwss_fraction_from_accumulator /
the "trans_sense" field used throughout the ksKi_from_transwss mechanism),
and plot it on an unrolled theta-z (circumferential-axial) plane.

TransWSS fraction per wall node, Peiffer et al. 2013 style:
  n        = local wall normal, approximated as purely radial (consistent
             with post.py's own cir/rad/axi convention for this
             axisymmetric tube/aneurysm model)
  tau(t)   = WSS vector at time t
  tau_mean = time-average of tau(t) over the cycle
  n_perp   = cross(n, tau_mean / |tau_mean|)   (in-plane, perpendicular to
             the mean flow direction)
  TransWSS = mean_t(|tau(t) . n_perp|) / mean_t(|tau(t)|)
"""
import sys
import glob
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n
import matplotlib.pyplot as plt

run_dir = sys.argv[1]
pulsatile_dir = run_dir.rstrip("/") + "/pulsatile"
ref_mesh_path = run_dir.rstrip("/") + "/mesh_tube_fsi/fluid/mesh-complete.mesh.vtu"

files = sorted(glob.glob(pulsatile_dir + "/pulsatile_*.vtu"),
               key=lambda f: int(f.split("_")[-1].split(".")[0]))
files = files[-100:]
print("Using %d frames: %s .. %s" % (len(files), files[0], files[-1]))

# Undeformed reference geometry (pristine pre-simulation fluid mesh, same
# point ordering/IDs as every pulsatile_*.vtu frame) -- used only for the
# theta/z plotting coordinates, so the rolled-out grid stays regular
# instead of being warped by FSI deformation (which otherwise breaks the
# triangulation into thin, jagged slivers).
r_ref = vtk.vtkXMLUnstructuredGridReader()
r_ref.SetFileName(ref_mesh_path)
r_ref.Update()
ref_pts = v2n(r_ref.GetOutput().GetPoints().GetData())

all_wss = []
for f in files:
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(f)
    r.Update()
    g = r.GetOutput()
    wss = v2n(g.GetPointData().GetArray("WSS"))
    all_wss.append(wss)

all_wss = np.array(all_wss)   # (100, N, 3)

mag = np.linalg.norm(all_wss, axis=2)         # (100, N)
mean_mag_per_node = mag.mean(axis=0)          # (N,)
wall = mean_mag_per_node > 1e-6
print("Wall nodes: %d / %d" % (wall.sum(), len(wall)))

pts_mean = ref_pts[wall]                      # (Nw, 3) undeformed reference position
wss_wall = all_wss[:, wall, :]                # (100, Nw, 3)

theta = (np.arctan2(pts_mean[:, 0], pts_mean[:, 1]) + 2.0 * np.pi) % (2.0 * np.pi)
z = pts_mean[:, 2]

# local radial normal (post.py's own "rad" basis vector convention)
n = np.stack([np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=1)  # (Nw, 3)

tau_mean = wss_wall.mean(axis=0)              # (Nw, 3)
tau_mean_norm = np.linalg.norm(tau_mean, axis=1, keepdims=True)
tau_mean_norm_safe = np.where(tau_mean_norm < 1e-12, 1.0, tau_mean_norm)
tau_mean_dir = tau_mean / tau_mean_norm_safe

n_perp = np.cross(n, tau_mean_dir)            # (Nw, 3)

proj = np.abs(np.einsum("tnc,nc->tn", wss_wall, n_perp))   # (100, Nw)
mag_wall = np.linalg.norm(wss_wall, axis=2)                 # (100, Nw)

transwss = proj.mean(axis=0) / mag_wall.mean(axis=0)
transwss = np.nan_to_num(transwss, nan=0.0)

print("TransWSS fraction stats: min %.4e max %.4e mean %.4e" %
      (transwss.min(), transwss.max(), transwss.mean()))

# Axial location of the elastin insult's peak (top of the Gaussian
# knock-down profile): z_om = insult_z_loc * lo, from gr_equilibrated.cpp's
# eval_insult_profile / Parameters.cpp defaults (insult_z_loc=0.5, lo=15.0
# for this geometry -- not overridden in this run's solid XML).
insult_z_loc = 0.5
lo = 15.0
z_insult_peak = insult_z_loc * lo

fig, ax = plt.subplots(figsize=(10, 5))
sc = ax.tricontourf(z, np.degrees(theta), transwss, levels=40, cmap="viridis")
ax.scatter(z, np.degrees(theta), c="k", s=1, alpha=0.15)
ax.axvline(z_insult_peak, color="red", linestyle="--", linewidth=1.5)
ax.text(z_insult_peak, 345, "top of elastin insult (z=%.2f)" % z_insult_peak,
        color="red", ha="center", va="top", fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))

i_max = np.argmax(transwss)
z_max = z[i_max]
theta_max_deg = np.degrees(theta[i_max])
ax.plot(z_max, theta_max_deg, marker="*", color="red", markersize=18,
        markeredgecolor="black", markeredgewidth=0.8, zorder=5)
ax.text(11.5, 230,
        "max fraction=%.4f\n(z=%.2f, $\\theta$=%.1f°)" % (transwss[i_max], z_max, theta_max_deg),
        color="red", fontsize=9, ha="left", va="center",
        bbox=dict(facecolor="white", edgecolor="red", alpha=0.85, pad=2))
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label(r"TransWSS / WSS fraction")
ax.set_xlabel(r"Axial position $z$")
ax.set_ylabel(r"Circumferential angle $\theta$ [deg]")
ax.set_title("TransWSS fraction, last cardiac cycle (rolled-out wall)")
ax.set_ylim(0, 360)
fig.tight_layout()

out_path = run_dir.rstrip("/") + "/transwss_rollout.png"
fig.savefig(out_path, dpi=200)
print("Saved:", out_path)
