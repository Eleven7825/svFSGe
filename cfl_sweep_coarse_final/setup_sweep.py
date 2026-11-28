import os, re, shutil

SWEEP_ROOT = "/svFSGe/cfl_sweep_coarse_final"
SRC_RUN = "/svFSGe/test_uber_robin_pulsatile_magnitude_2026-08-30_02-37-46.881741"
TEMPLATE_XML = "/svFSGe/in_svfsi_plus/pulsatile_full.xml"
PERIOD = 0.952

os.makedirs(SWEEP_ROOT, exist_ok=True)
template = open(TEMPLATE_XML).read()

for steps in [200, 100, 50, 25, 10, 5]:
    d = os.path.join(SWEEP_ROOT, f"steps_{steps}")
    os.makedirs(os.path.join(d, "in_svfsi"), exist_ok=True)
    os.makedirs(os.path.join(d, "in_petsc"), exist_ok=True)

    for f in ["fluid.vtu", "interface.vtp", "start.vtp", "end.vtp",
              "pulsatile_flow.dat", "steady_pressure.dat"]:
        shutil.copy(os.path.join(SRC_RUN, f), os.path.join(d, f))
    shutil.copy("/svFSGe/in_petsc/bcgs.inp", os.path.join(d, "in_petsc", "bcgs.inp"))

    dt = PERIOD / steps
    nsteps = steps * 2

    xml = template
    xml = re.sub(r"<Number_of_time_steps>\s*\d+\s*</Number_of_time_steps>",
                 f"<Number_of_time_steps> {nsteps} </Number_of_time_steps>", xml)
    xml = re.sub(r"<Number_of_new_time_steps>\s*\d+\s*</Number_of_new_time_steps>",
                 f"<Number_of_new_time_steps> {nsteps} </Number_of_new_time_steps>", xml)
    xml = re.sub(r"<Time_step_size>\s*[\d.eE+-]+\s*</Time_step_size>",
                 f"<Time_step_size> {dt} </Time_step_size>", xml)
    with open(os.path.join(d, "in_svfsi", "pulsatile_full.xml"), "w") as f:
        f.write(xml)

    print(f"prepared {d}: nsteps={nsteps} dt={dt:.6f}")

print("\nSweep root contents:")
for name in sorted(os.listdir(SWEEP_ROOT)):
    print(" ", name)
