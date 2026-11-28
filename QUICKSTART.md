# svFSGe Quick Reference (HPC/Singularity)

## Installation Location
```
~/svFSGe                                     # Main project directory
~/svfsi                                      # svFSIplus solver
~/svFSGe/singularity_images/*.sif            # Container image (1.6 GB)
```

## Common Commands

### Run Simulations
```bash
cd ~/svFSGe

# Test configuration (faster)
./scripts/run_simulation.sh in_sim/partitioned_test.json

# Full configuration
./scripts/run_simulation.sh in_sim/partitioned_full.json

# Custom configuration
./scripts/run_simulation.sh path/to/config.json
```

### Interactive Shell
```bash
cd ~/svFSGe
./scripts/setup_singularity.sh --shell

# Inside the shell:
cd /svFSGe
python3 fsg.py in_sim/partitioned_test.json
```

### Manual Execution
```bash
PROJECT_DIR="$HOME/svFSGe"
IMAGE="$PROJECT_DIR/singularity_images/simvascular-solver.sif"

singularity exec \
    --bind "$PROJECT_DIR/../svfsi:/svfsi" \
    --bind "$PROJECT_DIR:/svFSGe" \
    --pwd /svFSGe \
    "$IMAGE" \
    python3 /svFSGe/fsg.py /svFSGe/in_sim/partitioned_test.json
```

## SLURM Job Example
```bash
#!/bin/bash
#SBATCH --job-name=svfsge
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=32G

cd $HOME/svFSGe
./scripts/run_simulation.sh in_sim/partitioned_full.json
```

Save as `job.sh` and submit with: `sbatch job.sh`

## Directory Structure Inside Container
```
/svfsi/                                     # svFSIplus source & binaries
  svFSI-build/bin/svFSI                    # Solver executable
/svFSGe/                                    # Project directory (mounted)
  fsg.py                                   # Main Python script
  in_sim/*.json                            # Configuration files
  in_svfsi_plus/                           # Solver configs
  in_petsc/                                # PETSc configs
```

## Troubleshooting

### Reinstall/Rebuild
```bash
cd ~/svFSGe

# Remove Singularity image
rm -f singularity_images/simvascular-solver.sif

# Remove solver build
rm -rf ~/svfsi

# Remove Python marker
rm -f .python_deps_installed

# Rebuild
./scripts/setup_singularity.sh
```

### Check Components
```bash
# Singularity version
singularity --version

# Check image exists
ls -lh ~/svFSGe/singularity_images/simvascular-solver.sif

# Check solver binary
ls -lh ~/svfsi/svFSI-build/bin/svFSI

# Verify Python packages
singularity exec \
    --bind "$HOME/svfsi:/svfsi" \
    --bind "$HOME/svFSGe:/svFSGe" \
    ~/svFSGe/singularity_images/simvascular-solver.sif \
    python3 -c "import numpy, vtk, matplotlib, scipy; print('OK')"
```

## Configuration Files
- `in_sim/partitioned_test.json` - Quick test (fewer iterations)
- `in_sim/partitioned_full.json` - Full simulation
- `in_svfsi_plus/*.xml` - Solver parameters
- `in_petsc/*.rc` - Linear solver settings

## Output
Results are typically written to subdirectories created during simulation.
Check the JSON config files for output paths.

## Getting Help
- Full documentation: `cat ~/svFSGe/README_SINGULARITY.md`
- Original repository: https://github.com/Eleven7825/svFSGe
- Report issues: https://github.com/Eleven7825/svFSGe/issues
