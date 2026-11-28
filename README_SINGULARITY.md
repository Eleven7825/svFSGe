# svFSGe Installation for HPC/Singularity

This guide explains how to install and run svFSGe on HPC systems using Singularity/Apptainer instead of Docker.

## Prerequisites

- Git
- Singularity or Apptainer (already available on your HPC)
- Network access to pull Docker images

## Quick Installation

From the repository directory:

```bash
cd ~/svFSGe
./scripts/setup_singularity.sh
```

This will:
1. Create necessary directories
2. Download and convert the SimVascular Docker image to Singularity format (~2-3GB, may take 10-15 minutes)
3. Clone and build svFSIplus
4. Install Python dependencies

## Usage

### Running Simulations

Use the helper script:

```bash
# Run default configuration
./scripts/run_simulation.sh

# Run test configuration
./scripts/run_simulation.sh in_sim/partitioned_test.json

# Run full configuration
./scripts/run_simulation.sh in_sim/partitioned_full.json
```

### Interactive Shell

To explore the environment or debug:

```bash
./scripts/setup_singularity.sh --shell
```

This drops you into an interactive shell inside the Singularity container where you can run commands manually.

### Manual Execution

If you prefer to run commands manually:

```bash
# Set variables
PROJECT_DIR="$HOME/svFSGe"
IMAGE="$PROJECT_DIR/singularity_images/simvascular-solver.sif"

# Run simulation
singularity exec \
    --bind "$PROJECT_DIR/../svfsi:/svfsi" \
    --bind "$PROJECT_DIR:/svFSGe" \
    --pwd /svFSGe \
    "$IMAGE" \
    python3 /svFSGe/fsg.py /svFSGe/in_sim/partitioned_full.json
```

## Directory Structure

```
~/svFSGe/                           # Main project directory
├── fsg.py                          # Main simulation script
├── in_sim/                         # Simulation configuration files
│   ├── partitioned_full.json      # Full simulation config
│   └── partitioned_test.json      # Test simulation config
├── scripts/
│   ├── setup_singularity.sh       # Setup script (Singularity version)
│   └── run_simulation.sh          # Helper script to run simulations
└── singularity_images/
    └── simvascular-solver.sif     # Singularity container image

~/svfsi/                            # svFSIplus source and build
├── svFSI-build/bin/svFSI          # Compiled solver binary
└── ...
```

## Differences from Docker Version

1. **No persistent container**: Singularity containers are ephemeral by default
2. **File bindings**: Use `--bind` instead of `-v` for volume mounts
3. **User permissions**: Runs as your user, not root (safer for HPC)
4. **Image format**: `.sif` files instead of Docker layers
5. **No daemon**: No background service required

## Troubleshooting

### Image build fails

If the Singularity build fails, you may need to:

1. Check disk space: `df -h $HOME`
2. Check temporary space: `df -h $TMPDIR` or `df -h /tmp`
3. Set a custom cache directory with more space:
   ```bash
   export SINGULARITY_CACHEDIR=/path/to/large/storage/.singularity
   ```

### Permission errors

If you get permission errors when building svFSIplus or installing Python packages:

1. Ensure the `--writable-tmpfs` flag is used (already in the setup script)
2. Check that your home directory is writable
3. Contact your HPC administrator if issues persist

### Network issues

If you can't pull the Docker image:

1. Check if you can access Docker Hub: `curl -I https://hub.docker.com`
2. You may need to use a compute node instead of login node
3. Contact your HPC administrator about network restrictions

### Existing installation

If you need to reinstall:

```bash
# Remove the Singularity image
rm -f ~/svFSGe/singularity_images/simvascular-solver.sif

# Remove the build
rm -rf ~/svfsi

# Remove Python dependency marker
rm -f ~/svFSGe/.python_deps_installed

# Run setup again
./scripts/setup_singularity.sh
```

## Running on Compute Nodes

For actual simulations, you'll want to submit jobs to the cluster. Example SLURM script:

```bash
#!/bin/bash
#SBATCH --job-name=svfsge
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --mem=32G

# Load any required modules
# module load singularity  # if needed

# Set paths
PROJECT_DIR="$HOME/svFSGe"
IMAGE="$PROJECT_DIR/singularity_images/simvascular-solver.sif"

# Run simulation
singularity exec \
    --bind "$PROJECT_DIR/../svfsi:/svfsi" \
    --bind "$PROJECT_DIR:/svFSGe" \
    --pwd /svFSGe \
    "$IMAGE" \
    python3 /svFSGe/fsg.py /svFSGe/in_sim/partitioned_full.json
```

Submit with: `sbatch job_script.sh`

## Additional Resources

- Original repository: https://github.com/Eleven7825/svFSGe
- Singularity documentation: https://sylabs.io/docs/
- SimVascular: https://simvascular.github.io/
