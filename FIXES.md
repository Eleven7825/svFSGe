# Setup Script Fixes - Python Installation Issue

## Problem Identified

During the initial installation, the Python package installation step had the following issues:

### Root Cause
1. **Silent failures**: The original script used `pip install -q` (quiet mode) which suppressed all output, making it impossible to see if the installation was progressing or had failed.

2. **Missing explicit user flag**: While pip does default to `--user` installation when running as a non-root user in a read-only container, it wasn't explicitly specified, which could cause confusion or failures in some scenarios.

3. **No verification step**: The script didn't verify that packages were actually installed and importable after the pip command completed.

4. **Unclear progress**: Users couldn't tell if the installation was hanging or just taking a long time (VTK alone can take 2-3 minutes to install).

### What Happened During Initial Setup
- The pip installation was actually working but appeared to hang because:
  - Output was suppressed with `-q` flag
  - No progress indicators were shown
  - Large packages like VTK take time to download and install
- When I manually ran the installation, it worked because it showed full output
- Packages were being installed to `~/.local/lib/python3.13/site-packages` (user home directory)

## Solution Implemented

### Changes Made to `scripts/setup_singularity.sh`

#### 1. Added Explicit `--user` Flag
```bash
# Before:
pip install -q numpy>=1.20.0 vtk>=9.0.0 ...

# After:
pip install --user --no-warn-script-location \
    numpy>=1.20.0 \
    vtk>=9.0.0 \
    ...
```

**Why**: Explicitly tells pip to install to the user directory, which works with read-only Singularity containers.

#### 2. Removed `-q` (Quiet) Flag
```bash
# Before:
pip install -q ...

# After:
pip install --user --no-warn-script-location ...
```

**Why**: Shows installation progress so users can see what's happening. The `--no-warn-script-location` flag suppresses only the harmless warning about scripts not being in PATH.

#### 3. Added Progress Message
```bash
echo "This may take a few minutes (packages: numpy, vtk, matplotlib, scipy, xmltodict, distro, meshio)"
echo ""
```

**Why**: Sets user expectations that installation will take time.

#### 4. Added Verification Step
```bash
echo "Verifying Python packages..."
python3 -c "import numpy, vtk, matplotlib, scipy, xmltodict, distro, meshio; print('✓ All packages verified and importable')"

if [ $? -eq 0 ]; then
    touch /svFSGe/.python_deps_installed
else
    echo "✗ Package verification failed"
    exit 1
fi
```

**Why**: Confirms packages are actually installed and importable before marking setup as complete.

#### 5. Added Exit Code Checking
```bash
if [ $? -eq 0 ]; then
    echo "✓ Python packages installed successfully"
    ...
else
    echo "✗ Python package installation failed"
    exit 1
fi
```

**Why**: Proper error handling to catch and report failures immediately.

#### 6. Removed Unnecessary `--writable-tmpfs` Flag
```bash
# Before:
singularity exec \
    --bind "$PROJECT_DIR/../svfsi:/svfsi" \
    --bind "$PROJECT_DIR:/svFSGe" \
    --writable-tmpfs \
    "$SINGULARITY_IMAGE" \
    /bin/bash /tmp/svfsge_setup.sh

# After:
singularity exec \
    --bind "$PROJECT_DIR/../svfsi:/svfsi" \
    --bind "$PROJECT_DIR:/svFSGe" \
    "$SINGULARITY_IMAGE" \
    /bin/bash /tmp/svfsge_setup.sh
```

**Why**: Not needed since pip installs to user home directory with `--user` flag. Simplifies the command.

## Testing

The fixed script was tested by:
1. Removing the marker file: `rm /home/sc3544/svFSGe/.python_deps_installed`
2. Re-running the setup: `./scripts/setup_singularity.sh`
3. Verifying output showed progress and completion
4. Confirming marker file was created
5. Testing package imports in container

**Result**: ✓ All tests passed

## Impact on Users

### For New Installations
- Setup will now show clear progress during Python package installation
- Users will see what packages are being installed
- Installation will fail fast with clear error messages if something goes wrong
- Verification step ensures environment is truly ready before completion

### For Existing Installations
- No action needed if packages are already installed (marker file exists)
- If you want to reinstall packages:
  ```bash
  rm ~/.svFSGe/.python_deps_installed
  cd ~/svFSGe
  ./scripts/setup_singularity.sh
  ```

## Technical Details

### Where Packages Are Installed
- **Location**: `~/.local/lib/python3.13/site-packages/`
- **Why here**: User home directory is writable even with read-only Singularity containers
- **Persistence**: Packages persist across container runs and system reboots
- **Visibility**: Automatically in Python's search path when running in container

### Installation Time
- **numpy**: ~30 seconds
- **vtk**: ~2-3 minutes (largest package)
- **matplotlib**: ~1-2 minutes
- **scipy**: ~1 minute
- **Other packages**: <30 seconds each
- **Total**: ~5-7 minutes typical

### Container Architecture
- Singularity containers are read-only by default (immutable)
- Home directory (`/home/username`) is automatically mounted and writable
- Pip's `--user` flag leverages this to install packages persistently
- No overlay filesystem or writable layer needed

## Lessons Learned

1. **Never silence output during long operations**: Users need to see progress
2. **Always verify critical installations**: Don't just assume success
3. **Explicit is better than implicit**: Use `--user` flag even if it's the default
4. **Test error paths**: Make sure failures are caught and reported clearly
5. **Document expected timing**: Help users understand what's normal

## Related Files Modified
- `/home/sc3544/svFSGe/scripts/setup_singularity.sh` - Main fix
- `/home/sc3544/svFSGe/FIXES.md` - This documentation

## Date
- **Issue Identified**: 2026-02-24
- **Fix Implemented**: 2026-02-24
- **Testing Completed**: 2026-02-24
