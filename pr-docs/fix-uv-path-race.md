# PR: fix uv PATH race condition in sbatch template

## Branch
- **Source**: `fix-uv-path-race` on `samuellees/srt-slurm`
- **Target**: `main` on `ishandhanani/srt-slurm`
- **PR URL**: https://github.com/samuellees/srt-slurm/pull/new/fix-uv-path-race

## Title
fix: move PATH export before uv check to prevent concurrent install race

## Description

### Problem
When multiple SLURM jobs are submitted simultaneously (e.g., a batch of 41 benchmark configs), they all attempt to install `uv` to `~/.local/bin/` on a shared Lustre filesystem, causing **SIGBUS (exit code 135)**.

**Root cause**: In `job_script_minimal.j2`, `export PATH="$HOME/.local/bin:$PATH"` was inside the `if ! command -v uv` branch. Since Slurm jobs don't inherit the user's interactive PATH, `~/.local/bin` was never in PATH at check time, so `command -v uv` always failed — even when uv was already installed. This triggered 41 concurrent `curl | sh` downloads writing to the same binary file.

### Fix
Move the PATH export **before** the `command -v` check:

```diff
+# Ensure ~/.local/bin is in PATH (uv installs here)
+export PATH="$HOME/.local/bin:$PATH"
+
 # Install uv if not present (single binary, no dependencies)
 if ! command -v uv &> /dev/null; then
     echo "Installing uv package manager..."
     curl -LsSf https://astral.sh/uv/install.sh | sh
-    export PATH="$HOME/.local/bin:$PATH"
 fi
```

### Impact
- **Before**: Any batch submission of >1 job would race on uv install, with most jobs crashing (SIGBUS)
- **After**: Already-installed uv is found in PATH, no download triggered

### File Changed
- `src/srtctl/templates/job_script_minimal.j2` (+3, -1)

### Reproduction
```bash
# Submit 2+ jobs simultaneously
srtctl apply -f config1.yaml -y
srtctl apply -f config2.yaml -y
# Most jobs fail with exit code 135 (SIGBUS)
```

### Tested
- Submitted 41 concurrent jobs after fix — all started without uv race condition
