#!/usr/bin/env python3
"""
verify_fix.py — Reproduce ROCm/rocm-systems#2516 and verify the fix.

This script:
  1. Clones the rocm-systems monorepo (sparse, just projects/clr)
  2. Checks out the UNPATCHED release/rocm-rel-7.2 branch
  3. Builds CLR → installs to a local prefix
  4. Compiles issue2516_repro.cpp against the unpatched library
  5. Runs it — expects hipErrorInvalidValue  (REPRODUCES the bug)
  6. Cherry-picks the fix commit from srgtuszy/rocm-systems
  7. Rebuilds CLR → reinstalls
  8. Runs the repro again — expects SUCCESS  (VERIFIES the fix)

Requirements:
  - ROCm 7.2.x installed at /opt/rocm (for headers, HSA, comgr)
  - hipcc on PATH
  - ~6 GB disk for the sparse clone + build artifacts

Usage:
    python3 verify_fix.py                  # uses defaults
    python3 verify_fix.py --workdir /tmp/vmm-verify --jobs 16
"""

import argparse
import os
import shutil
import subprocess
import sys
import textwrap

# ── constants ────────────────────────────────────────────────────────────────
UPSTREAM_REPO   = "https://github.com/ROCm/rocm-systems.git"
FORK_REPO       = "https://github.com/srgtuszy/rocm-systems.git"
FIX_COMMIT      = "92190d6aac"
RELEASE_BRANCH  = "release/rocm-rel-7.2"
HIP_COMMON_DIR  = "/home/srgtuszy/projects/hip"      # HIP headers
ROCM_PREFIX     = "/opt/rocm"

REPRO_SRC       = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "issue2516_repro.cpp")

# ── helpers ──────────────────────────────────────────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def banner(msg):
    width = max(len(msg) + 4, 60)
    print(f"\n{BOLD}{'═' * width}{RESET}")
    print(f"{BOLD}  {msg}{RESET}")
    print(f"{BOLD}{'═' * width}{RESET}\n")

def run(cmd, cwd=None, env=None, check=True):
    """Run a shell command, stream output, return CompletedProcess."""
    print(f"  $ {cmd}")
    result = subprocess.run(
        cmd, shell=True, cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if result.stdout:
        for line in result.stdout.strip().split("\n")[-20:]:
            print(f"    {line}")
    if check and result.returncode != 0:
        print(f"\n{RED}Command failed (exit {result.returncode}).{RESET}")
        if result.stdout:
            print(result.stdout[-2000:])
        sys.exit(1)
    return result

def build_clr(clr_dir, install_prefix, jobs):
    """Configure, build and install CLR from source."""
    build_dir = os.path.join(clr_dir, "build")
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)

    cmake_cmd = (
        f"cmake -S . -B build "
        f"-DCMAKE_INSTALL_PREFIX={install_prefix} "
        f"-DCLR_BUILD_HIP=ON "
        f"-DHIP_COMMON_DIR={HIP_COMMON_DIR} "
        f"-DHIPCC_BIN_DIR={ROCM_PREFIX}/bin "
        f"-DCMAKE_PREFIX_PATH={ROCM_PREFIX}/ "
        f"-D__HIP_ENABLE_PCH=OFF "
        f"-DCMAKE_BUILD_TYPE=Release"
    )
    run(cmake_cmd, cwd=clr_dir)
    run(f"cmake --build build --config Release -j{jobs}", cwd=clr_dir)
    run("cmake --install build", cwd=clr_dir)

def compile_repro(repro_src, output_bin, lib_dir):
    """Compile issue2516_repro.cpp against the given library."""
    hipcc = shutil.which("hipcc") or f"{ROCM_PREFIX}/bin/hipcc"
    env = os.environ.copy()
    env["LIBRARY_PATH"] = "/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu"
    env["LD_LIBRARY_PATH"] = lib_dir

    run(
        f'"{hipcc}" -O3 -std=c++17 '
        f"--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 "
        f"{repro_src} -o {output_bin}",
        env=env,
    )

def run_repro(bin_path, lib_dir):
    """Run the repro binary. Returns (returncode, stdout)."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = lib_dir
    result = run(bin_path, env=env, check=False)
    return result.returncode, result.stdout

# ── main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Reproduce ROCm/rocm-systems#2516 and verify the fix.")
    parser.add_argument("--workdir", default="/tmp/vmm-verify",
                        help="Scratch directory for clone + build (default: /tmp/vmm-verify)")
    parser.add_argument("--jobs", "-j", type=int, default=8,
                        help="Parallel build jobs (default: 8)")
    parser.add_argument("--skip-clone", action="store_true",
                        help="Skip clone if workdir already has the repo")
    args = parser.parse_args()

    workdir      = os.path.abspath(args.workdir)
    repo_dir     = os.path.join(workdir, "rocm-systems")
    clr_dir      = os.path.join(repo_dir, "projects", "clr")
    install_dir  = os.path.join(clr_dir, "build", "install")
    lib_dir      = os.path.join(install_dir, "lib")
    repro_bin    = os.path.join(workdir, "issue2516_repro")

    if not os.path.exists(REPRO_SRC):
        print(f"{RED}Error: {REPRO_SRC} not found. "
              f"Run this script from the vmm-repro directory.{RESET}")
        sys.exit(1)

    os.makedirs(workdir, exist_ok=True)

    # ── Step 1: Clone ────────────────────────────────────────────────────
    if not args.skip_clone or not os.path.isdir(repo_dir):
        banner("Step 1: Clone rocm-systems (sparse — projects/clr only)")
        if os.path.isdir(repo_dir):
            shutil.rmtree(repo_dir)
        run(f"git clone --no-checkout --filter=blob:none {UPSTREAM_REPO} {repo_dir}")
        run("git sparse-checkout init --cone", cwd=repo_dir)
        run("git sparse-checkout set projects/clr", cwd=repo_dir)
        run(f"git checkout {RELEASE_BRANCH}", cwd=repo_dir)
        run(f"git remote add fork {FORK_REPO}", cwd=repo_dir)
        run(f"git fetch fork", cwd=repo_dir)
    else:
        banner("Step 1: Skipping clone (--skip-clone)")
        run(f"git checkout {RELEASE_BRANCH}", cwd=repo_dir)
        run(f"git reset --hard origin/{RELEASE_BRANCH}", cwd=repo_dir)

    # ── Step 2: Build UNPATCHED CLR ──────────────────────────────────────
    banner("Step 2: Build UNPATCHED CLR (release/rocm-rel-7.2)")
    build_clr(clr_dir, install_dir, args.jobs)

    # ── Step 3: Compile & run repro — expect FAILURE ─────────────────────
    banner("Step 3: Compile and run reproducer (UNPATCHED — expect FAILURE)")
    compile_repro(REPRO_SRC, repro_bin, lib_dir)
    rc, out = run_repro(repro_bin, lib_dir)

    if rc != 0 and "hipErrorInvalidValue" in (out or ""):
        print(f"\n{GREEN}✓ Bug reproduced successfully!{RESET}")
        print(f"  The unpatched runtime returned hipErrorInvalidValue as expected.")
    elif rc == 0:
        print(f"\n{YELLOW}⚠ Reproducer passed on unpatched runtime — "
              f"bug may already be fixed in this branch.{RESET}")
    else:
        print(f"\n{RED}✗ Unexpected failure (exit {rc}).{RESET}")

    # ── Step 4: Apply the fix ────────────────────────────────────────────
    banner(f"Step 4: Cherry-pick fix commit {FIX_COMMIT}")
    run(f"git cherry-pick --no-commit {FIX_COMMIT}", cwd=repo_dir)

    # ── Step 5: Rebuild PATCHED CLR ──────────────────────────────────────
    banner("Step 5: Rebuild PATCHED CLR")
    build_clr(clr_dir, install_dir, args.jobs)

    # ── Step 6: Run repro again — expect SUCCESS ─────────────────────────
    banner("Step 6: Run reproducer again (PATCHED — expect SUCCESS)")
    compile_repro(REPRO_SRC, repro_bin, lib_dir)
    rc, out = run_repro(repro_bin, lib_dir)

    if rc == 0 and "SUCCESS" in (out or ""):
        print(f"\n{GREEN}{'=' * 60}{RESET}")
        print(f"{GREEN}{BOLD}  ✓ FIX VERIFIED — VMM works correctly on RDNA4!{RESET}")
        print(f"{GREEN}{'=' * 60}{RESET}")
    else:
        print(f"\n{RED}{'=' * 60}{RESET}")
        print(f"{RED}{BOLD}  ✗ FIX DID NOT RESOLVE THE ISSUE (exit {rc}){RESET}")
        print(f"{RED}{'=' * 60}{RESET}")
        sys.exit(1)

if __name__ == "__main__":
    main()
