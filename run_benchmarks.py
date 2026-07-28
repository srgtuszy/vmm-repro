#!/usr/bin/env python3
import os
import sys
import subprocess
import argparse
import re

DEFAULT_LLAMA_DIR = "/home/srgtuszy/inference/llama.cpp"
DEFAULT_MODEL = "/home/srgtuszy/inference/models/Qwen3.6-35B-A3B-Q4_K_M/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf"
DEFAULT_LIB_DIR = "/home/srgtuszy/projects/rocm-systems/projects/clr/build/install/lib"

def run_cmd(cmd, cwd=None, env=None):
    print(f"Running: {cmd}")
    res = subprocess.run(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"Error executing command: {cmd}")
        print(f"Stdout:\n{res.stdout}")
        print(f"Stderr:\n{res.stderr}")
        sys.exit(1)
    return res.stdout

def build_llama(llama_dir, build_name, no_vmm_val, threads):
    build_dir = os.path.join(llama_dir, build_name)
    cmake_cmd = (
        f"cmake -S . -B {build_name} "
        f"-DCMAKE_HIP_ARCHITECTURES=gfx1201 "
        f"-DGGML_HIP=ON "
        f"-DGGML_HIP_NO_VMM={no_vmm_val} "
        f"-DGGML_HIP_GRAPHS=ON "
        f"-DCMAKE_BUILD_TYPE=Release "
        f'-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"'
    )
    compile_cmd = f"cmake --build {build_name} --config Release -j{threads} --target llama-bench"
    
    print(f"=== Configuring & Building {build_name} (GGML_HIP_NO_VMM={no_vmm_val}) ===")
    run_cmd(cmake_cmd, cwd=llama_dir)
    run_cmd(compile_cmd, cwd=llama_dir)
    print(f"=== Successfully built {build_name} ===\n")

def run_benchmark(llama_dir, build_name, model_path, lib_dir):
    bench_bin = os.path.join(llama_dir, build_name, "bin", "llama-bench")
    if not os.path.exists(bench_bin):
        # some build systems might place it under bin/
        bench_bin = os.path.join(llama_dir, build_name, "tools", "llama-bench", "llama-bench")
        if not os.path.exists(bench_bin):
            bench_bin = os.path.join(llama_dir, build_name, "bin", "llama-bench")
            
    cmd = (
        f"{bench_bin} -m {model_path} -p 2048 -n 64 "
        f"-d 0,16384,65536,126976 -ngl 99"
    )
    
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = lib_dir
    env["HIP_VISIBLE_DEVICES"] = "0"  # discrete GPU only, skip iGPU
    
    print(f"=== Running benchmark: {build_name} ===")
    output = run_cmd(cmd, env=env)
    print(output)
    return output

def parse_benchmark_results(output):
    results = {}
    lines = output.strip().split('\n')
    for line in lines:
        if '|' in line and not line.startswith('| model') and not line.startswith('| ---'):
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 8:
                test_name = parts[6]
                speed_str = parts[7]
                
                # Extract mean speed value (e.g. 2110.41 ± 7.63 -> 2110.41)
                match = re.match(r"^([\d\.]+)", speed_str)
                if match:
                    val = float(match.group(1))
                    results[test_name] = {
                        "speed_str": speed_str,
                        "val": val
                    }
    return results

def main():
    parser = argparse.ArgumentParser(description="Run VMM vs Non-VMM benchmarks on llama.cpp")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to GGUF model")
    parser.add_argument("--llama-dir", default=DEFAULT_LLAMA_DIR, help="Path to llama.cpp source directory")
    parser.add_argument("--lib-dir", default=DEFAULT_LIB_DIR, help="Path to patched HIP library directory")
    parser.add_argument("--threads", type=int, default=8, help="Number of build threads")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        sys.exit(1)
        
    if not os.path.exists(args.llama_dir):
        print(f"Error: llama.cpp directory not found at {args.llama_dir}")
        sys.exit(1)

    # Pre-flight: check VRAM availability
    try:
        smi = subprocess.run(
            "rocm-smi --showmeminfo vram", shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        total_vram = used_vram = 0
        for line in smi.stdout.splitlines():
            if "GPU[0]" in line and "Total Memory" in line and "Used" not in line:
                total_vram = int(line.split(":")[-1].strip())
            elif "GPU[0]" in line and "Used Memory" in line:
                used_vram = int(line.split(":")[-1].strip())
        if total_vram > 0 and used_vram > 0:
            free_gb = (total_vram - used_vram) / (1024**3)
            used_gb = used_vram / (1024**3)
            if free_gb < 22:
                print(f"\033[91mError: Only {free_gb:.1f} GB VRAM free ({used_gb:.1f} GB in use).\033[0m")
                print("The benchmark needs ~21 GB to load the model.")
                print("Stop the inference server first:  kill $(pgrep llama-server)")
                sys.exit(1)
            else:
                print(f"VRAM check: {free_gb:.1f} GB free — OK")
    except Exception:
        pass  # rocm-smi not available; proceed anyway

    # 1. Build VMM version
    build_llama(args.llama_dir, "build-vmm", "OFF", args.threads)
    
    # 2. Build non-VMM version
    build_llama(args.llama_dir, "build-no-vmm", "ON", args.threads)

    # 3. Run benchmarks
    vmm_output = run_benchmark(args.llama_dir, "build-vmm", args.model, args.lib_dir)
    no_vmm_output = run_benchmark(args.llama_dir, "build-no-vmm", args.model, args.lib_dir)

    # 4. Parse results
    vmm_results = parse_benchmark_results(vmm_output)
    no_vmm_results = parse_benchmark_results(no_vmm_output)

    # 5. Output comparison table
    markdown_lines = []
    markdown_lines.append("# Benchmark Comparison: VMM Enabled vs VMM Disabled")
    markdown_lines.append("")
    markdown_lines.append("| Test ID | VMM Enabled (Patched) | VMM Disabled (Native) | Performance Delta |")
    markdown_lines.append("| --- | --- | --- | --- |")

    all_tests = sorted(list(set(vmm_results.keys()) | set(no_vmm_results.keys())))
    for test in all_tests:
        vmm_info = vmm_results.get(test, {"speed_str": "N/A", "val": 0.0})
        no_vmm_info = no_vmm_results.get(test, {"speed_str": "N/A", "val": 0.0})
        
        if vmm_info["val"] > 0 and no_vmm_info["val"] > 0:
            delta = ((vmm_info["val"] - no_vmm_info["val"]) / no_vmm_info["val"]) * 100
            delta_str = f"{delta:+.2f}%"
        else:
            delta_str = "N/A"
            
        markdown_lines.append(f"| **{test}** | {vmm_info['speed_str']} | {no_vmm_info['speed_str']} | **{delta_str}** |")

    comparison_md = "\n".join(markdown_lines)
    print("\n=== COMPARISON RESULTS ===")
    print(comparison_md)

    with open("benchmark_comparison.md", "w") as f:
        f.write(comparison_md)
    print("\nResults written to benchmark_comparison.md")

if __name__ == "__main__":
    main()
