"""
M1 — Hardware Profiler
=======================
Before benchmarking models, understand what you're running on.
Apple Silicon is unusual: CPU, GPU, and Neural Engine share unified memory.
This changes everything about how we think about model capacity.

What this module measures:
  - Chip family (M1 / M2 / M3 / M4)
  - Total unified memory + how much is safely usable for models
  - Memory bandwidth (GB/s) — the real bottleneck for LLM inference
  - Thermal state (are we throttling?)
  - Model fit table: which models fit comfortably in memory

🧠 WHY MEMORY BANDWIDTH MATTERS MORE THAN CORES:

  LLM inference is memory-bandwidth-bound, not compute-bound.
  At each token, the model reads ALL its weights from RAM to generate
  one token. A 7B model has ~4GB of weights — it reads 4GB per token.

  M1:       68 GB/s  bandwidth  → ~17 tokens/sec for 7B model
  M2:       100 GB/s bandwidth  → ~25 tokens/sec for 7B model
  M3:       150 GB/s bandwidth  → ~37 tokens/sec for 7B model
  M4:       273 GB/s bandwidth  → ~68 tokens/sec for 7B model
  RTX 4090: 1008 GB/s bandwidth → ~250 tokens/sec for 7B model

  This is why a GPU beats Apple Silicon for large models.
  But for sub-7B models, Apple Silicon is surprisingly competitive.
"""

import subprocess
import platform
import json
import re
from pathlib import Path
from dataclasses import dataclass, asdict

RESULTS_DIR = Path(__file__).parent.parent / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class HardwareProfile:
    chip_name: str
    chip_generation: int  # 1=M1, 2=M2, 3=M3, 4=M4
    cpu_cores: int
    gpu_cores: int
    memory_gb: int
    bandwidth_gbs: float  # GB/s memory bandwidth
    usable_gb: float  # safely usable for models (~75% of total)
    thermal_state: str  # "nominal" | "fair" | "serious" | "critical"
    os_version: str


# ── Chip Bandwidth Table ──────────────────────────────────────────────────────
# Source: Apple spec sheets
BANDWIDTH_TABLE = {
    "M1": 68.0,
    "M1 Pro": 200.0,
    "M1 Max": 400.0,
    "M1 Ultra": 800.0,
    "M2": 100.0,
    "M2 Pro": 200.0,
    "M2 Max": 400.0,
    "M2 Ultra": 800.0,
    "M3": 150.0,
    "M3 Pro": 150.0,
    "M3 Max": 300.0,
    "M4": 273.0,
    "M4 Pro": 273.0,
    "M4 Max": 546.0,
}


def get_chip_info() -> dict:
    """Extract chip name and core counts via system_profiler."""
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "-json"], text=True, timeout=10
        )
        data = json.loads(out)
        hw = data["SPHardwareDataType"][0]
        return {
            "chip_name": hw.get("chip_type", hw.get("cpu_type", "Apple Silicon")),
            "cpu_cores": int(hw.get("number_processors", "8").replace("proc ", "")),
            "memory_gb": int(re.sub(r"[^\d]", "", hw.get("physical_memory", "8 GB"))),
        }
    except Exception:
        # Fallback via sysctl
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            mem = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True
            ).strip()
            return {
                "chip_name": chip,
                "cpu_cores": 8,
                "memory_gb": int(mem) // (1024**3),
            }
        except Exception:
            return {"chip_name": "Apple Silicon", "cpu_cores": 8, "memory_gb": 8}


def get_gpu_cores(chip_name: str) -> int:
    """Estimate GPU cores from chip name."""
    gpu_map = {
        "M1": 7,
        "M1 Pro": 16,
        "M1 Max": 32,
        "M1 Ultra": 64,
        "M2": 10,
        "M2 Pro": 19,
        "M2 Max": 38,
        "M2 Ultra": 76,
        "M3": 10,
        "M3 Pro": 18,
        "M3 Max": 40,
        "M4": 10,
        "M4 Pro": 20,
        "M4 Max": 40,
    }
    for key, cores in gpu_map.items():
        if key in chip_name:
            return cores
    return 8


def get_chip_generation(chip_name: str) -> int:
    for gen, prefix in [(4, "M4"), (3, "M3"), (2, "M2"), (1, "M1")]:
        if prefix in chip_name:
            return gen
    return 1


def get_thermal_state() -> str:
    """Read thermal pressure state via powermetrics (requires sudo) or fallback."""
    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=5)
        if "CPU_Speed_Limit" in out:
            limit = int(re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out).group(1))
            if limit >= 100:
                return "nominal"
            if limit >= 75:
                return "fair"
            if limit >= 50:
                return "serious"
            return "critical"
    except Exception:
        pass
    return "nominal"


def get_bandwidth(chip_name: str) -> float:
    for key, bw in BANDWIDTH_TABLE.items():
        if chip_name.startswith(key):
            return bw
    return 68.0  # conservative M1 fallback


def model_fit_table(memory_gb: int, usable_gb: float) -> list[dict]:
    """
    Show which models fit in this machine's memory.
    Rule of thumb: 4-bit quantized model uses ~0.6GB per billion parameters.
    """
    models = [
        {"name": "gemma2:2b", "params": 2.0, "size_gb": 1.5},
        {"name": "llama3.2:3b", "params": 3.0, "size_gb": 2.0},
        {"name": "phi3:mini", "params": 3.8, "size_gb": 2.3},
        {"name": "mistral:7b", "params": 7.0, "size_gb": 4.1},
        {"name": "llama3:8b", "params": 8.0, "size_gb": 4.7},
        {"name": "llama3.1:13b", "params": 13.0, "size_gb": 7.9},
        {"name": "mixtral:8x7b", "params": 47.0, "size_gb": 26.0},
        {"name": "llama3.1:70b", "params": 70.0, "size_gb": 40.0},
    ]
    for m in models:
        remaining = usable_gb - m["size_gb"]
        if remaining >= 2.0:
            m["status"] = "✅ fits comfortably"
        elif remaining >= 0:
            m["status"] = "⚠️  fits (tight)"
        else:
            m["status"] = "❌ too large"
        m["remaining_gb"] = round(remaining, 1)
    return models


def profile() -> HardwareProfile:
    """Run full hardware profile and return results."""
    chip_info = get_chip_info()
    chip_name = chip_info["chip_name"]
    memory_gb = chip_info["memory_gb"]
    usable_gb = round(memory_gb * 0.75, 1)
    bandwidth = get_bandwidth(chip_name)
    thermal = get_thermal_state()
    gpu_cores = get_gpu_cores(chip_name)
    generation = get_chip_generation(chip_name)
    os_ver = platform.mac_ver()[0]

    return HardwareProfile(
        chip_name=chip_name,
        chip_generation=generation,
        cpu_cores=chip_info["cpu_cores"],
        gpu_cores=gpu_cores,
        memory_gb=memory_gb,
        bandwidth_gbs=bandwidth,
        usable_gb=usable_gb,
        thermal_state=thermal,
        os_version=os_ver,
    )


def print_profile(hw: HardwareProfile):
    fits = model_fit_table(hw.memory_gb, hw.usable_gb)

    print(f"\n{'=' * 60}")
    print(f"  🖥  Hardware Profile")
    print(f"{'=' * 60}")
    print(f"  Chip       : {hw.chip_name}")
    print(f"  Generation : M{hw.chip_generation}")
    print(f"  CPU cores  : {hw.cpu_cores}")
    print(f"  GPU cores  : {hw.gpu_cores}")
    print(f"  Memory     : {hw.memory_gb} GB unified")
    print(f"  Bandwidth  : {hw.bandwidth_gbs} GB/s")
    print(f"  Usable     : {hw.usable_gb} GB (~75% for models)")
    print(f"  Thermal    : {hw.thermal_state}")
    print(f"  macOS      : {hw.os_version}")
    print(f"\n  📦 Model Fit Table:")
    print(f"  {'Model':<18} {'Size':>6}  {'Remaining':>10}  Status")
    print(f"  {'─' * 55}")
    for m in fits:
        print(
            f"  {m['name']:<18} {m['size_gb']:>5.1f}G  {m['remaining_gb']:>+8.1f}G  {m['status']}"
        )
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    hw = profile()
    print_profile(hw)

    # Save for downstream modules
    out = RESULTS_DIR / "hardware_profile.json"
    with open(out, "w") as f:
        json.dump(asdict(hw), f, indent=2)
    print(f"💾 Saved → {out}")
