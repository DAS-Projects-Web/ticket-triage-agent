"""Find a local model server, list its models, read this machine's specs, and suggest settings.

Works on Windows and Linux (incl. Arch) with no extra dependencies.

    python src/discover.py          # print a device + model report
"""
import ctypes
import glob
import os
import platform
import re
import shutil
import subprocess

import requests

# Where to look, in order. LM Studio first, Ollama as a fallback.
CANDIDATE_URLS = [
    "http://localhost:1234/v1",
    "http://127.0.0.1:1234/v1",
    "http://localhost:11434/v1",
]

EMBED_HINTS = ("embed", "embedding", "nomic-bert", "bge-", "e5-", "gte-", "minilm")
SKIP_HINTS = ("rerank", "whisper", "clip", "tts")


# ---------- model server ----------

def _get(url, api_key, timeout):
    r = requests.get(url, timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})
    r.raise_for_status()
    return r.json()


def lmstudio_types(base_url, timeout=2.0):
    """LM Studio's richer API says which models are 'llm' vs 'embeddings'. {} if unavailable."""
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        return {m["id"]: m.get("type", "") for m in _get(f"{root}/api/v0/models", "x", timeout).get("data", [])}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return {}


def list_models(base_url, api_key="lm-studio", timeout=2.0):
    """Return (chat_models, embed_models) a server offers, or None if it isn't reachable."""
    try:
        ids = [m["id"] for m in _get(f"{base_url.rstrip('/')}/models", api_key, timeout).get("data", [])]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None
    types = lmstudio_types(base_url)
    chat, embed = [], []
    for m in ids:
        low = m.lower()
        if any(h in low for h in SKIP_HINTS):
            continue
        is_embed = types.get(m) == "embeddings" or any(h in low for h in EMBED_HINTS)
        (embed if is_embed else chat).append(m)
    return chat, embed


def find_server(preferred=None, api_key="lm-studio"):
    """Return (base_url, chat_models, embed_models) for the first server that answers."""
    urls = ([preferred] if preferred else []) + [u for u in CANDIDATE_URLS if u != preferred]
    for url in urls:
        found = list_models(url, api_key)
        if found is not None:
            return url, found[0], found[1]
    return None, [], []


def param_billions(model_id):
    """Guess parameter count from a model id like 'qwen/qwen3-8b' or 'llama3.2:3b'. None if unknown."""
    m = re.findall(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", model_id.replace("_", "-"))
    return float(m[-1]) if m else None


# ---------- device specs ----------

def _ram_gb():
    try:
        if platform.system() == "Windows":
            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMSTAT()
            stat.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / 1024 ** 3, 1)
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return round(int(line.split()[1]) / 1024 ** 2, 1)
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return round(int(out.stdout.strip()) / 1024 ** 3, 1)
    except Exception:
        pass
    return None


def _nvidia_gpus():
    """[(name, vram_gb)] for NVIDIA GPUs via nvidia-smi (Windows + Linux)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        gpus = []
        for line in out.strip().splitlines():
            name, mem = [x.strip() for x in line.rsplit(",", 1)]
            gpus.append((name, round(float(mem) / 1024, 1)))
        return gpus
    except Exception:
        return []


def _linux_drm_gpus():
    """[(name, vram_gb)] for AMD (and some Intel) GPUs on Linux, read from sysfs. No tools needed.
    Integrated GPUs report a small carve-out (<2 GB) and are skipped: they share system RAM."""
    gpus = []
    for vram_file in sorted(glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_total")):
        try:
            gb = round(int(open(vram_file).read().strip()) / 1024 ** 3, 1)
            dev = os.path.dirname(vram_file)
            vendor = open(os.path.join(dev, "vendor")).read().strip()
            name = {"0x1002": "AMD GPU", "0x8086": "Intel GPU"}.get(vendor, "GPU")
            if gb >= 2:
                gpus.append((name, gb))
        except (OSError, ValueError):
            continue
    return gpus


def _gpus():
    """[(name, vram_gb)] for dedicated GPUs. Empty if none found (CPU / integrated graphics)."""
    gpus = _nvidia_gpus()
    if not gpus and platform.system() == "Linux":
        gpus = _linux_drm_gpus()
    return gpus


def device_report():
    """This machine's specs. DEVICE_RAM_GB / DEVICE_VRAM_GB override detection
    (handy for GPUs that can't be detected, or to plan for another machine)."""
    gpus = _gpus()
    vram = os.getenv("DEVICE_VRAM_GB")
    ram = os.getenv("DEVICE_RAM_GB")
    if vram and not gpus:
        gpus = [("GPU (set by DEVICE_VRAM_GB)", float(vram))]
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_cores": os.cpu_count(),
        "ram_gb": float(ram) if ram else _ram_gb(),
        "gpus": gpus,
        "vram_gb": float(vram) if vram else max((v for _, v in gpus), default=0),
    }


# ---------- recommendations ----------

def approx_gb_needed(billions):
    """Memory for a ~4-bit quantized model plus working room."""
    return billions * 0.65 + 1.5


def recommend(chat_models, embed_models, specs):
    """Pick a chat model and an embedding model that suit this machine.

    Chat: the largest model that comfortably fits in memory, capped at ~14B so a 40-ticket run
    stays quick (triage makes 2-3 calls per ticket). Embeddings: prefer nomic (LM Studio ships it).
    """
    budget = specs.get("vram_gb") or (specs.get("ram_gb") or 8) * 0.6
    gpu = bool(specs.get("vram_gb"))
    cap = 14 if gpu else 9
    sized = [(m, param_billions(m)) for m in chat_models]
    fits = [(m, b) for m, b in sized if b is None or (approx_gb_needed(b) <= budget and b <= cap)] or sized
    known = [x for x in fits if x[1] is not None]
    chat = (max(known, key=lambda x: x[1]) if known else fits[0])[0] if fits else None
    embed = next((m for m in embed_models if "nomic" in m.lower()), embed_models[0] if embed_models else "")
    return {"chat": chat, "embed": embed, "timeout": 300 if gpu else 900,
            "hardware": "GPU" if gpu else "CPU only", "memory_budget_gb": round(budget, 1)}


def main():
    specs = device_report()
    print("Device")
    print(f"  OS:        {specs['os']}")
    print(f"  CPU cores: {specs['cpu_cores']}")
    print(f"  RAM:       {specs['ram_gb']} GB")
    for name, vram in specs["gpus"]:
        print(f"  GPU:       {name} ({vram} GB VRAM)")
    if not specs["gpus"]:
        print("  GPU:       no dedicated GPU detected (LM Studio still runs models on CPU)")
    url, chat, embed = find_server(os.getenv("LLM_BASE_URL"))
    print("\nModel server")
    if not url:
        print("  Not found. Start LM Studio's server (Developer tab -> Start server) and try again.")
        return
    print(f"  Found at {url}")
    print(f"  Chat models: {', '.join(chat) or 'none'}")
    print(f"  Embedding models: {', '.join(embed) or 'none (keyword search will be used)'}")
    pick = recommend(chat, embed, specs)
    print(f"\nSuggested: chat = {pick['chat']}, embeddings = {pick['embed'] or 'keyword search'}, "
          f"timeout = {pick['timeout']}s ({pick['hardware']})")


if __name__ == "__main__":
    main()
