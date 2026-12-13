# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GPU vendor auto-detection and native VRAM/load query.

Detection order (when GPU_TYPE env var is not set):
  1. NVIDIA  - pynvml (requires NVIDIA Container Toolkit utility capability)
  2. AMD     - /sys/class/drm sysfs (requires /sys/class/drm:ro volume mount)
  3. Intel   - same sysfs path, vendor ID 0x8086
  4. None    - no GPU detected / no monitoring access

GPU_TYPE env var always overrides auto-detection when set. Recognized values:
  - "cuda"    NVIDIA / CUDA runtime (device_requests via NVIDIA Container Toolkit)
  - "rocm"    AMD / ROCm runtime (mounts /dev/kfd + /dev/dri, host render/video GIDs)
  - "intel"   Intel Arc / SYCL (mounts /dev/dri, host render/video GIDs)
  - "vulkan"  Generic Vulkan (mounts /dev/dri, host render/video GIDs) - use with
              a Vulkan-enabled llama.cpp image (default: server-vulkan). Never
              auto-detected; opt-in only, because from a PCI vendor ID alone we
              can't tell whether the operator wants Vulkan over ROCm/SYCL.
"""

import ctypes
import fcntl
import glob
import os
import struct
import threading
import time

_lock = threading.Lock()
_detected: str | None = "__unset__"  # sentinel so None means "probed, found nothing"


def detect_gpu_vendor() -> str | None:
    """Probe the host for a GPU vendor. Returns 'cuda', 'rocm', 'intel', or None."""
    # 1. NVIDIA via pynvml (available when toolkit utility capability is present)
    try:
        import pynvml
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() > 0:
            return "cuda"
    except Exception:
        pass

    # 2. AMD / Intel via DRM sysfs (available with /sys/class/drm:ro mount)
    for vendor_file in sorted(glob.glob("/sys/class/drm/card*/device/vendor")):
        try:
            with open(vendor_file) as f:
                vendor_id = f.read().strip().lower()
            if vendor_id == "0x1002":
                return "rocm"
            if vendor_id == "0x8086":
                return "intel"
        except Exception:
            continue

    return None


def get_vendor() -> str | None:
    """Return the effective GPU vendor.

    Checks the GPU type override (Settings, or GPU_TYPE) first, then auto-detects.
    Result is cached after first call.
    """
    global _detected

    # Settings (or GPU_TYPE until it's saved there) override detection. This
    # also runs while config.py is still importing, before storage exists -
    # then only the environment variable can apply.
    try:
        from core.runtime_settings import gpu_type_override
        override = gpu_type_override()
    except Exception:
        override = os.environ.get("GPU_TYPE", "").strip().lower()
    if override:
        return override

    if _detected != "__unset__":
        return _detected

    with _lock:
        if _detected == "__unset__":
            _detected = detect_gpu_vendor()

    return _detected


# ---------------------------------------------------------------------------
# Native query functions
# ---------------------------------------------------------------------------

def query_nvidia_pynvml() -> list[dict] | None:
    """Query NVIDIA GPUs via pynvml. Returns None if pynvml is unavailable."""
    try:
        import pynvml
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                utilization_pct = util.gpu
            except Exception:
                utilization_pct = 0
            try:
                temperature_c = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )
            except Exception:
                temperature_c = None
            gpus.append({
                "index": i,
                "name": name,
                "memory_used_mb": mem.used // (1024 * 1024),
                "memory_total_mb": mem.total // (1024 * 1024),
                "memory_free_mb": mem.free // (1024 * 1024),
                "utilization_pct": utilization_pct,
                "temperature_c": temperature_c,
            })
        return gpus if gpus else None
    except Exception:
        return None


def _read_hwmon_temp_c(device_dir: str) -> int | None:
    """Read GPU edge temperature in C from a DRM device's hwmon sensor.

    The kernel exposes temps under /sys/class/drm/card*/device/hwmon/hwmon*/
    with files like `temp1_input` (millidegrees C) and `temp1_label` ("edge",
    "junction", "mem"). We prefer the `edge` sensor because it's the one
    vendor tools display by default."""
    candidates = []
    for hwmon_dir in glob.glob(os.path.join(device_dir, "hwmon", "hwmon*")):
        for input_file in sorted(glob.glob(os.path.join(hwmon_dir, "temp*_input"))):
            label_file = input_file.replace("_input", "_label")
            label = ""
            try:
                with open(label_file) as f:
                    label = f.read().strip().lower()
            except OSError:
                pass
            try:
                with open(input_file) as f:
                    millideg = int(f.read().strip())
            except (OSError, ValueError):
                continue
            candidates.append((label, millideg // 1000))
    if not candidates:
        return None
    for preferred in ("edge", ""):
        for label, temp in candidates:
            if label == preferred:
                return temp
    return candidates[0][1]


# ---------------------------------------------------------------------------
# Intel xe driver (Arc B-series / Battlemage, and Lunar Lake and newer)
# ---------------------------------------------------------------------------
# xe has no sysfs files for VRAM or load (AMD's mem_info_vram_* and
# gpu_busy_percent don't exist there). VRAM comes from the driver's
# DRM_IOCTL_XE_DEVICE_QUERY (MEM_REGIONS) on the card's render node, so the
# llamaMan container needs /dev/dri (and CAP_PERFMON on kernels before 6.18);
# without them VRAM stays 0 as before. Load
# comes from the render GT's idle residency counter in sysfs.
#
# Both the ioctl and the idle counter take a runtime-PM reference, which
# would wake a suspended card on every poll. A card whose runtime_status is
# "suspended" is idle by definition, so we report 0% and the last VRAM
# figures instead of touching it.

# _IOWR('d', DRM_COMMAND_BASE + DRM_XE_DEVICE_QUERY, struct drm_xe_device_query)
_XE_IOCTL_DEVICE_QUERY = 0xC0286440
_XE_QUERY_MEM_REGIONS = 1
_XE_MEM_CLASS_VRAM = 1
_XE_DEVICE_QUERY = struct.Struct("=QIIQ16x")   # extensions, query, size, data, reserved[2]
_XE_MEM_REGION = struct.Struct("=HHIQQQQ48x")  # class, instance, min_page, total, used, cpu_vis, cpu_vis_used, reserved[6]
_XE_MIN_SAMPLE_S = 1.0
_DRM_CLASS_DIR = "/sys/class/drm"
_DEV_DRI_DIR = "/dev/dri"

_xe_lock = threading.Lock()
_xe_idle_samples: dict[str, tuple[float, int]] = {}  # gtidle dir -> (monotonic s, idle ms)
_xe_last: dict[str, dict] = {}                         # device dir -> {"busy", "vram", "at"}


def _driver_name(device_dir: str) -> str:
    try:
        return os.path.basename(os.readlink(os.path.join(device_dir, "driver")))
    except OSError:
        return ""


def _runtime_suspended(device_dir: str) -> bool:
    try:
        with open(os.path.join(device_dir, "power", "runtime_status")) as f:
            return f.read().strip() == "suspended"
    except OSError:
        return False


def _xe_render_node(device_dir: str) -> str | None:
    try:
        names = sorted(n for n in os.listdir(os.path.join(device_dir, "drm")) if n.startswith("renderD"))
    except OSError:
        return None
    for name in names:
        path = os.path.join(_DEV_DRI_DIR, name)
        if os.path.exists(path):
            return path
    return None


def _xe_query_vram(render_node: str) -> tuple[int, int] | None:
    """(total, used) bytes of the card's VRAM regions, or None if the query fails."""
    try:
        fd = os.open(render_node, os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        # First call with size 0: the driver fills in the reply size.
        q = bytearray(_XE_DEVICE_QUERY.pack(0, _XE_QUERY_MEM_REGIONS, 0, 0))
        fcntl.ioctl(fd, _XE_IOCTL_DEVICE_QUERY, q, True)
        size = _XE_DEVICE_QUERY.unpack(q)[2]
        if size < 8:
            return None
        buf = ctypes.create_string_buffer(size)
        q = bytearray(_XE_DEVICE_QUERY.pack(0, _XE_QUERY_MEM_REGIONS, size, ctypes.addressof(buf)))
        fcntl.ioctl(fd, _XE_IOCTL_DEVICE_QUERY, q, True)
        raw = buf.raw
        (count,) = struct.unpack_from("=I", raw, 0)
        total = used = 0
        for i in range(count):
            offset = 8 + i * _XE_MEM_REGION.size
            if offset + _XE_MEM_REGION.size > len(raw):
                break
            mem_class, _, _, region_total, region_used, _, _ = _XE_MEM_REGION.unpack_from(raw, offset)
            if mem_class == _XE_MEM_CLASS_VRAM:
                total += region_total
                used += region_used
        # Before kernel 6.18 the driver only fills in "used" for CAP_PERFMON,
        # leaving 0. Real use is never 0 (the driver keeps its own buffers in
        # VRAM), and a total with 0 used would tell eager wake the whole card
        # is free, so treat it as unknown.
        return (total, used) if total and used else None
    except OSError:
        return None
    finally:
        os.close(fd)


def _xe_busy_pct(device_dir: str, now: float) -> int | None:
    """Busy % of the render/compute GT since the previous sample, from
    tile*/gt*/gtidle/idle_residency_ms. None on the first sample."""
    gtidle_dirs = sorted(glob.glob(os.path.join(device_dir, "tile*", "gt*", "gtidle")))
    render = []
    for d in gtidle_dirs:
        try:
            with open(os.path.join(d, "name")) as f:
                if f.read().strip().endswith("-rc"):
                    render.append(d)
        except OSError:
            continue
    busiest = None
    for d in render or gtidle_dirs:
        try:
            with open(os.path.join(d, "idle_residency_ms")) as f:
                idle_ms = int(f.read().strip())
        except (OSError, ValueError):
            continue
        prev = _xe_idle_samples.get(d)
        _xe_idle_samples[d] = (now, idle_ms)
        if prev is None:
            continue
        wall_ms = (now - prev[0]) * 1000
        if wall_ms <= 0:
            continue
        pct = round(100 * (1 - (idle_ms - prev[1]) / wall_ms))
        pct = min(max(pct, 0), 100)
        busiest = pct if busiest is None else max(busiest, pct)
    return busiest


def _read_xe_stats(device_dir: str) -> tuple[int, int, int]:
    """(vram_used, vram_total, utilization_pct) for an xe card; 0 where unknown."""
    with _xe_lock:
        last = _xe_last.setdefault(device_dir, {"busy": 0, "vram": None, "at": None})
        if _runtime_suspended(device_dir):
            last["busy"] = 0
        else:
            now = time.monotonic()
            # Several callers poll query_gpus(); back-to-back calls reuse the
            # last figure rather than computing load over a few milliseconds.
            if last["at"] is None or now - last["at"] >= _XE_MIN_SAMPLE_S:
                busy = _xe_busy_pct(device_dir, now)
                if busy is not None:
                    last["busy"] = busy
                node = _xe_render_node(device_dir)
                vram = _xe_query_vram(node) if node else None
                if vram is not None:
                    last["vram"] = vram
                last["at"] = now
        total, used = last["vram"] or (0, 0)
        return used, total, last["busy"]


# Names for Intel's discrete Arc cards, by PCI device ID. Intel's sysfs has no
# product_name (AMD's has), and the pci.ids in Debian images lags new cards: it
# calls the Arc Pro B50 "Intel Graphics". These are the DG2 and Battlemage entries
# of pci.ids 2026.10.01, without the generic "Arc Xe Graphics" ones. Any other
# Intel card keeps the name "Intel GPU".
_INTEL_ARC_NAMES = {
    0x5690: "Intel Arc A770M",
    0x5691: "Intel Arc A730M",
    0x5692: "Intel Arc A550M",
    0x5693: "Intel Arc A370M",
    0x5694: "Intel Arc A350M",
    0x5696: "Intel Arc A570M",
    0x5697: "Intel Arc A530M",
    0x56a0: "Intel Arc A770",
    0x56a1: "Intel Arc A750",
    0x56a2: "Intel Arc A580",
    0x56a5: "Intel Arc A380",
    0x56a6: "Intel Arc A310",
    0x56b0: "Intel Arc Pro A30M",
    0x56b1: "Intel Arc Pro A40/A50",
    0x56b2: "Intel Arc Pro A60M",
    0x56b3: "Intel Arc Pro A60",
    0x56ba: "Intel Arc A380E",
    0x56bb: "Intel Arc A310E",
    0x56bc: "Intel Arc A370E",
    0x56bd: "Intel Arc A350E",
    0x56be: "Intel Arc A750E",
    0x56bf: "Intel Arc A580E",
    0xe20b: "Intel Arc B580",
    0xe20c: "Intel Arc B570",
    0xe211: "Intel Arc Pro B60",
    0xe212: "Intel Arc Pro B50",
    0xe222: "Intel Arc Pro B65",
    0xe223: "Intel Arc Pro B70",
}


def _intel_card_name(device_dir: str) -> str | None:
    try:
        with open(os.path.join(device_dir, "device")) as f:
            return _INTEL_ARC_NAMES.get(int(f.read().strip(), 16))
    except (OSError, ValueError):
        return None


def _read_drm_sysfs(vendor_filter: str) -> list[dict] | None:
    """Read GPU info from /sys/class/drm for AMD (0x1002) or Intel (0x8086)."""
    cards = sorted(glob.glob(os.path.join(_DRM_CLASS_DIR, "card*", "device", "vendor")))
    gpus = []
    for vendor_file in cards:
        try:
            with open(vendor_file) as f:
                vid = f.read().strip().lower()
            if vid != vendor_filter:
                continue
        except Exception:
            continue

        device_dir = os.path.dirname(vendor_file)
        index = len(gpus)

        def _read(filename: str, default="") -> str:
            try:
                with open(os.path.join(device_dir, filename)) as f:
                    return f.read().strip()
            except Exception:
                return default

        # Product name - AMD has "product_name"; Intel has none, so look up its PCI id
        name = _read("product_name") or _read("label") or (
            "AMD GPU" if vendor_filter == "0x1002"
            else _intel_card_name(device_dir) or "Intel GPU"
        )

        if vendor_filter == "0x8086" and _driver_name(device_dir) == "xe":
            vram_used, vram_total, utilization_pct = _read_xe_stats(device_dir)
        else:
            try:
                vram_used = int(_read("mem_info_vram_used", "0"))
                vram_total = int(_read("mem_info_vram_total", "0"))
            except ValueError:
                continue
            try:
                utilization_pct = int(_read("gpu_busy_percent", "0"))
            except ValueError:
                utilization_pct = 0

        vram_used_mb = vram_used // (1024 * 1024)
        vram_total_mb = vram_total // (1024 * 1024)

        gpus.append({
            "index": index,
            "name": name,
            "memory_used_mb": vram_used_mb,
            "memory_total_mb": vram_total_mb,
            "memory_free_mb": max(vram_total_mb - vram_used_mb, 0),
            "utilization_pct": utilization_pct,
            "temperature_c": _read_hwmon_temp_c(device_dir),
        })

    return gpus if gpus else None


def query_amd_sysfs() -> list[dict] | None:
    """Query AMD GPUs via /sys/class/drm sysfs. Returns None if unavailable."""
    return _read_drm_sysfs("0x1002")


def query_intel_sysfs() -> list[dict] | None:
    """Query Intel Arc GPUs via /sys/class/drm sysfs. Returns None if unavailable."""
    return _read_drm_sysfs("0x8086")


def query_gpus() -> list[dict] | None:
    """Query GPUs natively using the detected vendor. Returns None if unavailable."""
    vendor = get_vendor()
    if vendor == "cuda":
        return query_nvidia_pynvml()
    if vendor == "rocm":
        return query_amd_sysfs()
    if vendor == "intel":
        return query_intel_sysfs()
    if vendor == "vulkan":
        # Vulkan is a runtime, not a hardware vendor - the physical device is
        # still AMD or Intel (or NVIDIA, though there NVML gives us more). We
        # try AMD sysfs first because that's the primary use case (RDNA users
        # falling back off ROCm), then Intel; a Vulkan-on-NVIDIA host will
        # simply report no GPU stats here, which is honest.
        return query_amd_sysfs() or query_intel_sysfs() or query_nvidia_pynvml()
    return None


# ---------------------------------------------------------------------------
# Host GID resolution for /dev/dri passthrough
# ---------------------------------------------------------------------------

def resolve_render_gids(dri_dir: str = "/dev/dri") -> list[int]:
    """Return numeric host GIDs owning the DRM render/card device nodes.

    Docker's group_add accepts either group names or numeric GIDs. Names are
    resolved against the *container's* /etc/group at start, so passing
    "render" fails on any image whose /etc/group happens not to define that
    entry (which is exactly what happens with some Vulkan builds of the
    upstream llama.cpp image, and is what issue #85 hit). Numeric GIDs skip
    the name lookup entirely: the container process is given supplementary
    membership at those IDs and the kernel's /dev/dri permission check
    matches directly against the host device-node ownership.

    We read both renderD* (typically the `render` group) and card* (typically
    `video`) so both classes of node are usable inside the container.

    Returns [] when /dev/dri is not visible from where llamaman runs - e.g.
    llamaman itself in a container that didn't get /dev/dri mounted - and
    callers then fall back to the name-based ["video", "render"] default.
    """
    gids: set[int] = set()
    for pattern in ("renderD*", "card*"):
        for path in glob.glob(os.path.join(dri_dir, pattern)):
            try:
                gids.add(os.stat(path).st_gid)
            except OSError:
                continue
    return sorted(gids)


def detected_vendor() -> str | None:
    """What auto-detection found, ignoring any override (for the Settings UI)."""
    global _detected
    if _detected == "__unset__":
        with _lock:
            if _detected == "__unset__":
                _detected = detect_gpu_vendor()
    return _detected
