# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""GPU vendor auto-detection and native VRAM/load query.

Detection order (when GPU_TYPE env var is not set):
  1. NVIDIA  - pynvml (requires NVIDIA Container Toolkit utility capability)
  2. AMD     - /sys/class/drm sysfs (requires /sys/class/drm:ro volume mount)
  3. Intel   - same sysfs path, vendor ID 0x8086, for load and temperature;
               the driver's memory query on /dev/dri for VRAM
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
import functools
import glob
import logging
import os
import struct
import threading
import time

logger = logging.getLogger("llamaman")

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
# Intel (xe and i915 drivers)
# ---------------------------------------------------------------------------
# Intel's drivers have none of AMD's sysfs files (mem_info_vram_*,
# gpu_busy_percent), and no sysfs file for VRAM at all.
#
#   VRAM  The driver's memory-region query on the card's render node, so the
#         llamaMan container needs /dev/dri. Drivers only report how much is
#         in use to a process with CAP_PERFMON: i915 always, xe before kernel
#         6.18. Without either, VRAM stays 0 as before.
#   Load  The share of time the render GT was out of its idle state (RC6)
#         since the previous poll, from a residency counter in sysfs. This is
#         "awake" time, not engine time: light but constant work reads higher
#         than in tools that count engine cycles, which need more privileges.
#
# Both reads take a runtime-PM reference, which would wake a suspended card on
# every poll. A card whose runtime_status is "suspended" is idle by
# definition, so we report 0% and the last VRAM figures instead of touching it.
#
# On i915 the load read also restarts the card's autosuspend countdown (10 s),
# longer than llamaMan polls (5 s), so an idle card would never get to suspend.
# After an idle reading we wait the countdown out before reading load again.

# _IOWR('d', DRM_COMMAND_BASE + DRM_XE_DEVICE_QUERY, struct drm_xe_device_query)
_XE_IOCTL_DEVICE_QUERY = 0xC0286440
_XE_QUERY_MEM_REGIONS = 1
_XE_MEM_CLASS_VRAM = 1
_XE_DEVICE_QUERY = struct.Struct("=QIIQ16x")   # extensions, query, size, data, reserved[2]
_XE_MEM_REGION = struct.Struct("=HHIQQQQ48x")  # class, instance, min_page, total, used, cpu_vis, cpu_vis_used, reserved[6]

# _IOWR('d', DRM_COMMAND_BASE + DRM_I915_QUERY, struct drm_i915_query)
_I915_IOCTL_QUERY = 0xC0106479
_I915_QUERY_MEMORY_REGIONS = 4
_I915_MEM_CLASS_DEVICE = 1
_I915_QUERY = struct.Struct("=IIQ")             # num_items, flags, items_ptr
_I915_QUERY_ITEM = struct.Struct("=QiIQ")       # query_id, length, flags, data_ptr
_I915_REGIONS_HEADER = 16                       # num_regions, rsvd[3]
_I915_MEM_REGION = struct.Struct("=HHIQQ64x")   # class, instance, rsvd0, probed, unallocated, rsvd1[8]

_INTEL_MIN_SAMPLE_S = 1.0
_I915_IDLE_PCT = 2                # a load reading at or below this counts as idle
_I915_SUSPEND_MARGIN_S = 1.0      # on top of the card's autosuspend delay
_DRM_CLASS_DIR = "/sys/class/drm"
_DEV_DRI_DIR = "/dev/dri"
_PCI_IDS_PATHS = ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids")

_intel_lock = threading.Lock()
_intel_idle_samples: dict[str, tuple[float, int]] = {}  # counter file -> (monotonic s, idle ms)
_intel_last: dict[str, dict] = {}                         # device dir -> {"busy", "vram", "why", "note", "at", "load_at"}
_intel_hinted: set[tuple[str, str]] = set()               # (device dir, reason) already logged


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


def _autosuspend_delay_s(device_dir: str) -> float | None:
    """How long the card stays awake after its last use before it runtime-suspends.
    None if it doesn't runtime-suspend. Reading these files doesn't wake the card."""
    power = os.path.join(device_dir, "power")
    try:
        with open(os.path.join(power, "control")) as f:
            if f.read().strip() != "auto":
                return None  # "on": runtime PM is off for this card
        with open(os.path.join(power, "autosuspend_delay_ms")) as f:
            delay_ms = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return delay_ms / 1000 if delay_ms >= 0 else None  # negative: never suspends


def _render_node(device_dir: str) -> str | None:
    try:
        names = sorted(n for n in os.listdir(os.path.join(device_dir, "drm")) if n.startswith("renderD"))
    except OSError:
        return None
    for name in names:
        path = os.path.join(_DEV_DRI_DIR, name)
        if os.path.exists(path):
            return path
    return None


def _ioctl(fd: int, request: int, arg: bytearray) -> None:
    import fcntl  # POSIX only; imported here so this module still loads elsewhere
    fcntl.ioctl(fd, request, arg, True)


def _xe_vram(fd: int) -> tuple[int, int] | None:
    """(total, used) bytes over the card's VRAM regions, as xe reports them."""
    # First call with size 0: the driver fills in the reply size.
    q = bytearray(_XE_DEVICE_QUERY.pack(0, _XE_QUERY_MEM_REGIONS, 0, 0))
    _ioctl(fd, _XE_IOCTL_DEVICE_QUERY, q)
    size = _XE_DEVICE_QUERY.unpack(q)[2]
    if size < 8:
        return None
    buf = ctypes.create_string_buffer(size)
    q = bytearray(_XE_DEVICE_QUERY.pack(0, _XE_QUERY_MEM_REGIONS, size, ctypes.addressof(buf)))
    _ioctl(fd, _XE_IOCTL_DEVICE_QUERY, q)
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
    return total, used


def _i915_vram(fd: int) -> tuple[int, int] | None:
    """(total, used) bytes over the card's device-memory regions, as i915 reports them."""
    # First call with length 0: the driver fills in the reply length (or -errno).
    item = ctypes.create_string_buffer(
        _I915_QUERY_ITEM.pack(_I915_QUERY_MEMORY_REGIONS, 0, 0, 0), _I915_QUERY_ITEM.size)
    q = bytearray(_I915_QUERY.pack(1, 0, ctypes.addressof(item)))
    _ioctl(fd, _I915_IOCTL_QUERY, q)
    length = _I915_QUERY_ITEM.unpack(item.raw)[1]
    if length < _I915_REGIONS_HEADER:
        return None
    buf = ctypes.create_string_buffer(length)
    item.raw = _I915_QUERY_ITEM.pack(_I915_QUERY_MEMORY_REGIONS, length, 0, ctypes.addressof(buf))
    _ioctl(fd, _I915_IOCTL_QUERY, q)
    if _I915_QUERY_ITEM.unpack(item.raw)[1] < _I915_REGIONS_HEADER:
        return None
    raw = buf.raw
    (count,) = struct.unpack_from("=I", raw, 0)
    total = used = 0
    for i in range(count):
        offset = _I915_REGIONS_HEADER + i * _I915_MEM_REGION.size
        if offset + _I915_MEM_REGION.size > len(raw):
            break
        mem_class, _, _, probed, unallocated = _I915_MEM_REGION.unpack_from(raw, offset)
        if mem_class == _I915_MEM_CLASS_DEVICE:
            total += probed
            used += max(probed - unallocated, 0)
    return total, used


def _intel_query_vram(driver: str, render_node: str) -> tuple[tuple[int, int] | None, str]:
    """((total, used) bytes of VRAM or None, why not: "" | "error" | "no-access" | "perfmon")."""
    try:
        fd = os.open(render_node, os.O_RDWR | os.O_CLOEXEC)
    except PermissionError:
        # EACCES / EPERM: the node is there but the container isn't allowed to
        # use it, e.g. /dev/dri bind-mounted as a volume, not passed as a device.
        return None, "no-access"
    except OSError:
        return None, "error"
    try:
        vram = _i915_vram(fd) if driver == "i915" else _xe_vram(fd)
    except (OSError, ImportError, struct.error):
        return None, "error"
    finally:
        os.close(fd)
    if not vram or not vram[0]:
        return None, ""  # no VRAM of its own (an integrated GPU)
    # Without CAP_PERFMON the driver hides how much is in use and reports 0.
    # Real use is never 0 (the driver keeps its own buffers in VRAM), and a
    # total with 0 used would tell eager wake the whole card is free, so
    # treat that as unknown.
    return (vram, "") if vram[1] else (None, "perfmon")


# VRAM on Intel needs setup the user does by hand. When that's what is
# missing, the card carries this sentence as "memory_note" (the dashboard shows
# it in place of a misleading 0.0 / 0.0 GB) and the log has it once per card.
_INTEL_VRAM_NOTES = {
    "no-device": "VRAM isn't shown because llamaMan can't see /dev/dri. "
                 "Pass /dev/dri to the llamaMan container to show it.",
    "no-access": "VRAM isn't shown because llamaMan isn't allowed to open /dev/dri. "
                 "Pass it to the container as a device, not a volume "
                 "(compose: devices: [/dev/dri:/dev/dri], docker run: --device /dev/dri), "
                 "or outside Docker add the user to the render group.",
    "perfmon": "VRAM isn't shown because the driver hides VRAM use without CAP_PERFMON. "
               "Add it to the llamaMan container to show it "
               "(compose: cap_add: [PERFMON], docker run: --cap-add=PERFMON).",
}


def _intel_vram_note(device_dir: str, reason: str) -> str:
    """The note for why VRAM isn't shown ("" if there's nothing the user can do),
    logged the first time it applies to a card."""
    note = _INTEL_VRAM_NOTES.get(reason, "")
    if note and (device_dir, reason) not in _intel_hinted:
        _intel_hinted.add((device_dir, reason))
        logger.info("%s: %s", _intel_card_name(device_dir) or "Intel GPU", note)
    return note


def _intel_idle_counters(device_dir: str, driver: str) -> list[tuple[str, int]]:
    """[(counter file, wrap)] - the render GT's idle residency counters in ms.
    `wrap` is the value the counter wraps at, 0 if it doesn't."""
    if driver == "xe":
        dirs = sorted(glob.glob(os.path.join(device_dir, "tile*", "gt*", "gtidle")))
        render = []
        for d in dirs:
            try:
                with open(os.path.join(d, "name")) as f:
                    if f.read().strip().endswith("-rc"):  # "gt0-rc" render, "gt1-mc" media
                        render.append(d)
            except OSError:
                continue
        return [(os.path.join(d, "idle_residency_ms"), 0) for d in render or dirs]
    # i915: gt0 is the render GT; kernels before 5.18 only have the per-card file.
    card = os.path.join(device_dir, "drm", "card*")
    for pattern in (os.path.join(card, "gt", "gt0", "rc6_residency_ms"),
                    os.path.join(card, "power", "rc6_residency_ms")):
        found = sorted(glob.glob(pattern))
        if found:
            return [(found[0], 1 << 32)]  # a 32-bit counter: wraps after about 49 days
    return []


def _intel_busy_pct(counters: list[tuple[str, int]], now: float) -> int | None:
    """Busy % since the previous sample. None on the first sample."""
    busiest = None
    for path, wrap in counters:
        try:
            with open(path) as f:
                idle_ms = int(f.read().strip())
        except (OSError, ValueError):
            continue
        prev = _intel_idle_samples.get(path)
        _intel_idle_samples[path] = (now, idle_ms)
        if prev is None:
            continue
        wall_ms = (now - prev[0]) * 1000
        if wall_ms <= 0:
            continue
        idle_delta = idle_ms - prev[1]
        if idle_delta < 0 and wrap:
            idle_delta += wrap
        pct = min(max(round(100 * (1 - idle_delta / wall_ms)), 0), 100)
        busiest = pct if busiest is None else max(busiest, pct)
    return busiest


def _intel_load_due(device_dir: str, driver: str, last: dict, now: float) -> bool:
    """Whether to read the load counter on this poll. On i915, after an idle
    reading, not until the card's autosuspend delay has passed: each read
    restarts that countdown. The card then suspends and the runtime_status
    check takes over until work wakes it. xe suspends after 1 s, between polls."""
    if driver != "i915" or last["load_at"] is None or last["busy"] > _I915_IDLE_PCT:
        return True
    delay = _autosuspend_delay_s(device_dir)
    return delay is None or now - last["load_at"] >= delay + _I915_SUSPEND_MARGIN_S


def _read_intel_stats(device_dir: str, driver: str) -> tuple[int, int, int, str, bool]:
    """(vram_used, vram_total, utilization_pct, vram_note, vram_unknown) for an
    Intel card; 0 where unknown, and a note when the user can do something about
    the VRAM. vram_unknown tells a card we can't read from one without VRAM of its
    own (an integrated GPU), which also reports 0."""
    with _intel_lock:
        last = _intel_last.setdefault(device_dir, {
            "busy": 0, "vram": None, "why": "unread", "note": "", "at": None, "load_at": None})
        if _runtime_suspended(device_dir):
            last["busy"] = 0
        else:
            now = time.monotonic()
            # Several callers poll query_gpus(); back-to-back calls reuse the
            # last figure rather than computing load over a few milliseconds.
            if last["at"] is None or now - last["at"] >= _INTEL_MIN_SAMPLE_S:
                if _intel_load_due(device_dir, driver, last, now):
                    busy = _intel_busy_pct(_intel_idle_counters(device_dir, driver), now)
                    if busy is not None:  # None: the first sample, no reading yet
                        last["busy"] = busy
                        last["load_at"] = now
                node = _render_node(device_dir)
                # A failed read clears the figure: better unknown than stale.
                last["vram"], last["why"] = _intel_query_vram(driver, node) if node else (None, "no-device")
                last["note"] = _intel_vram_note(device_dir, last["why"])
                last["at"] = now
        total, used = last["vram"] or (0, 0)
        return used, total, last["busy"], last["note"], last["vram"] is None and last["why"] != ""


# Names for Intel's Arc GPUs, by PCI device ID. Intel's sysfs has no product_name
# (AMD's has), and the pci.ids in Debian images lags new cards: it calls the Arc
# Pro B50 "Intel Graphics". These are the Arc entries of pci.ids 2026.10.01,
# without the generic "Arc Xe Graphics" ones. A card that isn't here is looked up
# in the system's pci.ids if there is one, and is "Intel GPU" otherwise.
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
    0x64a0: "Intel Arc Graphics 130V/140V",
    0x7d51: "Intel Arc Pro 130T/140T",
    0x7d55: "Intel Arc Graphics",
    0xb080: "Intel Arc B390",
    0xb081: "Intel Arc B370",
    0xb082: "Intel Arc B390",
    0xb083: "Intel Arc B370",
    0xb084: "Intel Arc Pro B390",
    0xb085: "Intel Arc Pro B370",
    0xb086: "Intel Arc Pro B390",
    0xb087: "Intel Arc Pro B370",
    0xe20b: "Intel Arc B580",
    0xe20c: "Intel Arc B570",
    0xe211: "Intel Arc Pro B60",
    0xe212: "Intel Arc Pro B50",
    0xe222: "Intel Arc Pro B65",
    0xe223: "Intel Arc Pro B70",
}


@functools.lru_cache(maxsize=64)
def _pci_ids_name(vendor: str, device: str) -> str | None:
    """The device's name in the system's pci.ids, e.g. "Battlemage G21 [Arc Pro B50]"."""
    for path in _PCI_IDS_PATHS:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                in_vendor = False
                for line in f:
                    if line.startswith("#") or not line.strip():
                        continue
                    if not line.startswith("\t"):
                        if in_vendor:
                            break  # past this vendor's devices
                        in_vendor = line[:4].lower() == vendor
                    elif in_vendor and not line.startswith("\t\t") and line[1:5].lower() == device:
                        return line[5:].strip() or None
        except OSError:
            continue
    return None


def _pci_ids_card_name(vendor: str, device: int, brand: str) -> str | None:
    """The card's marketing name from the system's pci.ids, starting with `brand`."""
    name = _pci_ids_name(vendor, f"{device:04x}")
    if not name:
        return None
    # "Battlemage G21 [Arc Pro B50]" -> the marketing name in the brackets
    if name.endswith("]") and "[" in name:
        name = name[name.rindex("[") + 1:-1].strip()
    return name if name.lower().startswith(brand.lower()) else f"{brand} {name}"


def _read_hex(device_dir: str, filename: str) -> int | None:
    try:
        with open(os.path.join(device_dir, filename)) as f:
            return int(f.read().strip(), 16)
    except (OSError, ValueError):
        return None


def _intel_card_name(device_dir: str) -> str | None:
    device = _read_hex(device_dir, "device")
    if device is None:
        return None
    if device in _INTEL_ARC_NAMES:
        return _INTEL_ARC_NAMES[device]
    return _pci_ids_card_name("8086", device, "Intel")


# AMD's sysfs has product_name on some cards only, so the rest are named from
# libdrm's amdgpu.ids: device ID and revision -> name, e.g. "7550, C0" ->
# "AMD Radeon RX 9070 XT" (C2 is the 9070 GRE, C3 the 9070). The host's copy is
# read first if it is mounted, then the copy shipped in core/hwdata (libdrm
# 2.4.134), so a card missing from an older host copy is still found (#172).
# To update the shipped copy, take data/amdgpu.ids from libdrm
# (gitlab.freedesktop.org/mesa/drm), or /usr/share/libdrm/amdgpu.ids from a
# current distro.
_AMDGPU_IDS_PATHS = ("/usr/share/libdrm/amdgpu.ids",
                     os.path.join(os.path.dirname(os.path.abspath(__file__)), "hwdata", "amdgpu.ids"))


def _amdgpu_ids_entries(path: str, device: str) -> list[tuple[str, str]] | None:
    """(revision, name) for every line of one amdgpu.ids listing `device`
    ("7550"), or None when the file can't be read."""
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                # "7550,\tC0,\tAMD Radeon RX 9070 XT"; comments and the
                # version line don't split into a matching ID.
                parts = [p.strip() for p in line.split(",", 2)]
                if len(parts) == 3 and parts[0].upper() == device and parts[2]:
                    out.append((parts[1].upper(), parts[2]))
    except OSError:
        return None
    return out


@functools.lru_cache(maxsize=64)
def _amdgpu_ids_name(device: str, revision: str | None) -> str | None:
    """The name amdgpu.ids gives a device ID and revision ("7550", "C0").

    A revision it doesn't list (or no revision file) still gets the device's
    name when every revision listed for that ID has the same one: chips of
    one ID are often sold under one name, and the list doesn't have every
    revision (#196). When the revisions are different cards - 7550 is the
    RX 9070 XT, 9070 or 9070 GRE - nothing is guessed."""
    per_file = [e for e in (_amdgpu_ids_entries(p, device) for p in _AMDGPU_IDS_PATHS)
                if e is not None]
    for entries in per_file:
        for rev, name in entries:
            if rev == revision:
                return name
    # The first copy that lists the ID decides: the host's, then the shipped.
    for entries in per_file:
        if entries:
            names = {name for _, name in entries}
            return names.pop() if len(names) == 1 else None
    return None


# Integrated GPUs missing from amdgpu.ids altogether, named as pci.ids
# 2026.12.19 names them: the Docker image ships no pci.ids, and a distro's
# lags (Debian's calls Granite Ridge "Radeon Graphics"). Read before the
# system's pci.ids, like _INTEL_ARC_NAMES.
_AMD_EXTRA_NAMES = {
    0x13C0: "AMD Radeon 610M",  # Granite Ridge: Ryzen 9000 desktop (#196)
}


def _amd_card_name(device_dir: str) -> str | None:
    """The card's name from amdgpu.ids, else the few integrated GPUs named
    above, else the system's pci.ids (#172, #196)."""
    device = _read_hex(device_dir, "device")
    if device is None:
        return None
    revision = _read_hex(device_dir, "revision")
    name = _amdgpu_ids_name(f"{device:04X}", None if revision is None else f"{revision:02X}")
    if name:
        return name
    if device in _AMD_EXTRA_NAMES:
        return _AMD_EXTRA_NAMES[device]
    return _pci_ids_card_name("1002", device, "AMD")


def _drm_card_dirs(vendor_filter: str) -> list[str]:
    """The vendor's cards under /sys/class/drm (their PCI device dirs), in the
    order that numbers them: GPU 0 is the first. GPU stats and GPU selection
    both count from this list, so the numbers on the dashboard are the ones an
    instance's GPU Devices picks."""
    dirs = []
    for vendor_file in sorted(glob.glob(os.path.join(_DRM_CLASS_DIR, "card*", "device", "vendor"))):
        try:
            with open(vendor_file) as f:
                if f.read().strip().lower() != vendor_filter:
                    continue
        except OSError:
            continue
        dirs.append(os.path.dirname(vendor_file))
    return dirs


def dri_nodes(vendor: str | None, indices: list[int]) -> list[str] | None:
    """The host's /dev/dri card and render nodes of the GPUs numbered `indices`,
    for passing only those GPUs to a container (#171). Intel (SYCL) and Vulkan
    have no visible-devices variable numbered like our GPUs, so the container
    gets just these nodes instead of all of /dev/dri.

    The numbering is query_gpus()'s for this vendor: Intel cards for "intel";
    AMD cards for "vulkan", or Intel cards on a host without AMD ones. None if
    there are no such cards to list (no /sys/class/drm mount). Raises
    ValueError for a number that isn't one of the cards."""
    if vendor == "intel":
        cards = _drm_card_dirs("0x8086")
    elif vendor == "vulkan":
        cards = _drm_card_dirs("0x1002") or _drm_card_dirs("0x8086")
    else:
        return None
    if not cards:
        return None
    missing = [i for i in indices if not 0 <= i < len(cards)]
    if missing:
        have = "GPU 0" if len(cards) == 1 else f"GPUs 0-{len(cards) - 1}"
        raise ValueError(f"GPU {', '.join(map(str, missing))} isn't on this node (it has {have})")
    nodes = []
    for i in dict.fromkeys(indices):  # in order, without repeats
        try:
            names = sorted(n for n in os.listdir(os.path.join(cards[i], "drm"))
                           if n.startswith(("card", "renderD")))
        except OSError:
            names = []
        if not names:
            raise ValueError(f"GPU {i} has no device node in /dev/dri")
        nodes += [f"/dev/dri/{n}" for n in names]  # host paths, for Docker
    return nodes


def _read_drm_sysfs(vendor_filter: str) -> list[dict] | None:
    """Read GPU info from /sys/class/drm for AMD (0x1002) or Intel (0x8086)."""
    gpus = []
    for device_dir in _drm_card_dirs(vendor_filter):
        index = len(gpus)

        def _read(filename: str, default="") -> str:
            try:
                with open(os.path.join(device_dir, filename)) as f:
                    return f.read().strip()
            except Exception:
                return default

        # Product name - some AMD cards have "product_name"; the rest of AMD's,
        # and Intel's, are looked up by PCI ID
        name = _read("product_name") or _read("label") or (
            (_amd_card_name(device_dir) or "AMD GPU") if vendor_filter == "0x1002"
            else (_intel_card_name(device_dir) or "Intel GPU")
        )

        driver = _driver_name(device_dir) if vendor_filter == "0x8086" else ""
        if driver in ("xe", "i915"):
            vram_used, vram_total, utilization_pct, vram_note, vram_unknown = \
                _read_intel_stats(device_dir, driver)
        else:
            vram_note, vram_unknown = "", False
            try:
                vram_used = int(_read("mem_info_vram_used", "0"))
                vram_total = int(_read("mem_info_vram_total", "0"))
            except ValueError:
                # Still listed: skipping the card would renumber the ones after it.
                vram_used = vram_total = 0
            try:
                utilization_pct = int(_read("gpu_busy_percent", "0"))
            except ValueError:
                utilization_pct = 0

        vram_used_mb = vram_used // (1024 * 1024)
        vram_total_mb = vram_total // (1024 * 1024)

        gpu = {
            "index": index,
            "name": name,
            "memory_used_mb": vram_used_mb,
            "memory_total_mb": vram_total_mb,
            "memory_free_mb": max(vram_total_mb - vram_used_mb, 0),
            "utilization_pct": utilization_pct,
            "temperature_c": _read_hwmon_temp_c(device_dir),
        }
        if vram_note:
            gpu["memory_note"] = vram_note
        if vram_unknown:
            gpu["memory_unknown"] = True  # the 0s above mean "can't read", not "none"
        gpus.append(gpu)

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
