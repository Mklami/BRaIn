import csv
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from codecarbon import EmissionsTracker

try:
    import pynvml
    _PYNVML_IMPORT_ERROR = None
except ImportError as e:
    pynvml = None
    _PYNVML_IMPORT_ERROR = e


def _resolve_visible_gpu_ids(explicit_gpu_ids=None):
    """
    Resolves the list of GPU identifiers to monitor (indices or UUID/MIG-UUID strings).
    Priority:
      1. explicit_gpu_ids passed to EnergyTracker (e.g., ["0"] when calling a local LLM server)
      2. CUDA_VISIBLE_DEVICES environment variable
      3. None (all GPUs on the machine)
    """
    if explicit_gpu_ids is not None:
        ids = [str(x).strip() for x in explicit_gpu_ids if str(x).strip() != ""]
        return ids if ids else None

    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or raw.strip() == "":
        return None
    ids = [x.strip() for x in raw.split(",") if x.strip() != ""]
    return ids if ids else None


class _NVMLSampler:
    """
    Polls NVML directly (independent of CodeCarbon) to record per-GPU energy and
    peak power draw for a run. Uses the hardware energy counter
    (nvmlDeviceGetTotalEnergyConsumption) when the GPU supports it (Volta+), and
    falls back to trapezoidal integration of sampled power draw if unavailable
    or if a counter reset occurs.
    """

    def __init__(self, interval_sec=1.0, visible_gpu_ids=None):
        self.interval_sec = interval_sec
        self.available = False
        self._stop_event = threading.Event()
        self._thread = None
        self._handles = []
        self._gpu_names = []
        self._power_energy_joules = []
        self._peak_power_w = []
        self._start_energy_counters = []

        if pynvml is None:
            print(f"[EnergyTracker] pynvml not installed ({_PYNVML_IMPORT_ERROR}). "
                  f"Skipping direct NVML GPU sampling.")
            return

        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
        except Exception as e:
            print(f"[EnergyTracker] NVML unavailable ({e}). Skipping direct NVML GPU sampling.")
            return

        indices = self._resolve_indices(count, visible_gpu_ids)

        for i in indices:
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            self._handles.append(handle)
            self._gpu_names.append(name)
            self._power_energy_joules.append(0.0)
            self._peak_power_w.append(0.0)

        self.available = len(self._handles) > 0

    @staticmethod
    def _resolve_indices(count, visible_gpu_ids):
        """Maps GPU IDs / CUDA_VISIBLE_DEVICES entries to physical NVML device indices."""
        if visible_gpu_ids is None:
            return list(range(count))

        uuid_by_index = {}
        resolved = []
        for entry in visible_gpu_ids:
            if entry.isdigit():
                idx = int(entry)
                if 0 <= idx < count:
                    resolved.append(idx)
                else:
                    print(f"[EnergyTracker] GPU index {idx} out of range "
                          f"[0, {count}); ignoring.")
                continue

            if not uuid_by_index:
                for i in range(count):
                    uuid = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(i))
                    uuid_by_index[i] = uuid.decode() if isinstance(uuid, bytes) else uuid
            stripped = entry[len("MIG-"):] if entry.startswith("MIG-") else entry
            match = next((i for i, uuid in uuid_by_index.items() if uuid.startswith(stripped)), None)
            if match is not None:
                resolved.append(match)
            else:
                print(f"[EnergyTracker] GPU entry '{entry}' did not match any GPU UUID; ignoring.")

        if not resolved:
            print("[EnergyTracker] Could not resolve any GPU from specified IDs "
                  f"({visible_gpu_ids}); falling back to monitoring all {count} GPU(s).")
            return list(range(count))
        return sorted(set(resolved))

    def _sample_loop(self):
        last_time = time.time()
        while not self._stop_event.is_set():
            now = time.time()
            dt = now - last_time
            last_time = now
            for idx, handle in enumerate(self._handles):
                try:
                    power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    self._power_energy_joules[idx] += power_w * dt
                    self._peak_power_w[idx] = max(self._peak_power_w[idx], power_w)
                except Exception:
                    pass
            self._stop_event.wait(self.interval_sec)

    def start(self):
        if not self.available:
            return

        self._start_energy_counters = []
        for handle in self._handles:
            try:
                self._start_energy_counters.append(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
            except Exception:
                self._start_energy_counters.append(None)

        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        if not self.available:
            return {"gpu_available": False, "per_gpu": [], "total_energy_joules": None, "total_energy_kwh": None}

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_sec * 2)

        per_gpu = []
        total_energy_j = 0.0
        for idx, handle in enumerate(self._handles):
            start_counter = self._start_energy_counters[idx]
            try:
                end_counter = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            except Exception:
                end_counter = None

            if start_counter is not None and end_counter is not None and end_counter >= start_counter:
                # Hardware energy counter is reported in millijoules.
                energy_j = (end_counter - start_counter) / 1000.0
                source = "nvml_energy_counter"
            else:
                energy_j = self._power_energy_joules[idx]
                source = "power_integration"

            total_energy_j += energy_j
            per_gpu.append({
                "index": idx,
                "name": self._gpu_names[idx],
                "energy_joules": energy_j,
                "energy_source": source,
                "peak_power_w": self._peak_power_w[idx],
            })

        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

        return {
            "gpu_available": True,
            "per_gpu": per_gpu,
            "total_energy_joules": total_energy_j,
            "total_energy_kwh": total_energy_j / 3_600_000.0,
        }


class EnergyTracker:
    """
    Context manager that records uniform CPU + GPU + RAM energy consumption for
    one pipeline stage or bug run:
      - CodeCarbon (machine mode, 1s polling): CPU, GPU, RAM, total energy (kWh),
        and estimated CO2eq, appended to '<output_dir>/codecarbon_emissions.csv'.
      - Direct NVML sampling: per-GPU energy (Joules / kWh) and peak power draw
        as an independent hardware cross-check.

    Usage:
        with EnergyTracker("BRaIn_Jsoup-50", output_dir=".../Energy_Logs", gpu_ids=["0"]):
            ... run tool ...
    """

    def __init__(
        self,
        stage_name,
        output_dir,
        nvml_interval_sec=1.0,
        measure_power_secs=1,
        tracking_mode="machine",
        gpu_ids=None,
    ):
        self.stage_name = stage_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.summary_csv = self.output_dir / "energy_summary.csv"
        self._codecarbon_tracker = None
        self._measure_power_secs = measure_power_secs
        self._tracking_mode = tracking_mode
        self._visible_gpu_ids = _resolve_visible_gpu_ids(explicit_gpu_ids=gpu_ids)
        self._nvml_sampler = _NVMLSampler(
            interval_sec=nvml_interval_sec,
            visible_gpu_ids=self._visible_gpu_ids,
        )
        self._start_time = None

    def __enter__(self):
        self._start_time = datetime.now()
        self._nvml_sampler.start()

        try:
            self._codecarbon_tracker = EmissionsTracker(
                project_name=self.stage_name,
                output_dir=str(self.output_dir),
                output_file="codecarbon_emissions.csv",
                save_to_file=True,
                log_level="error",
                tracking_mode=self._tracking_mode,
                measure_power_secs=self._measure_power_secs,
                gpu_ids=self._visible_gpu_ids,
            )
            self._codecarbon_tracker.start()
        except Exception as e:
            print(f"[EnergyTracker] CodeCarbon failed to start ({e}). Continuing without it.")
            self._codecarbon_tracker = None

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = datetime.now()
        duration_sec = (end_time - self._start_time).total_seconds()

        cc = {
            "total_kwh": None,
            "cpu_kwh": None,
            "gpu_kwh": None,
            "ram_kwh": None,
            "co2_kg": None,
            "emissions_rate": None,
        }
        if self._codecarbon_tracker is not None:
            try:
                self._codecarbon_tracker.stop()
                ed = self._codecarbon_tracker.final_emissions_data
                cc["total_kwh"] = ed.energy_consumed
                cc["cpu_kwh"] = ed.cpu_energy
                cc["gpu_kwh"] = ed.gpu_energy
                cc["ram_kwh"] = ed.ram_energy
                cc["co2_kg"] = ed.emissions
                cc["emissions_rate"] = ed.emissions_rate
            except Exception as e:
                print(f"[EnergyTracker] CodeCarbon failed to stop cleanly ({e}).")

        nvml_result = self._nvml_sampler.stop()
        status = "error" if exc_type else "success"
        self._write_summary_row(
            self._start_time, end_time, duration_sec, cc, nvml_result, status
        )

        # Sanity check: total CPU+GPU+RAM energy should not be less than NVML GPU energy alone
        nvml_kwh = nvml_result.get("total_energy_kwh")
        if cc["total_kwh"] is not None and nvml_kwh is not None and cc["total_kwh"] < nvml_kwh * 0.95:
            print(
                f"[EnergyTracker][WARNING] Stage '{self.stage_name}': "
                f"CodeCarbon total ({cc['total_kwh']:.6f} kWh) < NVML GPU ({nvml_kwh:.6f} kWh). "
                f"Check GPU ID alignment and polling interval."
            )

        gpu_summary = f"{nvml_kwh:.6f} kWh" if nvml_result["gpu_available"] else "N/A (no GPU)"
        print(
            f"[EnergyTracker] Stage '{self.stage_name}' finished in {duration_sec:.1f}s "
            f"[{status}]. CodeCarbon total: {cc['total_kwh']} kWh "
            f"(CPU={cc['cpu_kwh']}, GPU={cc['gpu_kwh']}, RAM={cc['ram_kwh']}), "
            f"CO2={cc['co2_kg']} kg. NVML GPU: {gpu_summary}."
        )

        # Never swallow the caller's exception.
        return False

    def _write_summary_row(self, start_time, end_time, duration_sec, cc, nvml_result, status):
        per_gpu = nvml_result.get("per_gpu", [])
        row = {
            "stage": self.stage_name,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_sec": round(duration_sec, 3),
            "status": status,
            "tracking_mode": self._tracking_mode,
            "measure_power_secs": self._measure_power_secs,
            "monitored_gpu_ids": "; ".join(self._visible_gpu_ids) if self._visible_gpu_ids else "unset (all GPUs)",
            "codecarbon_cpu_energy_kwh": cc["cpu_kwh"],
            "codecarbon_gpu_energy_kwh": cc["gpu_kwh"],
            "codecarbon_ram_energy_kwh": cc["ram_kwh"],
            "codecarbon_energy_kwh": cc["total_kwh"],
            "codecarbon_co2eq_kg": cc["co2_kg"],
            "codecarbon_emissions_rate": cc["emissions_rate"],
            "nvml_gpu_available": nvml_result.get("gpu_available", False),
            "nvml_gpu_names": "; ".join(g["name"] for g in per_gpu),
            "nvml_gpu_energy_joules": nvml_result.get("total_energy_joules"),
            "nvml_gpu_energy_kwh": nvml_result.get("total_energy_kwh"),
            "nvml_gpu_peak_power_w": max((g["peak_power_w"] for g in per_gpu), default=None),
            "nvml_gpu_energy_source": "; ".join(g["energy_source"] for g in per_gpu),
        }

        file_exists = self.summary_csv.exists()
        with open(self.summary_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)