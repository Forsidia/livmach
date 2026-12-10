"""Simulated CT scan of an exported phantom with the bundled ctsim (fast backend by default).

    python -m livmach scan output/ctsim/chest/ctsim_config.json            # full scan region
    python -m livmach scan output/ctsim/chest/ctsim_config.json --quick    # one 32 mm segment, 492 views
    python -m livmach scan ... --backend xcist                              # XCIST (gecatsim; slow, CPU)

Output: <export>/scans/<case>/DICOM (+ preview.png, metadata.json, validation_report.json).
"""
import sys

from . import CTSIM_ROOT


def backends():
    """Available scan backends: fast always; xcist only if gecatsim is installed."""
    out = ["fast"]
    try:
        import importlib.util
        if importlib.util.find_spec("gecatsim") is not None:
            out.append("xcist")
    except Exception:
        pass
    return out


def scan(config_path, quick=False, backend=None, seed=None, log=print):
    if CTSIM_ROOT not in sys.path:
        sys.path.insert(0, CTSIM_ROOT)
    from ctsim.pipeline import run
    ok, out = run(config_path, quick=quick, backend=backend, seed=seed, skip_slicer=True, log=log)
    log(f"[scan] {'validation passed' if ok else 'validation FAILED (see validation_report.json)'}; "
        f"DICOM: {out}/DICOM")
    return ok, out
