"""Local backend availability for the antenna workbench."""

from fem.common import linalg
from fem.common.errors import BackendCapabilityError, ConfigurationError


LABELS = {
    "auto": "Auto",
    "cpu": "CPU (automatic)",
    "scipy": "SciPy",
    "pardiso": "PARDISO",
    "cuda-hybrid": "CUDA hybrid",
    "cuda-resident": "CUDA resident",
    "sparta-cpu": "SPARTA CPU",
    "sparta-metal": "SPARTA Metal",
}


def unavailable_reason(request):
    """Check a direct solver request without predicting Auto before meshing."""
    if request in ("auto", "cpu", "scipy"):
        # SciPy is a required dependency and provides the CPU fallback.
        return ""
    try:
        linalg.resolve_backend(request)
    except (BackendCapabilityError, ConfigurationError) as exc:
        detail = str(exc).removeprefix(f"backend='{request}' requested but unavailable: ")
        if request == "pardiso":
            detail = "Check that PyPardiso and Intel oneMKL are installed and working."
        elif request == "sparta-cpu":
            detail = "This option requires SPARTA on an ARM64 CPU."
        elif request == "sparta-metal":
            detail = "This option requires SPARTA and Metal on Apple silicon."
        return f"{LABELS.get(request, request)} is unavailable for the antenna solve. {detail}"
    return ""


def require_backend(settings):
    """Prevent a local solve while allowing projects to move between computers."""
    if reason := unavailable_reason(settings.backend):
        raise ValueError(f"{reason} Choose Auto or another available backend in Study.")
