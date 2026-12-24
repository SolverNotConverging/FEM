"""Qt controller for isolated antenna mesh, port and solver processes."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

import fem
from fem.common.validation import positive_real

from .project import Project, save_project
from .worker import mesh_signatures


@dataclass(frozen=True)
class JobResult:
    points: np.ndarray
    elements: np.ndarray
    tags: np.ndarray | None
    output: Path | None
    port_modes: fem.ModeSet | None = None
    port: str | None = None
    background: int | None = None
    metal: np.ndarray | None = None
    geometry: dict[str, np.ndarray] | None = None


def _file_version(path: Path):
    """Avoid replacing a result that changed while a solve was running."""
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular output file at {path}.")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class JobRunner(QObject):
    """Run one job at a time and publish only completed, uncancelled results."""

    message = Signal(str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None

    @property
    def busy(self) -> bool:
        return self._process is not None

    def start(
        self,
        project: Project,
        output: Path | None = None,
        *,
        expected_mesh: JobResult | None = None,
        port: str | None = None,
        frequency: float | None = None,
    ):
        """Build a mesh, preview one waveguide port at a frequency in Hz, or solve."""
        if self.busy:
            raise RuntimeError("An FEM job is already running.")

        scratch = None
        action = "port" if port is not None else "mesh" if output is None else "solve"
        args = ["-P", "-u", "-X", "utf8", "-m", "fem.gui.worker", action]
        try:
            self._output = Path(output).absolute() if output is not None else None
            self._port = port
            if port is not None:
                if self._output is not None:
                    raise ValueError("A port preview cannot also save a full simulation.")
                if not any(p.name == port and p.kind == "Waveguide" for p in project.ports):
                    raise ValueError("Select an existing waveguide port to preview its modes.")
                args.append(f"--port={port}")
                if frequency is not None:
                    args.extend(("--frequency", str(positive_real(frequency, "frequency"))))
            elif frequency is not None:
                raise ValueError("Select a waveguide port for the preview frequency.")
            if self._output is not None:
                if self._output.suffix.lower() not in {".h5", ".hdf5"}:
                    raise ValueError("Choose an HDF5 output file (.h5 or .hdf5).")
                self._version = _file_version(self._output)
            if expected_mesh is not None:
                if action == "mesh" or expected_mesh.output is not None:
                    raise ValueError("Select an initial mesh preview to check before solving.")
                signatures = mesh_signatures(
                    expected_mesh.points,
                    expected_mesh.elements,
                    expected_mesh.tags,
                    expected_mesh.geometry,
                )
                args.extend(("--expected-mesh", *signatures))
            # Stage the archive beside its destination so publishing is an atomic rename.
            parent = self._output.parent if self._output is not None else None
            scratch = TemporaryDirectory(prefix=".fem-job-", dir=parent)
            save_project(project, Path(scratch.name) / "project.json")
        except Exception as exc:
            if scratch is not None:
                scratch.cleanup()
            self.failed.emit(str(exc))
            return

        self._scratch = scratch
        self._stopping = False
        self._pending = b""
        self._last_line = ""
        proc = self._process = QProcess(self)
        proc.setWorkingDirectory(scratch.name)
        # A checkout launcher may import FEM without installing it. Keep the
        # worker on that same version when it starts in its private directory.
        env = QProcessEnvironment.systemEnvironment()
        source = str(Path(__file__).resolve().parents[2])
        inherited = env.value("PYTHONPATH")
        env.insert("PYTHONPATH", source + os.pathsep + inherited if inherited else source)
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._read)
        proc.errorOccurred.connect(self._error)
        proc.finished.connect(self._done)
        proc.started.connect(self._started)
        proc.start(sys.executable, args)

    def _started(self):
        if self._stopping:
            self._process.kill()

    def cancel(self):
        if self.busy:
            self._stopping = True
            if self._process.state() == QProcess.ProcessState.Running:
                self._process.kill()

    def close(self):
        """Reap the process before its owning window is destroyed."""
        if self.busy:
            proc = self._process
            self.cancel()
            proc.waitForFinished(-1)

    def _read(self, final=False):
        # A Qt read may split a UTF-8 code point. tqdm also uses carriage returns.
        data = self._pending + bytes(self._process.readAllStandardOutput())
        lines = data.replace(b"\r", b"\n").split(b"\n")
        self._pending = b"" if final else lines.pop()
        for raw in lines:
            if line := raw.decode("utf-8", errors="replace").strip():
                self._last_line = line
                self.message.emit(line)

    def _error(self, error):
        # Other process errors, including a kill, also deliver finished().
        if error == QProcess.ProcessError.FailedToStart:
            self._done(-1, QProcess.ExitStatus.CrashExit)

    def _collect(self):
        path = Path(self._scratch.name)
        modes = None
        if self._port is not None:
            # A single ModeSet is loaded eagerly and survives removal of the scratch directory.
            modes = fem.load(path / "port.h5")
            if not isinstance(modes, fem.ModeSet):
                raise ValueError("Expected a single waveguide port mode set.")
        with np.load(path / "mesh.npz", allow_pickle=False) as arrays:
            geometry = None
            if "geometry_vertices" in arrays:
                geometry = {
                    "vertices": arrays["geometry_vertices"],
                    "offsets": arrays["geometry_offsets"],
                }
            result = JobResult(
                arrays["points"],
                arrays["elements"],
                arrays["tags"],
                self._output,
                port_modes=modes,
                port=self._port,
                background=arrays["background"].item(),
                metal=arrays.get("metal"),
                geometry=geometry,
            )
        if self._output is not None:
            if _file_version(self._output) != self._version:
                raise FileExistsError(f"Output changed during the solve. Preserved {self._output}.")
            (path / "result.h5").replace(self._output)
        return result

    def _done(self, code, status):
        proc = self._process
        self._read(final=True)
        error = None
        if not self._stopping:
            if status == QProcess.ExitStatus.CrashExit:
                error = proc.errorString()
            elif code:
                error = self._last_line or f"Worker exited with status {code}."
            else:
                try:
                    result = self._collect()
                except Exception as exc:
                    error = str(exc)
        self._process = None
        proc.deleteLater()
        try:
            self._scratch.cleanup()
        except OSError as exc:
            self.message.emit(f"Could not remove temporary files. {exc}")
        if self._stopping:
            self.cancelled.emit()
        elif error is not None:
            self.failed.emit(error)
        else:
            self.finished.emit(result)
