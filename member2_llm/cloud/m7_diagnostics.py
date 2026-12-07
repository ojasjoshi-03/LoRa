"""Private, structural traceback evidence for privacy-disabled Colab jobs."""

import re
import traceback
from contextlib import contextmanager
from pathlib import Path


def safe_symbol(value):
    return value if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]{0,95}|<module>", value) else "redacted"


class Diagnostics:
    def __init__(self, root, phase):
        self.root = Path(root).resolve()
        self.phase_name = phase
        self.failures = []
        self._last = None

    def capture(self, error, phase=None):
        identity = (id(error), type(error))
        if self._last == identity or len(self.failures) >= 8:
            return
        self._last = identity
        frames = []
        # Read traceback code metadata only. Do not format messages, source
        # lines, exception chains, arguments, environment or frame locals.
        for frame, line in traceback.walk_tb(error.__traceback__):
            file = Path(frame.f_code.co_filename)
            module = frame.f_globals.get("__name__", "")
            location = "external"
            if file.is_absolute() and file.is_relative_to(self.root):
                location = file.relative_to(self.root).as_posix()
                if not re.fullmatch(r"(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.py", location):
                    location = "external"
            if location == "external" and isinstance(module, str):
                if module.split(".")[0] in {"torch", "flwr", "peft", "transformers", "datasets", "pyarrow", "accelerate"}:
                    location = safe_symbol(module)
            frames.append({"source": location, "function": safe_symbol(frame.f_code.co_name), "line": line})
        self.failures.append({
            "phase": phase or self.phase_name,
            "exception_type": safe_symbol(type(error).__name__),
            "traceback": frames[-24:],
        })

    @contextmanager
    def phase(self, name):
        previous = self.phase_name
        self.phase_name = name
        try:
            yield
        except Exception as error:
            self.capture(error)
            raise
        finally:
            self.phase_name = previous

    def report(self):
        return {"schema_version": 1, "message_policy": "omitted", "failures": self.failures}
