"""Load only the pinned Member 3 numerical modules into a private namespace."""

import builtins
import hashlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


REVISION = "e05f498de2dca5c4a3920a74bfef76cf9e9691ed"
REPOSITORY = "https://github.com/techlead2028/privacy-preservation-model.git"
DEFAULT_REPO = Path(__file__).resolve().parents[2] / "privacy-preservation-model"
SOURCE_HASHES = {
    "_arrays": "8815bd0ef73f02773a6e3ff93b08758706c54bcd4a10fcd016e3cabd1520ef79",
    "dp": "4661e19d6b98b0cb565e41def7b1fcebfd6a55d5e9ea8cd2f70a877d43c2c848",
    "aggregation": "ef518bfaf45f4f62b9b63ea73e604130372c5f3942830ad17bebf195ac1c98cd",
    "serializer": "bb821d1ab47477b30327c33c4e801e42368078eaaf559349d33964547147644e",
    "compression": "7a3570a9a8415e25eb5a1e1aaef3a941322ed94b935a4d40dce8065cdc752fd3",
    "communication": "de70159e5630db2bb9f45935257ca5894ca562cc2e8c4dd5fbc2852f3209c0b7",
}


def load_member3_source(repo=DEFAULT_REPO):
    def git(*args):
        # Ignore replacement Git objects. Never use files from the teammate's working tree.
        result = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), *args], capture_output=True,
        )
        if result.returncode:
            raise ValueError(f"Member 3 source is unavailable at {REVISION}.")
        return result.stdout

    if git("rev-parse", "--verify", f"{REVISION}^{{commit}}").decode().strip() != REVISION:
        raise ValueError("Unexpected Member 3 revision.")
    sources = {name: git("show", f"{REVISION}:privacy/{name}.py") for name in SOURCE_HASHES}
    for name, source in sources.items():
        if hashlib.sha256(source).hexdigest() != SOURCE_HASHES[name]:
            raise ValueError(f"Pinned Member 3 source digest mismatch: {name}.")

    modules = {}

    def isolated_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch":
            raise ImportError("The controlled Member 3 loader uses NumPy arrays only.")
        if name.startswith("privacy."):
            return modules[name.removeprefix("privacy.")]
        return builtins.__import__(name, globals, locals, fromlist, level)

    for name, source in sources.items():
        module = ModuleType(f"_edi_member3_{REVISION}_{id(modules)}.{name}")
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=isolated_import)
        # Dataclass decoration in dp.py requires its module during execution.
        sys.modules[module.__name__] = module
        try:
            exec(compile(source, f"{REVISION}:privacy/{name}.py", "exec"), module.__dict__)
        finally:
            sys.modules.pop(module.__name__, None)
        modules[name] = module

    # Upstream dereferences torch.Generator on its NumPy-only path even after ImportError.
    # Supply only the unavailable type for its isinstance check. NumPy generates every draw.
    modules["dp"].torch = SimpleNamespace(Generator=type("UnavailableTorchGenerator", (), {}))
    return SimpleNamespace(**modules)
