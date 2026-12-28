"""The registry of frontends: every directory frontends/<frontend>/ with a frontend.toml.

  name          the directory's name
  description   one line
  exporter      the script that takes --model NAME --out DIR (default export.py), in the same directory
  models_from   "" if the frontend has models of its own, or the frontend whose builders it exports in another way
  python        the interpreter the exporter needs: "default" for the one the tools and tests run on, or a name N for
                the one that the environment variable DHIR_PYTHON_<N> (in upper case) names
  requirements  the pip requirements file CI installs for it, from the root of the repository
  probe         the modules its exporter imports; tests/lit.cfg.py checks that its interpreter has them
  uses          the files outside its directory, from the root of the repository, that its exporter uses; common/ and
                the Python files of models_from need not be there. A pull request that changes one runs the frontend's
                tier 4 (default none)
  golden        what computes the expected outputs: torch, onnxruntime or jax (for the reader: the tools only check
                that it is one of them)

Standard library only: conformance.py, bench.py, manifest.py and tests/lit.cfg.py use it without a framework.
"""
import dataclasses
import os
import pathlib
import re
import shutil
import sys
import tomllib

FRONTENDS = pathlib.Path(__file__).resolve().parent.parent
GOLDENS = ("torch", "onnxruntime", "jax")
NAME = re.compile(r"[a-z][a-z0-9_]*")


class RegistryError(ValueError):
    """A frontend.toml that cannot be used, a frontend nobody registered, or an interpreter that is not set."""


@dataclasses.dataclass(frozen=True)
class Frontend:
    name: str
    dir: pathlib.Path
    description: str
    requirements: str
    probe: tuple
    golden: str
    exporter: str = "export.py"
    models_from: str = ""
    python: str = "default"
    uses: tuple = ()

    @property
    def script(self):
        return self.dir / self.exporter

    @property
    def python_variable(self):
        """The environment variable that names the exporter's interpreter, or None for the default one."""
        return None if self.python == "default" else f"DHIR_PYTHON_{self.python.upper()}"


def load(path):
    """The Frontend that a frontend.toml describes."""
    path = pathlib.Path(path)

    def bad(what):
        return RegistryError(f"{path}: {what}")

    try:
        data = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise bad(e) from None
    fields = {f.name: f for f in dataclasses.fields(Frontend) if f.name != "dir"}
    if unknown := sorted(data.keys() - fields.keys()):
        raise bad(f"unknown field(s) {', '.join(unknown)}")
    required = [n for n, f in fields.items() if f.default is dataclasses.MISSING]
    if missing := [n for n in required if not data.get(n)]:
        raise bad(f"missing or empty field(s) {', '.join(missing)}")
    for name, value in data.items():
        if name == "probe":
            if not isinstance(value, list) or \
                    not all(isinstance(m, str) and all(p.isidentifier() for p in m.split(".")) for m in value):
                raise bad(f"probe must be a list of module names, not {value!r}")
        elif name == "uses":
            if not isinstance(value, list) or not all(isinstance(f, str) for f in value):
                raise bad(f"uses must be a list of files, not {value!r}")
        elif not isinstance(value, str):
            raise bad(f"{name} must be a string, not {value!r}")
    if data["name"] != path.parent.name or not NAME.fullmatch(data["name"]):
        raise bad(f"name is {data['name']!r}; it must be that of the directory: lower-case letters, digits and _")
    if data["golden"] not in GOLDENS:
        raise bad(f"golden is {data['golden']!r}; expected one of {', '.join(GOLDENS)}")
    if not NAME.fullmatch(data.get("python", "default")):
        raise bad(f"python is {data['python']!r}; expected \"default\" or a name of lower-case letters, digits and _")
    frontend = Frontend(**{**data, "dir": path.parent, "probe": tuple(data["probe"]),
                           "uses": tuple(data.get("uses", ()))})
    if not frontend.script.is_file():
        raise bad(f"no exporter {frontend.script}")
    return frontend


def discover(root=FRONTENDS):
    """{name: Frontend} of every frontend under root, by name."""
    root = pathlib.Path(root)
    found = {path.parent.name: load(path) for path in sorted(root.glob("*/frontend.toml"))}
    for fe in found.values():
        if fe.models_from and (fe.models_from not in found or found[fe.models_from].models_from):
            raise RegistryError(f"{fe.dir / 'frontend.toml'}: models_from is {fe.models_from!r}, which is not a "
                                "frontend with models of its own")
        if not (root.parent / fe.requirements).is_file():
            raise RegistryError(f"{fe.dir / 'frontend.toml'}: no requirements file {fe.requirements}")
        for file in fe.uses:
            if not (root.parent / file).is_file():
                raise RegistryError(f"{fe.dir / 'frontend.toml'}: uses {file!r}, which is not a file of the repository")
    return found


def get(name, root=FRONTENDS):
    """The frontend with this name; RegistryError, with the known names, if there is none."""
    known = discover(root)
    if name not in known:
        raise RegistryError(f"unknown frontend {name!r}; known: {', '.join(known) or 'none'}")
    return known[name]


def requirements_files(frontend):
    """The files CI installs a frontend's packages from, relative to the root of the repository: the one it names, the
    NAME-no-deps.txt beside that NAME.txt if there is one, and every file included from there with -r or -c, directly or
    through another."""
    repo = frontend.dir.parent.parent
    found, todo = set(), [frontend.requirements]
    no_deps = frontend.requirements.removesuffix(".txt") + "-no-deps.txt"  # .github/actions/setup-dhir installs it
    if (repo / no_deps).is_file():
        todo.append(no_deps)
    while todo:
        path = os.path.normpath(todo.pop())
        if path in found:
            continue
        found.add(path)
        for line in (repo / path).read_text().splitlines():
            if m := re.match(r"\s*(?:-r|-c|--requirement|--constraint)[\s=]*([^\s#]+)", line):
                todo.append(os.path.join(os.path.dirname(path), m[1]))
    return found


def python_for(frontend, env=None):
    """The interpreter that runs a frontend's exporter: this one, unless the frontend names another."""
    if frontend.python_variable is None:
        return sys.executable
    python = (os.environ if env is None else env).get(frontend.python_variable, "").strip()
    if not python:
        raise RegistryError(f"the {frontend.name} frontend has a Python environment of its own: set "
                            f"{frontend.python_variable} to its interpreter ({frontend.requirements})")
    if shutil.which(python) is None:
        raise RegistryError(f"{frontend.python_variable} is {python!r}, which is not a program that can be run")
    return python
