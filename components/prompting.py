"""Editable prompt templates for components (``{{variable}}`` placeholders).

Each component declares its prompts as :class:`PromptSpec` objects: a shipped
default ``.txt`` file plus the variables the template may use. At run time the
text comes from the first of these that exists:

  1. an explicit source passed in code: a ``.txt`` path, a directory of ``.txt``
     parts, text held in memory (``PromptText``), or a list of any of these --
     parts are joined with a blank line, in order;
  2. ``<settings dir>/<component>/<name>/``  -- a directory of ``.txt`` parts,
     joined in file-name order (e.g. ``01_task.txt``, ``02_constraints.txt``);
  3. ``<settings dir>/<component>/<name>.txt`` -- a single override file;
  4. ``<settings dir>/<legacy_override>`` -- the override's old location, for
     prompts that used to live in a flat catalogue (e.g. ``operationalize.txt``);
  5. the component's shipped default.

``<settings dir>`` is the SYSTEM_SETTINGS directory (``$SYSTEM_SETTINGS_DIR``).
Files are read on every use, so an edit takes effect at the next step.

Placeholders are written ``{{variable}}`` (spaces inside allowed: ``{{ user_query }}``),
the same syntax the prompts have always used. Only the prompt's own variables
are replaced; everything else -- single braces, JSON, code, and even ``{{x}}`` when
``x`` is not a variable -- is plain text and needs no escaping. Values are inserted
in one pass, so a value containing ``{{...}}`` (e.g. a user query) is never expanded.

Text that is not in a file -- e.g. an unsaved edit in the web interface, to try
on one component run -- is passed as ``PromptText("...")`` wherever a prompt source
is accepted, or checked and loaded directly with ``spec.from_text("...")``. It is
checked exactly like a file, and the results record it as text passed in code.

Templates are checked before use: a missing required variable is an error
(:class:`PromptError`, naming the file); an unknown ``{{name}}`` is kept as written
but reported as a warning, since it is usually a typo.
"""
from __future__ import annotations

import os
import re
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from system_settings import settings_dir

PathLike = Union[str, os.PathLike]


@dataclass(frozen=True)
class PromptText:
    """Prompt text held in memory, usable wherever a prompt file is.

    A plain string is always read as a file path, so text is wrapped in this
    class: ``prompt=PromptText("Answer {{user_query}} ...")``. ``label`` names
    where the text came from in logs and results (e.g. "web editor").
    """

    text: str
    label: str = "text"

    def __str__(self) -> str:
        return f"<{self.label}>"


PromptPart = Union[PathLike, PromptText]
PromptSource = Union[PromptPart, Sequence[PromptPart]]

_PART_SEPARATOR = "\n\n"


class PromptError(ValueError):
    """A prompt template is missing or invalid."""

    def __init__(self, message: str, problems: Sequence[str] = (), origin: str = "") -> None:
        super().__init__(message + ("".join(f"\n  - {p}" for p in problems)))
        self.problems = list(problems)
        self.origin = origin


@dataclass(frozen=True)
class LoadedPrompt:
    """A template's text and where it was read from (for logs and the UI)."""

    text: str
    origin: str  # see ORIGIN_LABELS
    files: Tuple[str, ...]
    warnings: Tuple[str, ...] = ()
    key: str = ""  # "<component>/<name>"

    @property
    def origin_label(self) -> str:
        return ORIGIN_LABELS.get(self.origin, self.origin)

    def source_summary(self) -> str:
        """One line for logs, e.g. "prompt 'dataset_selection/main' read from the
        settings override: SYSTEM_SETTINGS/dataset_selection/main.txt"."""
        files = ", ".join(f if f.startswith("<") else _display_path(f) for f in self.files)
        return f"prompt '{self.key}' read from the {self.origin_label}: {files}"

    def source(self) -> Dict[str, Any]:
        """Where the prompt was read from, JSON-serialisable (for results and logs)."""
        return {
            "prompt": self.key, "origin": self.origin, "origin_label": self.origin_label,
            "files": list(self.files), "warnings": list(self.warnings),
        }


# Where a prompt's text can come from (LoadedPrompt.origin), highest priority first.
ORIGIN_LABELS = {
    "explicit": "files passed in code",
    "text": "text passed in code",
    "settings": "settings override",
    "legacy_settings": "settings override at its old location",
    "default": "shipped default",
}


@dataclass(frozen=True)
class PromptSpec:
    """One editable prompt of a component."""

    component: str
    name: str
    default_path: Path
    variables: Mapping[str, str]  # variable -> what it contains (documentation)
    required: Tuple[str, ...] = ()  # variables every template must use
    description: str = ""
    # Old override file, relative to the settings dir (e.g. "operationalize.txt"),
    # still read so that existing SYSTEM_SETTINGS keep working.
    legacy_override: Optional[str] = None

    # ---- where overrides live ---------------------------------------------
    @property
    def override_file(self) -> Path:
        return settings_dir() / self.component / f"{self.name}.txt"

    @property
    def override_dir(self) -> Path:
        return settings_dir() / self.component / self.name

    @property
    def legacy_file(self) -> Optional[Path]:
        return settings_dir() / self.legacy_override if self.legacy_override else None

    # ---- loading -------------------------------------------------------------
    def load(self, source: Optional[PromptSource] = None) -> LoadedPrompt:
        """The template text from ``source``, else the settings dir, else the default.
        Raises :class:`PromptError` if it is invalid."""
        if source is not None:
            files = _expand_source(source)
            origin = "text" if all(isinstance(p, PromptText) for p in files) else "explicit"
        elif _txt_parts(self.override_dir):
            files, origin = _txt_parts(self.override_dir), "settings"
            if self.override_file.is_file():
                raise PromptError(
                    f"Prompt '{self.key}' is overridden twice; keep either "
                    f"'{self.override_file}' or the directory '{self.override_dir}'."
                )
        elif self.override_file.is_file():
            files, origin = [self.override_file], "settings"
        elif self.legacy_file is not None and self.legacy_file.is_file():
            files, origin = [self.legacy_file], "legacy_settings"
        elif not Path(self.default_path).is_file():
            raise PromptError(
                f"Prompt '{self.key}' has no override and its shipped default is missing: "
                f"'{self.default_path}'. Put the prompt there, or save an override at "
                f"'{self.override_file}'.",
                origin="default",
            )
        else:
            files, origin = [self.default_path], "default"
        text = _PART_SEPARATOR.join(_read(p) for p in files)
        where = ", ".join(str(p) for p in files)
        problems = self.check(text)
        if problems:
            raise PromptError(f"Prompt '{self.key}' ({where}) is invalid:", problems, origin)
        notes = self.warnings(text)
        for note in notes:
            warnings.warn(f"Prompt '{self.key}' ({where}): {note}", stacklevel=2)
        return LoadedPrompt(
            text=text, origin=origin, files=tuple(str(p) for p in files), warnings=tuple(notes), key=self.key
        )

    def from_text(self, text: str, label: str = "text") -> LoadedPrompt:
        """``text`` as this prompt, checked like a file would be (PromptError if invalid).
        The result can be passed as ``prompt=`` to the component's functions."""
        return self.load(PromptText(text, label))

    def check_source(self, source: Optional[PromptSource]) -> None:
        """Fail early (PromptError) if a prompt source passed in code is missing or
        invalid; no-op without ``source`` (overrides/defaults are read when used)."""
        if source is not None:
            with warnings.catch_warnings():  # warnings are shown when the prompt is used
                warnings.simplefilter("ignore")
                self.load(source)

    def is_available(self) -> bool:
        """Whether the prompt can be loaded without an explicit source: it has a
        settings override (any location) or a shipped default."""
        return bool(
            _txt_parts(self.override_dir) or self.override_file.is_file()
            or (self.legacy_file is not None and self.legacy_file.is_file())
            or Path(self.default_path).is_file()
        )

    def default_text(self) -> str:
        return _read(self.default_path)

    # ---- checking and rendering --------------------------------------------
    def check(self, text: str) -> List[str]:
        """Errors that make a template unusable (empty list == usable)."""
        used = template_variables(text)
        problems = []
        for v in self.required:
            if v not in used:
                hint = ""
                if re.search(r"(?<!\{)\{\s*" + re.escape(v) + r"\s*\}(?!\})", text):
                    hint = f" (found '{{{v}}}': placeholders are written with double braces)"
                problems.append(f"The template must use the variable '{{{{{v}}}}}'{hint}.")
        return problems

    def warnings(self, text: str) -> List[str]:
        """Remarks that do not block the template: ``{{name}}`` that is no variable."""
        return [
            f"'{{{{{v}}}}}' is not a variable of this prompt, so it is kept as written "
            f"(variables: {', '.join(sorted(self.variables))})."
            for v in dict.fromkeys(template_variables(text)) if v not in self.variables
        ]

    def render(self, text: str, **values: Any) -> str:
        missing = sorted(set(self.variables) - set(values))
        if missing:  # a bug in the component, not in the template
            raise TypeError(f"render() of prompt '{self.key}' lacks values for {missing}.")
        known = set(self.variables)
        return PLACEHOLDER_RE.sub(
            lambda m: str(values[m.group(1)]) if m.group(1) in known else m.group(0), text
        )

    # ---- editing (the write path of a settings UI / API) --------------------
    def save_override(self, text: str) -> Path:
        """Validate ``text`` and store it as this prompt's override file
        (call :meth:`warnings` first to show possible typos to the user)."""
        problems = self.check(text)
        if problems:
            raise PromptError(f"Not saved: prompt '{self.key}' is invalid:", problems)
        if _txt_parts(self.override_dir):
            raise PromptError(
                f"Not saved: '{self.override_dir}' holds the prompt as parts; edit those files instead."
            )
        path = self.override_file
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{self.name}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text.rstrip("\n") + "\n")
        os.replace(tmp, path)  # readers never see a half-written file
        return path

    def reset_override(self) -> bool:
        """Remove the override file (back to the default). True if one was removed."""
        if self.override_file.is_file():
            self.override_file.unlink()
            return True
        return False

    @property
    def key(self) -> str:
        return f"{self.component}/{self.name}"

    def describe(self) -> Dict[str, Any]:
        """Everything a settings UI needs for this prompt."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                loaded = self.load()
            current, origin, files, error = loaded.text, loaded.origin, list(loaded.files), None
            notes = list(loaded.warnings)
        except PromptError as e:
            current, origin, files, error, notes = None, e.origin, [], str(e), []
        return {
            "key": self.key, "component": self.component, "name": self.name,
            "description": self.description, "variables": dict(self.variables),
            "required": list(self.required),
            "default": self.default_text() if Path(self.default_path).is_file() else None,
            "legacy_file": str(self.legacy_file) if self.legacy_file else None,
            "current": current, "origin": origin, "files": files, "error": error, "warnings": notes,
            "override_file": str(self.override_file), "override_dir": str(self.override_dir),
        }


# ---- registry: every prompt of every component, for an API / settings UI ----
_REGISTRY: Dict[str, PromptSpec] = {}
_PROVIDERS: List[Callable[[], Any]] = []


def register(spec: PromptSpec) -> PromptSpec:
    _REGISTRY[spec.key] = spec
    return spec


def register_provider(provider: Callable[[], Any]) -> None:
    """Register a function that registers prompts which depend on configuration
    (e.g. one answer prompt per user profile). It is called before every lookup
    and listing, so prompts for newly configured items appear without a restart."""
    _PROVIDERS.append(provider)


_running_providers = False


def _run_providers() -> None:
    global _running_providers
    if _running_providers:  # a provider looking prompts up must not start the providers again
        return
    _running_providers = True
    try:
        for provider in _PROVIDERS:
            try:
                provider()
            except Exception as e:  # a broken configuration must not hide the other prompts
                warnings.warn(f"Could not register the prompts of {getattr(provider, '__qualname__', provider)}: {e}")
    finally:
        _running_providers = False


def registered_prompt(key: str) -> Optional[PromptSpec]:
    """The prompt registered under ``key``, or None (no providers are run)."""
    return _REGISTRY.get(key)


def get_prompt_spec(key: str) -> PromptSpec:
    """A registered prompt by key, e.g. 'dataset_selection/main'."""
    if key not in _REGISTRY:
        _run_providers()
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(f"Unknown prompt '{key}'. Known: {sorted(_REGISTRY)}.") from None


def list_prompt_specs(component: Optional[str] = None) -> List[PromptSpec]:
    _run_providers()
    return [s for s in _REGISTRY.values() if component is None or s.component == component]


# ---- helpers ---------------------------------------------------------------
# ``{{name}}`` placeholders; any other brace is text.
PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def template_variables(text: str) -> List[str]:
    """The variable of every ``{{placeholder}}`` in ``text``, in order."""
    return PLACEHOLDER_RE.findall(text)


def _display_path(path: str) -> str:
    """``path`` relative to the working directory when it lies inside it."""
    try:
        return os.path.relpath(path) if Path(path).resolve().is_relative_to(Path.cwd()) else str(path)
    except (ValueError, OSError):
        return str(path)


def _txt_parts(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix == ".txt" and not p.name.startswith("."))


def _expand_source(source: PromptSource) -> List[Union[Path, PromptText]]:
    items = [source] if isinstance(source, (str, os.PathLike, PromptText)) else list(source)
    if not items:
        raise PromptError("An empty list of prompt files was given.")
    files: List[Union[Path, PromptText]] = []
    for item in items:
        if isinstance(item, PromptText):
            files.append(item)
            continue
        p = Path(item)
        if p.is_dir():
            parts = _txt_parts(p)
            if not parts:
                raise PromptError(f"Prompt directory '{p}' contains no .txt files.")
            files += parts
        elif p.is_file():
            files.append(p)
        else:
            raise PromptError(f"Prompt file '{p}' does not exist.")
    return files


def _read(path: Union[Path, PromptText]) -> str:
    if isinstance(path, PromptText):
        return path.text.replace("\r\n", "\n").strip("\n")
    try:
        return Path(path).read_text(encoding="utf-8").strip("\n")
    except FileNotFoundError:
        raise PromptError(f"Prompt file '{path}' does not exist.") from None
