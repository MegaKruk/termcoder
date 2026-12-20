"""Symbol tag extraction with tree-sitter.

A tag records where a symbol is defined or referenced. Definitions carry the
source line text so the repository map can show signatures without re-reading
files. Languages are supported by dropping a ``<query>-tags.scm`` file into
the ``queries`` directory and mapping file extensions to it below; adding a
language never requires code changes elsewhere.

Grammars come from the official per-language wheels (tree-sitter-python and
so on), each of which bundles its compiled parser. Nothing is downloaded at
runtime, which is why they are used instead of an all-in-one language pack:
current pack releases fetch parsers from the network on first use, and
termcoder has to work offline.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_QUERY_DIR = Path(__file__).parent / "queries"

# Maximum length of the stored definition line, to keep the map and the tag
# cache compact.
_LINE_TEXT_LIMIT = 120

# Maps a file extension to (tree-sitter language name, query file name).
LANGUAGES: dict[str, tuple[str, str]] = {
    ".py": ("python", "python-tags.scm"),
    ".js": ("javascript", "javascript-tags.scm"),
    ".mjs": ("javascript", "javascript-tags.scm"),
    ".cjs": ("javascript", "javascript-tags.scm"),
    ".jsx": ("javascript", "javascript-tags.scm"),
    ".ts": ("typescript", "typescript-tags.scm"),
    ".tsx": ("tsx", "typescript-tags.scm"),
    ".go": ("go", "go-tags.scm"),
    ".rs": ("rust", "rust-tags.scm"),
    ".java": ("java", "java-tags.scm"),
    ".c": ("c", "c-tags.scm"),
    ".h": ("cpp", "cpp-tags.scm"),
    ".cpp": ("cpp", "cpp-tags.scm"),
    ".cc": ("cpp", "cpp-tags.scm"),
    ".cxx": ("cpp", "cpp-tags.scm"),
    ".hpp": ("cpp", "cpp-tags.scm"),
    ".hh": ("cpp", "cpp-tags.scm"),
}


# Maps a tree-sitter language name to (grammar module, function returning the
# language pointer). Each module is its own small wheel with a bundled parser.
GRAMMARS: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
    "java": ("tree_sitter_java", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
}


@dataclass(frozen=True)
class Tag:
    """One symbol definition or reference in a source file."""

    rel_path: str
    name: str
    kind: str  # "def" or "ref"
    line: int  # 1-based line number
    text: str = ""  # the stripped source line, definitions only


def detect_language(path: Path) -> str | None:
    """Return the tree-sitter language for a path, or None if unsupported."""
    entry = LANGUAGES.get(path.suffix.lower())
    return entry[0] if entry else None


def tree_sitter_available() -> bool:
    """True when the tree-sitter runtime and at least one grammar are installed."""
    try:
        if importlib.util.find_spec("tree_sitter") is None:
            return False
        return any(
            importlib.util.find_spec(module) is not None
            for module, _ in GRAMMARS.values()
        )
    except (ImportError, ValueError):
        return False


@lru_cache(maxsize=None)
def _query_source(query_file: str) -> str:
    return (_QUERY_DIR / query_file).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _language_and_query(language: str, query_file: str):
    """Load and cache the parser and compiled query for one language.

    Raises when the grammar wheel for the language is not installed; the
    caller treats that as "no tags for this file".
    """
    from tree_sitter import Language, Parser, Query

    module_name, function_name = GRAMMARS[language]
    module = importlib.import_module(module_name)
    lang = Language(getattr(module, function_name)())
    return Parser(lang), Query(lang, _query_source(query_file))


def _run_captures(query, root) -> list[tuple[object, str]]:
    """Run a query and return its captures as (node, capture_name) pairs."""
    from tree_sitter import QueryCursor

    captures = QueryCursor(query).captures(root)
    return [(node, name) for name, nodes in captures.items() for node in nodes]


def extract_tags(source: bytes, path: Path, rel_path: str) -> list[Tag]:
    """Extract definition and reference tags from one file's source.

    Returns an empty list for unsupported languages or unparseable content;
    extraction must never break the map build.
    """
    entry = LANGUAGES.get(path.suffix.lower())
    if entry is None:
        return []
    language, query_file = entry
    try:
        parser, query = _language_and_query(language, query_file)
        tree = parser.parse(source)
        captures = _run_captures(query, tree.root_node)
    except Exception:
        return []

    lines = source.decode("utf-8", errors="replace").splitlines()
    tags: list[Tag] = []
    for node, capture in captures:
        if capture.startswith("name.definition."):
            kind = "def"
        elif capture.startswith("name.reference."):
            kind = "ref"
        else:
            continue
        name = (node.text or b"").decode("utf-8", errors="replace")
        if not name:
            continue
        line = node.start_point[0] + 1
        text = ""
        if kind == "def" and 0 < line <= len(lines):
            text = lines[line - 1].strip()[:_LINE_TEXT_LIMIT]
        tags.append(Tag(rel_path=rel_path, name=name, kind=kind, line=line, text=text))
    return tags
