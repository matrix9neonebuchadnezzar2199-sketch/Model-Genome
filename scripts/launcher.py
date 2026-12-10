"""PyInstaller entry point.

Frozen executables do not treat ``scripts/`` as a package, so this module
uses an absolute import only.
"""
from __future__ import annotations

from model_genome.cli import main

if __name__ == "__main__":
    main()
