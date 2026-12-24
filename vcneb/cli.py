"""Legacy command defaults for callers of vcneb.cli."""

from phoneb.cli import build_parser as _parser, varneb_main as main
from phoneb import cli as _cli


def build_parser():
    return _parser("varneb")


def __getattr__(name):
    return getattr(_cli, name)
