Licenses of the Linux benchmark runtime (runtime/python)
=======================================================

runtime/python is python-build-standalone cpython-3.11.15+20260610
(x86_64-unknown-linux-gnu, install_only_stripped), downloaded by scripts/pack_distro.sh:
https://github.com/astral-sh/python-build-standalone

The LICENSE.*.txt files next to this one are copied from the "python/licenses/" folder of the
matching full archive (cpython-3.11.15+20260610-x86_64-unknown-linux-gnu-pgo+lto-full.tar.zst)
and cover CPython and the libraries linked into it: bzip2, expat, libedit (instead of GNU
readline), libffi, liblzma, libuuid, mpdecimal, ncurses, OpenSSL 3, SQLite, Tcl/Tk/Tix,
libX11 / libXau / libxcb, zlib. All are notice-only licenses.

Removed from the packed runtime by scripts/pack_distro.sh:
  lib/python3.11/lib-dynload/_dbm.*.so   Berkeley DB (Sleepycat license, source-availability
                                          condition) — the benchmark does not use dbm.
GNU readline and GNU dbm are not part of this build (python-build-standalone links libedit
and disables _gdbm).
