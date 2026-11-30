# Vendored zlib

NInfer vendors the zlib compression core for cpp-httplib's `gzip` and `deflate` content codings:

- upstream: <https://github.com/madler/zlib>
- release: `v1.3.1`, `zlib-1.3.1.tar.gz`
- tarball SHA-256: `9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23`
- license: zlib; see [LICENSE](LICENSE)

The `.c`/`.h` files and `LICENSE` are unchanged upstream files. Only the inflate/deflate core is
vendored: the `gz*.c` file API, `contrib/`, examples, tests and upstream build scripts are omitted
(`gzguts.h` stays because `zutil.c` includes it), and `zconf.h` is the distributed one, not a
configure output.

On Windows, `CMakeLists.txt` builds the static `ninfer_zlib` target, which
`cmake/Dependencies.cmake` links into `ninfer::httplib`; configuration does not download sources
or discover a system zlib there. Linux links the system zlib through pkg-config instead, the copy
its libcurl and FFmpeg already load.
