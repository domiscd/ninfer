# Vendored zstd

NInfer vendors the Zstandard library for cpp-httplib's `zstd` content coding:

- upstream: <https://github.com/facebook/zstd>
- release: `v1.5.7`, `zstd-1.5.7.tar.gz`
- tarball SHA-256: `eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3`
  (matches the release's published `.sha256`)
- license: BSD-3-Clause, chosen from upstream's BSD/GPLv2 dual license; see [LICENSE](LICENSE)

The files under `lib/` and `LICENSE` are unchanged upstream files. Only `lib/common`,
`lib/compress`, `lib/decompress` and the public headers are vendored; `lib/legacy`,
`lib/dictBuilder`, `lib/deprecated`, `lib/dll`, the x86-64 assembly decoder
(`huf_decompress_amd64.S`), programs, tests and build scripts are omitted.

On Windows, `CMakeLists.txt` builds the static `ninfer_zstd` target single-threaded, with
`ZSTD_DISABLE_ASM`, `ZSTD_LEGACY_SUPPORT=0` and `XXH_NAMESPACE=ZSTD_`, and
`cmake/Dependencies.cmake` links it into `ninfer::httplib`; configuration does not download
sources or discover a system zstd there. Linux links the system libzstd (1.4 or later) through
pkg-config instead, the copy its libcurl normally loads.
