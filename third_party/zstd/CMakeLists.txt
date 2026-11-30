# The single-threaded zstd library (compression and decompression), built static for
# cpp-httplib's zstd coding on Windows; Linux links the system libzstd. Legacy formats, the
# dictionary builder, the deprecated API and the x86-64 assembly decoder are not built; see
# README.ninfer.md.
add_library(ninfer_zstd STATIC
  lib/common/debug.c
  lib/common/entropy_common.c
  lib/common/error_private.c
  lib/common/fse_decompress.c
  lib/common/pool.c
  lib/common/threading.c
  lib/common/xxhash.c
  lib/common/zstd_common.c
  lib/compress/fse_compress.c
  lib/compress/hist.c
  lib/compress/huf_compress.c
  lib/compress/zstd_compress.c
  lib/compress/zstd_compress_literals.c
  lib/compress/zstd_compress_sequences.c
  lib/compress/zstd_compress_superblock.c
  lib/compress/zstd_double_fast.c
  lib/compress/zstd_fast.c
  lib/compress/zstd_lazy.c
  lib/compress/zstd_ldm.c
  lib/compress/zstd_opt.c
  lib/compress/zstd_preSplit.c
  lib/compress/zstdmt_compress.c
  lib/decompress/huf_decompress.c
  lib/decompress/zstd_ddict.c
  lib/decompress/zstd_decompress.c
  lib/decompress/zstd_decompress_block.c
)
target_include_directories(ninfer_zstd SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/lib)
# XXH_NAMESPACE keeps zstd's xxHash symbols apart from any other xxHash copy in a process, as
# upstream's own build does.
target_compile_definitions(ninfer_zstd PRIVATE
  ZSTD_DISABLE_ASM
  ZSTD_LEGACY_SUPPORT=0
  XXH_NAMESPACE=ZSTD_)
set_target_properties(ninfer_zstd PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(ninfer_zstd PRIVATE /W0)
else()
  target_compile_options(ninfer_zstd PRIVATE -w)
endif()
