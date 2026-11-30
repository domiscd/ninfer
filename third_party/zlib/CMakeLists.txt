# zlib's inflate/deflate core, built static for cpp-httplib's gzip and deflate codings on
# Windows; Linux links the system zlib. The gz* file API, contrib code and upstream build scripts
# are not vendored; see README.ninfer.md.
add_library(ninfer_zlib STATIC
  adler32.c
  compress.c
  crc32.c
  deflate.c
  infback.c
  inffast.c
  inflate.c
  inftrees.c
  trees.c
  uncompr.c
  zutil.c
)
target_include_directories(ninfer_zlib SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(ninfer_zlib PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_definitions(ninfer_zlib PRIVATE _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE)
  target_compile_options(ninfer_zlib PRIVATE /W0)
else()
  target_compile_options(ninfer_zlib PRIVATE -w)
endif()
