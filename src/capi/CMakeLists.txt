add_library(ninfer_engine_capi SHARED
  capi_error.cpp
  capi_lifecycle.cpp
  capi_prompt.cpp
  capi_generate.cpp
  capi_scoring.cpp
  capi_observability.cpp
)
set_target_properties(ninfer_engine_capi PROPERTIES
  OUTPUT_NAME "ninfer_engine"
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(ninfer_engine_capi PRIVATE NINFER_CAPI_EXPORTS=1)
ninfer_internal_includes(ninfer_engine_capi)
target_include_directories(ninfer_engine_capi PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ninfer_engine_capi PRIVATE
  ninfer_engine
  ninfer::json
  CUDA::cudart
)
if(TARGET ninfer_product_logging)
  target_compile_definitions(ninfer_engine_capi PRIVATE NINFER_CAPI_HAS_PRODUCT_STATS=1)
  target_link_libraries(ninfer_engine_capi PRIVATE ninfer_product_logging)
endif()

if(WIN32)
  target_sources(ninfer_engine_capi PRIVATE ninfer_engine.def)
  set_target_properties(ninfer_engine_capi PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib"
  )
endif()
