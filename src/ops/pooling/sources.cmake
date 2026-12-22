target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/audio_gemma4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/pooling.cu"
  "${CMAKE_CURRENT_LIST_DIR}/vision_gemma4.cu"
)
