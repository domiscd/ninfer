target_sources(ninfer_model_loading PRIVATE
  muse_glimmer/frontend/resources.cpp
  muse_glimmer/frontend/processor_config.cpp
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/definition.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/overlays.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/text.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/parallel/plan.cpp")
