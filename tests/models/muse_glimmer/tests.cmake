ninfer_add_test(ninfer_muse_glimmer_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES ninfer_model_control ninfer_jinja ninfer_grammar ninfer::json)
set_tests_properties(ninfer_muse_glimmer_frontend_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

ninfer_add_test(ninfer_muse_glimmer_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer_engine
  NEEDS_SOURCE_DIR)
set_tests_properties(ninfer_muse_glimmer_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")
