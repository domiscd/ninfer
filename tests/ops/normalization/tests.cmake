# Fork supplemental target: upstream normalization case files without another fork home.
ninfer_add_op_test(ninfer_normalization_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/weighted_sum_rmsnorm.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/scaled_residual_add_layer_norm.cpp"
  LIBRARIES ninfer_ops ninfer_op_suite)
