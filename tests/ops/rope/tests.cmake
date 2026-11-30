# Fork supplemental target: upstream RoPE case files without another fork home.
ninfer_add_op_test(ninfer_rope_2d_interleaved_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/rope_2d_interleaved.cpp"
  LIBRARIES ninfer_ops ninfer_op_suite)
