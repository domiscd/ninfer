# Fork supplemental target: upstream elementwise case files without a flat fork equivalent.
ninfer_add_op_test(ninfer_elementwise_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/logit_softcap.cpp"
  LIBRARIES ninfer_ops ninfer_op_suite)
