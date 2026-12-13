ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_snapshot.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/record_cases.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_record.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/weights.cpp"
  LIBRARIES ninfer_ops)
if(NINFER_TARGET STREQUAL "rtx5090")
  target_link_libraries(ninfer_gdn_input_proj_conv_record_test PRIVATE ninfer_linear_family_support)
endif()
