add_library(ninfer_linear_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/linear_test_common.cpp")
ninfer_test_includes(ninfer_linear_test_support)
ninfer_op_oracle_options(ninfer_linear_test_support)
target_link_libraries(ninfer_linear_test_support PUBLIC ninfer_ops)

ninfer_add_op_test(ninfer_linear_q4_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_q5_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q5_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_q6_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q6_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_q8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_nvfp4_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_nvfp4_a4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a4.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_nvfp4_bank_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_bank.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_fp8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_fp8_a8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_fp8_fp32_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_fp32.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_bf16_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_indexed_gather_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/gather/test.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_split_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_split_multi_output_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split_multi_output.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_split_two_output_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split_two_output.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_split_flash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split_flash.cpp"
  LIBRARIES ninfer_ops)

# Supplemental family fixtures for the RTX 5090 linear routes carried by the reviewed upstream
# (Inkling2 BF16 split/SwiGLU/pair/bias geometries, FP8 [14976,5120] multi-output split, NVFP4
# prefill extents). The flat suites above own the fork's established geometries; these targets
# reuse upstream's independent family fixtures, and CTest selects only the added geometries.
if(NINFER_TARGET STREQUAL "rtx5090")
  add_library(ninfer_linear_family_support STATIC
    "${CMAKE_CURRENT_LIST_DIR}/support.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/weights.cpp")
  ninfer_test_includes(ninfer_linear_family_support)
  ninfer_op_oracle_options(ninfer_linear_family_support)
  target_link_libraries(ninfer_linear_family_support PUBLIC ninfer_ops ninfer_op_suite)

  function(ninfer_linear_family_target target)
    add_executable(${target} ${ARGN})
    ninfer_test_includes(${target})
    ninfer_op_oracle_options(${target})
    target_link_libraries(${target} PRIVATE ninfer_linear_family_support)
  endfunction()

  function(ninfer_linear_family_test target name)
    add_test(NAME ${name} COMMAND ${target} ${ARGN})
    ninfer_set_op_test_properties(${name} 1 "")
  endfunction()

  ninfer_linear_family_target(ninfer_linear_split_family_test
    "${CMAKE_CURRENT_LIST_DIR}/split_family.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/split/runner.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/split/cases_segmented.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/split/cases_two_output.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/split/cases_multi_output.cpp")
  foreach(rows IN ITEMS 5120 8192)
    ninfer_linear_family_test(ninfer_linear_split_family_test
      ninfer_linear_split_bf16_${rows}x1024_test --format bf16 --shape ${rows} 1024)
  endforeach()
  foreach(rows IN ITEMS 8576 6528 5120 2048)
    ninfer_linear_family_test(ninfer_linear_split_family_test
      ninfer_linear_split_bf16_${rows}x2304_test --format bf16 --shape ${rows} 2304)
  endforeach()
  foreach(rows IN ITEMS 14976 2176)
    ninfer_linear_family_test(ninfer_linear_split_family_test
      ninfer_linear_split_fp8_${rows}x5120_test --format fp8 --shape ${rows} 5120)
  endforeach()
  ninfer_linear_family_test(ninfer_linear_split_family_test
    ninfer_linear_split_nvfp4_16384x5120_test --format nvfp4 --shape 16384 5120)

  ninfer_linear_family_target(ninfer_linear_swiglu_family_test
    "${CMAKE_CURRENT_LIST_DIR}/swiglu_family.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/swiglu/runner.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/swiglu/cases_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/swiglu/cases_nvfp4.cpp")
  ninfer_linear_family_test(ninfer_linear_swiglu_family_test
    ninfer_linear_swiglu_bf16_7168x1024_test --format bf16 --shape 7168 1024)
  ninfer_linear_family_test(ninfer_linear_swiglu_family_test
    ninfer_linear_swiglu_bf16_18432x2304_test --format bf16 --shape 18432 2304)
  ninfer_linear_family_test(ninfer_linear_swiglu_family_test
    ninfer_linear_swiglu_nvfp4_28672x5120_test --format nvfp4 --shape 28672 5120)
  ninfer_linear_family_test(ninfer_linear_swiglu_family_test
    ninfer_linear_swiglu_nvfp4_34816x5120_a16_test --format nvfp4 --shape 34816 5120
    --policy a16)

  ninfer_linear_family_target(ninfer_linear_pair_family_test
    "${CMAKE_CURRENT_LIST_DIR}/pair/test.cpp")
  ninfer_linear_family_test(ninfer_linear_pair_family_test
    ninfer_linear_pair_bf16_test --format bf16)

  ninfer_linear_family_target(ninfer_linear_bias_family_test
    "${CMAKE_CURRENT_LIST_DIR}/bias/test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/bias/cases_native.cpp")
  ninfer_linear_family_test(ninfer_linear_bias_family_test
    ninfer_linear_bias_bf16_test --format bf16)
endif()
