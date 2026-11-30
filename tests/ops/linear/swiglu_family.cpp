#include "ops/linear/swiglu/runner.h"

// Supplemental driver: the fork's linear_swiglu suites own the established geometries. This
// target reuses the upstream family fixtures; CTest selects only the geometries added with the
// sync.
int main(int argc, char** argv) {
    using namespace ninfer::test::linear_swiglu;
    Suite suite;
    add_bf16_cases(suite);
    add_nvfp4_cases(suite);
    return suite.main(argc, argv);
}
