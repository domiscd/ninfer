#include "ops/linear/split/runner.h"

// Supplemental driver: the fork's flat split suites own the established geometries. This target
// reuses the upstream family fixtures; CTest selects only the geometries added with the sync.
int main(int argc, char** argv) {
    using namespace ninfer::test::linear_split;
    Suite suite;
    add_segmented_cases(suite);
    add_two_output_cases(suite);
    add_multi_output_cases(suite);
    return suite.main(argc, argv);
}
