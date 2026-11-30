#include "ops/suite.h"

// Fork supplemental driver. Flat tests/ops/test_*.cpp files and ninfer_draft_normalization_test
// own the other normalization case files; only those without another home are registered here.
void add_weighted_sum_rmsnorm_cases(ninfer::test::OpSuite&);
void add_scaled_residual_add_cases(ninfer::test::OpSuite&);

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_weighted_sum_rmsnorm_cases(suite);
    add_scaled_residual_add_cases(suite);
    return suite.main(argc, argv);
}
