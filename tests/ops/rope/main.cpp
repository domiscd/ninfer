#include "ops/suite.h"

// Fork supplemental driver. test_rope.cpp, test_rmsnorm_rope.cpp and ninfer_draft_rope_test own
// the other RoPE case files; only those without another home are registered here.
void add_rope_2d_interleaved_cases(ninfer::test::OpSuite&);

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_rope_2d_interleaved_cases(suite);
    return suite.main(argc, argv);
}
