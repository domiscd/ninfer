#include "ops/suite.h"

// Fork supplemental driver. test_gate.cpp, test_conv.cpp and test_state_extract.cpp keep their own
// fork mains; only upstream's lookup case file, which has no fork equivalent, is registered here.
void add_ple_lookup_cases(ninfer::test::OpSuite&);

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_ple_lookup_cases(suite);
    return suite.main(argc, argv);
}
