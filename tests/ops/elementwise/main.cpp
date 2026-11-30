#include "ops/suite.h"

// Fork supplemental driver. The fork's flat tests/ops/test_*.cpp files own the other elementwise
// Ops; only upstream case files without a flat equivalent are registered here.
void add_logit_softcap_cases(ninfer::test::OpSuite&);

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_logit_softcap_cases(suite);
    return suite.main(argc, argv);
}
