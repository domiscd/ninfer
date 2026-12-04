#include "mix/fp8/support.h"

// RTX 5090 / PRO 6000 FP8 row-scaled HC mixing (H=5120/rank 640 and H=2048/rank 256).
int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    suite.filter("width");
    ninfer::test::hc::add_fp8_mix_cases(suite);
    return suite.main(argc, argv);
}
