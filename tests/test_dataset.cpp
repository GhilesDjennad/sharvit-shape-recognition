#include "test_framework.hpp"
#include "common/dataset.hpp"

using namespace rf;
// Chaque méthode doit donner le nom de son dossier dans data/
static void testMethodName() {
    CHECK(methodName(Method::ART) == "ART");
    CHECK(methodName(Method::ZRK) == "ZRK");
    CHECK(methodName(Method::GFD) == "GFD");
    CHECK(methodName(Method::YNG) == "YNG");
    CHECK(methodName(Method::SA) == "SA");
}

// Un nom par méthode, sans doublon : chaque méthode a bien son propre dossier
static void testMethodNamesAreDistinct() {
    for (std::size_t i = 0; i < kAllMethods.size(); ++i)
        for (std::size_t j = i + 1; j < kAllMethods.size(); ++j)
            CHECK(methodName(kAllMethods[i]) != methodName(kAllMethods[j]));
}

int main() {
    testMethodName();
    testMethodNamesAreDistinct();
    return testResult();
}