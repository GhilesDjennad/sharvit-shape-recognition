// tests/test_distance.cpp
// Tests des distances L1, L2 et Lp (common/distance) sur des valeurs calculées
// à la main, et vérification des propriétés d'une distance.
// Dépendances : test_framework.hpp, common/distance.
// Auteur : Ghiles Djennad.

#include "test_framework.hpp"
#include "common/distance.hpp"

#include <cmath>

using namespace rf;

// Précision utilisée pour comparer des réels (jamais de == entre deux double)
static const double kEps = 1e-9;

// Exemple calculable à la main : de (0,0) à (3,4)
// L1 = 3 + 4 = 7 ; L2 = sqrt(9 + 16) = 5 (triangle 3-4-5)
static void testKnownValues() {
    const Features a = {0, 0};
    const Features b = {3, 4};
    CHECK_NEAR(manhattan(a, b), 7.0, kEps);
    CHECK_NEAR(euclidean(a, b), 5.0, kEps);
    // L3 = (27 + 64)^(1/3) = 91^(1/3)
    CHECK_NEAR(minkowski(a, b, 3), std::cbrt(91.0), kEps);
}

// Les écarts négatifs doivent compter en valeur absolue
static void testNegativeDifferences() {
    const Features a = {1, -2, 3};
    const Features b = {-1, 2, 3};
    CHECK_NEAR(manhattan(a, b), 6.0, kEps);              // 2 + 4 + 0
    CHECK_NEAR(euclidean(a, b), std::sqrt(20.0), kEps);  // 4 + 16 + 0
}

// Propriétés d'une distance, vérifiées pour L1, L2 et L3
static void testDistanceProperties() {
    const Features a = {0.5, 1.5, -2.0, 4.0};
    const Features b = {1.0, -0.5, 3.0, 2.0};
    const Features c = {-1.0, 2.0, 0.0, 1.0};

    for (double p : {1.0, 2.0, 3.0}) {
        const DistanceFn d = distanceLp(p);
        CHECK_NEAR(d(a, a), 0.0, kEps);                  // d(x, x) = 0
        CHECK(d(a, b) > 0.0);                            // d(x, y) > 0 si x != y
        CHECK_NEAR(d(a, b), d(b, a), kEps);              // symétrie
        CHECK(d(a, c) <= d(a, b) + d(b, c) + kEps);      // inégalité triangulaire
    }
}

// minkowski avec p = 1 ou p = 2 doit retrouver L1 et L2
static void testMinkowskiGeneralizesL1L2() {
    const Features a = {0.3, -1.2, 5.0};
    const Features b = {2.1, 0.4, -1.0};
    CHECK_NEAR(minkowski(a, b, 1), manhattan(a, b), kEps);
    CHECK_NEAR(minkowski(a, b, 2), euclidean(a, b), kEps);
}

// distanceLp doit renvoyer la bonne fonction
static void testDistanceLp() {
    const Features a = {0, 0};
    const Features b = {3, 4};
    CHECK_NEAR(distanceLp(1)(a, b), 7.0, kEps);
    CHECK_NEAR(distanceLp(2)(a, b), 5.0, kEps);
    CHECK_NEAR(distanceLp(3)(a, b), std::cbrt(91.0), kEps);
}

// Cas d'erreur : tailles différentes, p < 1
static void testErrors() {
    const Features a = {1, 2, 3};
    const Features b = {1, 2};
    CHECK_THROWS(manhattan(a, b));
    CHECK_THROWS(euclidean(a, b));
    CHECK_THROWS(minkowski(a, b, 3));
    CHECK_THROWS(minkowski(a, a, 0.5));
    CHECK_THROWS(distanceLp(0.5));
}

int main() {
    testKnownValues();
    testNegativeDifferences();
    testDistanceProperties();
    testMinkowskiGeneralizesL1L2();
    testDistanceLp();
    testErrors();
    return testResult();
}