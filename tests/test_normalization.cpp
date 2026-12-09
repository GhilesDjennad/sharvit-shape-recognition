// tests/test_normalization.cpp
// Tests du z-score (common/normalization) : moyenne et écart-type calculés à la main,
// composantes constantes mises à 0, paramètres de l'apprentissage appliqués au test.
// Dépendances : test_framework.hpp, common/normalization.
// Auteur : Ghiles Djennad.

#include "test_framework.hpp"
#include "common/normalization.hpp"

#include <cmath>

using namespace rf;

static const double kEps = 1e-9;

// Petit dataset fabriqué à la main (le label ne sert pas ici)
static Dataset makeDataset(const std::vector<Features>& vectors) {
    Dataset data;
    for (const Features& f : vectors) {
        data.push_back(Sample{0, 1, f});
    }
    return data;
}

// Moyenne et écart-type calculés à la main
// composante 0 : {1, 3, 5} -> moyenne 3, écart-type sqrt((4+0+4)/3) = sqrt(8/3)
// composante 1 : {10, 10, 10} -> moyenne 10, écart-type 0
static void testFitNormalizer() {
    const Dataset train = makeDataset({{1, 10}, {3, 10}, {5, 10}});
    const Normalizer n = fitNormalizer(train);
    CHECK(n.mean.size() == 2);
    CHECK_NEAR(n.mean[0], 3.0, kEps);
    CHECK_NEAR(n.mean[1], 10.0, kEps);
    CHECK_NEAR(n.stddev[0], std::sqrt(8.0 / 3.0), kEps);
    CHECK_NEAR(n.stddev[1], 0.0, kEps);
}

// Après normalisation, chaque composante a une moyenne 0 et un écart-type 1
static void testNormalizedHasZeroMeanUnitStddev() {
    const Dataset train = makeDataset({{1, 200, -3}, {4, 100, 0}, {7, 600, 3}, {2, 300, 6}});
    const Dataset normalized = normalize(train, fitNormalizer(train));
    const Normalizer check = fitNormalizer(normalized);
    for (std::size_t j = 0; j < 3; ++j) {
        CHECK_NEAR(check.mean[j], 0.0, kEps);
        CHECK_NEAR(check.stddev[j], 1.0, kEps);
    }
}

// Composante constante ou quasi constante (comme la composante 0 de SA) -> 0, jamais NaN
static void testConstantComponents() {
    const Dataset train = makeDataset({{1.0, 0.999997, 2}, {1.0, 1.0, 4}, {1.0, 0.999999, 6}});
    const Dataset normalized = normalize(train, fitNormalizer(train));
    for (const Sample& s : normalized) {
        CHECK_NEAR(s.features[0], 0.0, kEps);  // écart-type exactement nul
        CHECK_NEAR(s.features[1], 0.0, kEps);  // écart-type ~1e-6, sous le seuil
        CHECK(!std::isnan(s.features[2]));
    }
}

// Les paramètres appris sur l'apprentissage s'appliquent tels quels au test
static void testAppliesTrainParametersToTest() {
    const Dataset train = makeDataset({{0}, {2}, {4}});   // moyenne 2, écart-type sqrt(8/3)
    const Dataset test = makeDataset({{2}, {10}});
    const Dataset normalized = normalize(test, fitNormalizer(train));
    CHECK_NEAR(normalized[0].features[0], 0.0, kEps);
    CHECK_NEAR(normalized[1].features[0], 8.0 / std::sqrt(8.0 / 3.0), kEps);
}

// Les données d'origine ne doivent pas être modifiées
static void testDoesNotModifyInput() {
    const Dataset train = makeDataset({{1}, {3}});
    normalize(train, fitNormalizer(train));
    CHECK_NEAR(train[0].features[0], 1.0, kEps);
}

// Erreurs : base d'apprentissage vide, vecteur de taille incompatible
static void testErrors() {
    CHECK_THROWS(fitNormalizer(Dataset{}));
    const Normalizer n = fitNormalizer(makeDataset({{1, 2}, {3, 4}}));
    CHECK_THROWS(normalize(makeDataset({{1, 2, 3}}), n));
}

int main() {
    testFitNormalizer();
    testNormalizedHasZeroMeanUnitStddev();
    testConstantComponents();
    testAppliesTrainParametersToTest();
    testDoesNotModifyInput();
    testErrors();
    return testResult();
}