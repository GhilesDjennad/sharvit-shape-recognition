// tests/test_kmeans.cpp
// Tests du k-means sur de petites données inventées dont on connaît la réponse.
#include "test_framework.hpp"
#include "kmeans/kmeans.hpp"

#include <vector>

namespace {

const double kEps = 1e-9;

// Construit un dataset à partir de points (label et index sans importance pour k-means)
rf::Dataset makeDataset(const std::vector<rf::Features>& points,
                        const std::vector<int>& labels = {}) {
    rf::Dataset data;
    for (std::size_t i = 0; i < points.size(); ++i) {
        rf::Sample s;
        s.label = labels.empty() ? 0 : labels[i];
        s.index = static_cast<int>(i) + 1;
        s.features = points[i];
        data.push_back(s);
    }
    return data;
}

// Exemple de l'annexe : {1, 2, 3, 10, 11, 12} en 1D
rf::Dataset example1D() {
    return makeDataset({{1}, {2}, {3}, {10}, {11}, {12}});
}

// Recalcule J_e à la main à partir de l'affectation et des centres renvoyés
double recomputeSse(const rf::Dataset& data, const rf::KMeansResult& r) {
    double sse = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const rf::Features& m = r.centroids[r.assignment[i]];
        for (std::size_t j = 0; j < m.size(); ++j) {
            const double diff = data[i].features[j] - m[j];
            sse += diff * diff;
        }
    }
    return sse;
}

// true si chacun des k clusters contient au moins une forme
bool noEmptyCluster(const rf::KMeansResult& r, int k) {
    std::vector<int> sizes(k, 0);
    for (int c : r.assignment) {
        if (c < 0 || c >= k) return false;
        ++sizes[c];
    }
    for (int s : sizes) {
        if (s == 0) return false;
    }
    return true;
}

void testExample1D() {
    const rf::Dataset data = example1D();
    // Quelle que soit l'initialisation, on doit trouver {1,2,3} / {10,11,12}, J_e = 4
    for (unsigned seed = 0; seed < 10; ++seed) {
        rf::KMeansResult r = rf::kmeans(data, 2, 100, seed);
        CHECK(r.assignment.size() == 6);
        CHECK(r.centroids.size() == 2);
        // Les 3 petits ensemble, les 3 grands ensemble, et les deux groupes séparés
        CHECK(r.assignment[0] == r.assignment[1]);
        CHECK(r.assignment[1] == r.assignment[2]);
        CHECK(r.assignment[3] == r.assignment[4]);
        CHECK(r.assignment[4] == r.assignment[5]);
        CHECK(r.assignment[0] != r.assignment[3]);
        // Centres 2 et 11
        CHECK_NEAR(r.centroids[r.assignment[0]][0], 2.0, kEps);
        CHECK_NEAR(r.centroids[r.assignment[3]][0], 11.0, kEps);
        // J_e = (1 + 0 + 1) + (1 + 0 + 1) = 4
        CHECK_NEAR(r.sse, 4.0, kEps);
        CHECK(r.iterations >= 1 && r.iterations <= 100);
    }
}

void testReproducible() {
    const rf::Dataset data = makeDataset({{0, 0}, {1, 0}, {0, 1}, {5, 5}, {6, 5}, {5, 6}, {9, 0}, {9, 1}});
    rf::KMeansResult a = rf::kmeans(data, 3, 100, 123);
    rf::KMeansResult b = rf::kmeans(data, 3, 100, 123);
    CHECK(a.assignment == b.assignment);
    CHECK(a.centroids == b.centroids);  // calculs identiques -> bits identiques
    CHECK(a.iterations == b.iterations);
    CHECK_NEAR(a.sse, b.sse, kEps);
}

void testLabelsNotUsed() {
    // Mêmes points, labels différents : le k-means doit donner exactement la même chose
    const std::vector<rf::Features> points = {{1}, {2}, {3}, {10}, {11}, {12}};
    rf::KMeansResult a = rf::kmeans(makeDataset(points, {0, 0, 0, 1, 1, 1}), 2, 100, 5);
    rf::KMeansResult b = rf::kmeans(makeDataset(points, {4, 2, 0, 3, 1, 5}), 2, 100, 5);
    CHECK(a.assignment == b.assignment);
    CHECK_NEAR(a.sse, b.sse, kEps);
}

void testLimitCases() {
    const rf::Dataset data = example1D();

    // k = n : chaque forme est son propre centre, J_e = 0
    rf::KMeansResult all = rf::kmeans(data, 6, 100, 0);
    CHECK_NEAR(all.sse, 0.0, kEps);

    // k = 1 : un seul centre = moyenne globale (39 / 6 = 6,5)
    rf::KMeansResult one = rf::kmeans(data, 1, 100, 0);
    CHECK_NEAR(one.centroids[0][0], 6.5, kEps);
    // J_e = somme des (x - 6,5)^2 = 30,25 + 20,25 + 12,25 + 12,25 + 20,25 + 30,25
    CHECK_NEAR(one.sse, 125.5, kEps);

    // maxIterations = 1 : on s'arrête tôt, mais J_e reste cohérent avec le résultat
    rf::KMeansResult early = rf::kmeans(data, 2, 1, 3);
    CHECK(early.iterations == 1);
    CHECK_NEAR(early.sse, recomputeSse(data, early), kEps);
}

void testErrors() {
    const rf::Dataset data = example1D();
    CHECK_THROWS(rf::kmeans(data, 0, 100, 0));             // k <= 0
    CHECK_THROWS(rf::kmeans(data, 7, 100, 0));             // k > n
    CHECK_THROWS(rf::kmeans(data, 2, 0, 0));               // maxIterations <= 0
    CHECK_THROWS(rf::kmeans(rf::Dataset{}, 1, 100, 0));    // dataset vide
    CHECK_THROWS(rf::kmeans(makeDataset({{1, 2}, {3}}), 1, 100, 0));  // dimensions différentes
}

void testKMeansPlusPlus1D() {
    // Même résultat que l'init aléatoire sur l'exemple de l'annexe
    const rf::Dataset data = example1D();
    for (unsigned seed = 0; seed < 10; ++seed) {
        rf::KMeansResult r = rf::kmeans(data, 2, 100, seed, rf::KMeansInit::KMeansPlusPlus);
        CHECK(r.assignment[0] == r.assignment[2]);
        CHECK(r.assignment[3] == r.assignment[5]);
        CHECK(r.assignment[0] != r.assignment[3]);
        CHECK_NEAR(r.sse, 4.0, kEps);
    }
}

void testKMeansPlusPlusNeverPicksZeroWeight() {
    // {0, 0, 0, 5}, k = 2. Si le 1er centre est 0, les autres 0 ont D = 0 :
    // seul 5 peut être tiré. Si le 1er centre est 5, le 2e est forcément un 0.
    // Donc k-means++ trouve TOUJOURS {0,0,0} / {5}, J_e = 0.
    // (L'init aléatoire, elle, peut tirer deux 0 et échouer.)
    const rf::Dataset data = makeDataset({{0}, {0}, {0}, {5}});
    for (unsigned seed = 0; seed < 20; ++seed) {
        rf::KMeansResult r = rf::kmeans(data, 2, 100, seed, rf::KMeansInit::KMeansPlusPlus);
        CHECK(r.assignment[0] == r.assignment[1]);
        CHECK(r.assignment[1] == r.assignment[2]);
        CHECK(r.assignment[0] != r.assignment[3]);
        CHECK_NEAR(r.sse, 0.0, kEps);
    }
}

void testKMeansPlusPlusAllIdentical() {
    // 4 points identiques, k = 2 : après le 1er centre, la somme des D^2 vaut 0.
    // Le tirage proportionnel est impossible -> tirage uniforme parmi les non choisis.
    const rf::Dataset data = makeDataset({{3, 3}, {3, 3}, {3, 3}, {3, 3}});
    for (unsigned seed = 0; seed < 10; ++seed) {
        rf::KMeansResult r = rf::kmeans(data, 2, 100, seed, rf::KMeansInit::KMeansPlusPlus);
        CHECK(r.centroids.size() == 2);
        CHECK(r.assignment.size() == 4);
        CHECK_NEAR(r.centroids[0][0], 3.0, kEps);
        CHECK_NEAR(r.centroids[1][1], 3.0, kEps);
        CHECK_NEAR(r.sse, 0.0, kEps);
    }
    // Cas partiel : 2 valeurs distinctes, k = 3 -> somme des D^2 nulle pour le 3e centre
    const rf::Dataset twoValues = makeDataset({{1}, {1}, {1}, {7}, {7}});
    rf::KMeansResult r = rf::kmeans(twoValues, 3, 100, 4, rf::KMeansInit::KMeansPlusPlus);
    CHECK(r.centroids.size() == 3);
    CHECK_NEAR(r.sse, 0.0, kEps);
}

void testKMeansPlusPlusTwoClouds() {
    // Deux nuages 2D bien séparés : chaque nuage forme un cluster
    const rf::Dataset data = makeDataset({{0, 0}, {1, 0}, {0, 1}, {1, 1},
                                          {20, 20}, {21, 20}, {20, 21}, {21, 21}});
    for (unsigned seed = 0; seed < 10; ++seed) {
        rf::KMeansResult r = rf::kmeans(data, 2, 100, seed, rf::KMeansInit::KMeansPlusPlus);
        for (int i = 1; i < 4; ++i) {
            CHECK(r.assignment[i] == r.assignment[0]);
            CHECK(r.assignment[i + 4] == r.assignment[4]);
        }
        CHECK(r.assignment[0] != r.assignment[4]);
        CHECK_NEAR(r.sse, 4 * 0.5 + 4 * 0.5, kEps);  // chaque point à distance^2 0,5 de son centre
    }
}

void testKMeansPlusPlusReproducible() {
    const rf::Dataset data = makeDataset({{0, 0}, {1, 0}, {0, 1}, {5, 5}, {6, 5}, {5, 6}, {9, 0}, {9, 1}});
    rf::KMeansResult a = rf::kmeans(data, 3, 100, 77, rf::KMeansInit::KMeansPlusPlus);
    rf::KMeansResult b = rf::kmeans(data, 3, 100, 77, rf::KMeansInit::KMeansPlusPlus);
    CHECK(a.assignment == b.assignment);
    CHECK(a.centroids == b.centroids);
}

void testEmptyClusterRandomInit() {
    // {0, 0, 0, 10}, k = 2, init aléatoire : environ une graine sur deux tire deux 0
    // comme centres. Tout va alors dans le cluster 0 et le cluster 1 est vide :
    // son centre est replacé sur la forme la plus éloignée (10).
    // Résultat attendu pour TOUTES les graines : {0,0,0} / {10}, J_e = 0.
    const rf::Dataset data = makeDataset({{0}, {0}, {0}, {10}});
    for (unsigned seed = 0; seed < 20; ++seed) {
        rf::KMeansResult r = rf::kmeans(data, 2, 100, seed);
        CHECK(noEmptyCluster(r, 2));
        CHECK(r.assignment[0] == r.assignment[1]);
        CHECK(r.assignment[1] == r.assignment[2]);
        CHECK(r.assignment[0] != r.assignment[3]);
        CHECK_NEAR(r.sse, 0.0, kEps);
    }
}

void testEmptyClusterIdenticalPoints() {
    // 4 points identiques, k = 2 : sans réparation, tout irait dans le cluster 0.
    // Avec réparation + "on reste dans son cluster en cas d'égalité", l'algorithme
    // se stabilise vite (pas d'oscillation jusqu'à maxIterations).
    const rf::Dataset data = makeDataset({{3, 3}, {3, 3}, {3, 3}, {3, 3}});
    for (unsigned seed = 0; seed < 10; ++seed) {
        for (rf::KMeansInit init : {rf::KMeansInit::RandomSamples, rf::KMeansInit::KMeansPlusPlus}) {
            rf::KMeansResult r = rf::kmeans(data, 2, 100, seed, init);
            CHECK(noEmptyCluster(r, 2));
            CHECK(r.iterations < 100);
            CHECK_NEAR(r.sse, 0.0, kEps);
        }
    }
    // k = n avec des doublons : chaque cluster reçoit exactement une forme
    const rf::Dataset pairs = makeDataset({{1}, {1}, {2}, {2}});
    for (unsigned seed = 0; seed < 10; ++seed) {
        rf::KMeansResult r = rf::kmeans(pairs, 4, 100, seed);
        CHECK(noEmptyCluster(r, 4));
        CHECK_NEAR(r.sse, 0.0, kEps);
    }
}

}  // namespace

int main() {
    testExample1D();
    testReproducible();
    testLabelsNotUsed();
    testLimitCases();
    testErrors();
    testKMeansPlusPlus1D();
    testKMeansPlusPlusNeverPicksZeroWeight();
    testKMeansPlusPlusAllIdentical();
    testKMeansPlusPlusTwoClouds();
    testKMeansPlusPlusReproducible();
    testEmptyClusterRandomInit();
    testEmptyClusterIdenticalPoints();
    return testResult();
}
