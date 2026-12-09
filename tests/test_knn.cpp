// tests/test_knn.cpp
// Tests du kNN (sujet 2.a) sur de petits jeux 1D / 2D construits à la main :
// vote majoritaire, règle d'égalité, classement complet, choix de la distance.
// Dépendances : test_framework.hpp, knn (common/dataset, common/distance).
// Auteur : Ghiles Djennad.

#include "test_framework.hpp"
#include "knn/knn.hpp"

using namespace rf;

// Petit dataset 2D fabriqué à la main : chaque point a un label
static Dataset makeDataset(const std::vector<std::pair<Features, int>>& points) {
    Dataset data;
    int index = 1;
    for (const auto& [features, label] : points) {
        data.push_back(Sample{label, index++, features});
    }
    return data;
}

// Deux nuages bien séparés : classe 0 autour de (0,0), classe 1 autour de (10,10)
static Dataset twoClusters() {
    return makeDataset({
        {{0.0, 0.0}, 0}, {{1.0, 0.0}, 0}, {{0.0, 1.0}, 0},
        {{10.0, 10.0}, 1}, {{11.0, 10.0}, 1}, {{10.0, 11.0}, 1},
    });
}

// Un point près d'un nuage doit recevoir la classe de ce nuage
static void testPredictTwoClusters() {
    for (int k : {1, 3}) {
        KnnClassifier knn(k, euclidean);
        knn.fit(twoClusters());
        CHECK(knn.predict({0.5, 0.5}) == 0);
        CHECK(knn.predict({10.5, 10.5}) == 1);
    }
}

// Avec k = 1, un point de la base est son propre plus proche voisin
static void testK1ReturnsOwnLabel() {
    const Dataset data = twoClusters();
    KnnClassifier knn(1, euclidean);
    knn.fit(data);
    for (const Sample& s : data) {
        CHECK(knn.predict(s.features) == s.label);
    }
}

// La majorité l'emporte : 1 voisin très proche de classe 1, mais 2 voisins de classe 0
static void testMajorityWins() {
    const Dataset data = makeDataset({
        {{0.1}, 1},             // le plus proche de 0, seul de sa classe
        {{0.5}, 0}, {{0.6}, 0}, // un peu plus loin, mais deux voix
        {{9.0}, 1},
    });
    KnnClassifier k1(1, euclidean);
    k1.fit(data);
    CHECK(k1.predict({0.0}) == 1);  // k = 1 : on suit le plus proche

    KnnClassifier k3(3, euclidean);
    k3.fit(data);
    CHECK(k3.predict({0.0}) == 0);  // k = 3 : 2 voix contre 1
}

// Égalité : avec k = 2 et un voisin de chaque classe, on suit le plus proche
static void testTieGoesToNearestNeighbor() {
    const Dataset data = makeDataset({{{1.0}, 0}, {{2.0}, 1}});
    KnnClassifier knn(2, euclidean);
    knn.fit(data);
    CHECK(knn.predict({0.0}) == 0);  // classe 0 à distance 1, classe 1 à distance 2
    CHECK(knn.predict({3.0}) == 1);  // classe 1 à distance 1, classe 0 à distance 2
}

// rankIndices / rankLabels : toute la base, du plus proche au plus éloigné
static void testRanking() {
    const Dataset data = makeDataset({{{5.0}, 2}, {{1.0}, 0}, {{3.0}, 1}});
    KnnClassifier knn(1, euclidean);
    knn.fit(data);

    const std::vector<int> indices = knn.rankIndices({0.0});
    CHECK(indices.size() == 3);
    CHECK(indices[0] == 1 && indices[1] == 2 && indices[2] == 0);

    const std::vector<int> labels = knn.rankLabels({0.0});
    CHECK(labels.size() == 3);
    CHECK(labels[0] == 0 && labels[1] == 1 && labels[2] == 2);
}

// La distance passée au constructeur est bien celle utilisée
static void testDistanceChangesResult() {
    // Depuis (0,0) : A = (3,3) -> L1 = 6, L2 = 4.24 ; B = (0,5) -> L1 = 5, L2 = 5
    const Dataset data = makeDataset({{{3.0, 3.0}, 0}, {{0.0, 5.0}, 1}});
    KnnClassifier l1(1, manhattan);
    l1.fit(data);
    CHECK(l1.predict({0.0, 0.0}) == 1);  // L1 : B est plus proche

    KnnClassifier l2(1, euclidean);
    l2.fit(data);
    CHECK(l2.predict({0.0, 0.0}) == 0);  // L2 : A est plus proche
}

// k plus grand que la base : on utilise toute la base sans planter.
// Les 6 formes votent (3 contre 3) : l'égalité va au plus proche, la classe 0.
static void testKLargerThanTrainingSet() {
    KnnClassifier knn(100, euclidean);
    knn.fit(twoClusters());
    CHECK(knn.predict({0.5, 0.5}) == 0);
}

// Erreurs : k = 0, predict() avant fit(), base d'apprentissage vide
static void testErrors() {
    CHECK_THROWS(KnnClassifier(0, euclidean));
    KnnClassifier knn(1, euclidean);
    CHECK_THROWS(knn.predict({0.0}));   // fit() pas encore appelé
    CHECK_THROWS(knn.fit(Dataset{}));
}

int main() {
    testPredictTwoClusters();
    testK1ReturnsOwnLabel();
    testMajorityWins();
    testTieGoesToNearestNeighbor();
    testRanking();
    testDistanceChangesResult();
    testKLargerThanTrainingSet();
    testErrors();
    return testResult();
}