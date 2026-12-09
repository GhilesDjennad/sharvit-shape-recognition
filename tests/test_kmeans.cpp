// tests/test_kmeans.cpp
// Tests du k-means sur de petites données inventées dont on connaît la réponse.
// Sujet 2.b. Dépendances : test_framework.hpp, kmeans, evaluation/metrics.
// Auteur : Ales Ferhani.

#include "test_framework.hpp"
#include "kmeans/kmeans.hpp"
#include "evaluation/metrics.hpp"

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

// Exemple 1D de l'annexe, plusieurs graines : {1,2,3} / {10,11,12}, centres 2 et 11, J_e = 4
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

// Même graine -> même affectation, mêmes centres, même nombre d'itérations
void testReproducible() {
    const rf::Dataset data = makeDataset({{0, 0}, {1, 0}, {0, 1}, {5, 5}, {6, 5}, {5, 6}, {9, 0}, {9, 1}});
    rf::KMeansResult a = rf::kmeans(data, 3, 100, 123);
    rf::KMeansResult b = rf::kmeans(data, 3, 100, 123);
    CHECK(a.assignment == b.assignment);
    CHECK(a.centroids == b.centroids);  // calculs identiques -> bits identiques
    CHECK(a.iterations == b.iterations);
    CHECK_NEAR(a.sse, b.sse, kEps);
}

// Labels différents -> résultat identique : le k-means n'utilise pas les labels
void testLabelsNotUsed() {
    // Mêmes points, labels différents : le k-means doit donner exactement la même chose
    const std::vector<rf::Features> points = {{1}, {2}, {3}, {10}, {11}, {12}};
    rf::KMeansResult a = rf::kmeans(makeDataset(points, {0, 0, 0, 1, 1, 1}), 2, 100, 5);
    rf::KMeansResult b = rf::kmeans(makeDataset(points, {4, 2, 0, 3, 1, 5}), 2, 100, 5);
    CHECK(a.assignment == b.assignment);
    CHECK_NEAR(a.sse, b.sse, kEps);
}

// Cas limites : k = n (J_e = 0), k = 1 (centre 6,5, J_e = 125,5), maxIterations = 1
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

// Paramètres invalides refusés : k <= 0, k > n, maxIterations <= 0, dataset vide, dimensions différentes
void testErrors() {
    const rf::Dataset data = example1D();
    CHECK_THROWS(rf::kmeans(data, 0, 100, 0));             // k <= 0
    CHECK_THROWS(rf::kmeans(data, 7, 100, 0));             // k > n
    CHECK_THROWS(rf::kmeans(data, 2, 0, 0));               // maxIterations <= 0
    CHECK_THROWS(rf::kmeans(rf::Dataset{}, 1, 100, 0));    // dataset vide
    CHECK_THROWS(rf::kmeans(makeDataset({{1, 2}, {3}}), 1, 100, 0));  // dimensions différentes
}

// k-means++ sur l'exemple de l'annexe : même partition et J_e = 4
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

// Une forme de poids D^2 = 0 n'est jamais tirée : {0,0,0,5} donne toujours {0,0,0} / {5}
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

// Somme des D^2 nulle : tirage uniforme parmi les formes non choisies, J_e = 0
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

// Deux nuages 2D séparés : un cluster par nuage, J_e = 8 x 0,5 = 4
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

// k-means++ : même graine -> même résultat
void testKMeansPlusPlusReproducible() {
    const rf::Dataset data = makeDataset({{0, 0}, {1, 0}, {0, 1}, {5, 5}, {6, 5}, {5, 6}, {9, 0}, {9, 1}});
    rf::KMeansResult a = rf::kmeans(data, 3, 100, 77, rf::KMeansInit::KMeansPlusPlus);
    rf::KMeansResult b = rf::kmeans(data, 3, 100, 77, rf::KMeansInit::KMeansPlusPlus);
    CHECK(a.assignment == b.assignment);
    CHECK(a.centroids == b.centroids);
}

// Cluster vide (deux centres initiaux identiques) réparé : {0,0,0} / {10} pour toutes les graines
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

// Points identiques : réparation + règle d'égalité, pas d'oscillation (< 100 itérations)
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

// 1D, k = 3 : jeu de données avec un minimum local.
//   minimum local  : {0,1,2} / {10,11,12} / {20,21,22,40}, J_e = 276,75
//   meilleur       : {0,1,2} / {10,11,12,20,21,22} / {40}, J_e = 2 + 154 + 0 = 156
//                ou  {0,1,2,10,11,12} / {20,21,22} / {40}, J_e = 154 + 2 + 0 = 156 (symétrique)
rf::Dataset localMinimumDataset() {
    return makeDataset({{0}, {1}, {2}, {10}, {11}, {12}, {20}, {21}, {22}, {40}});
}

// bestOfRuns garde le plus petit J_e des graines seed..seed+nbRuns-1, et le premier qui l'atteint
void testBestOfRunsKeepsSmallestSse() {
    const rf::Dataset data = localMinimumDataset();
    const unsigned seed = 0;
    const int nbRuns = 10;
    rf::KMeansResult best = rf::bestOfRuns(data, 3, 100, nbRuns, seed);

    // Relancer à la main avec les graines seed, seed + 1, ..., seed + nbRuns - 1
    double minSse = -1.0;
    rf::KMeansResult firstBest;
    for (int r = 0; r < nbRuns; ++r) {
        rf::KMeansResult run = rf::kmeans(data, 3, 100, seed + r);
        CHECK(best.sse <= run.sse + kEps);  // jamais pire qu'un lancement
        if (minSse < 0.0 || run.sse < minSse) {
            minSse = run.sse;
            firstBest = run;
        }
    }
    CHECK_NEAR(best.sse, minSse, kEps);                // c'est bien le minimum
    CHECK(best.assignment == firstBest.assignment);    // et le PREMIER lancement qui l'atteint
}

// Avec assez de lancements, on sort du minimum local (276,75) : J_e = 156
void testBestOfRunsFindsGlobalMinimum() {
    // Avec assez de lancements, on sort du minimum local (276,75) : J_e = 156
    const rf::Dataset data = localMinimumDataset();
    for (rf::KMeansInit init : {rf::KMeansInit::RandomSamples, rf::KMeansInit::KMeansPlusPlus}) {
        rf::KMeansResult best = rf::bestOfRuns(data, 3, 100, 50, 0, init);
        CHECK_NEAR(best.sse, 156.0, kEps);
        CHECK(noEmptyCluster(best, 3));
        // Deux partitions optimales (voir plus haut) : dans les deux, 40 est seul
        for (int i = 0; i < 9; ++i) {
            CHECK(best.assignment[i] != best.assignment[9]);
        }
    }
}

// nbRuns = 1 équivaut à un seul kmeans ; reproductibilité ; nbRuns <= 0 et k > n refusés
void testBestOfRunsSingleRunAndErrors() {
    const rf::Dataset data = localMinimumDataset();
    // nbRuns = 1 : identique à un seul appel de kmeans avec la même graine
    rf::KMeansResult one = rf::bestOfRuns(data, 3, 100, 1, 42);
    rf::KMeansResult direct = rf::kmeans(data, 3, 100, 42);
    CHECK(one.assignment == direct.assignment);
    CHECK_NEAR(one.sse, direct.sse, kEps);
    // Reproductible
    CHECK(rf::bestOfRuns(data, 3, 100, 5, 9).assignment ==
          rf::bestOfRuns(data, 3, 100, 5, 9).assignment);
    CHECK_THROWS(rf::bestOfRuns(data, 3, 100, 0, 0));   // nbRuns <= 0
    CHECK_THROWS(rf::bestOfRuns(data, 3, 100, -1, 0));
    CHECK_THROWS(rf::bestOfRuns(data, 11, 100, 3, 0));  // k > n : erreur de kmeans
}

// Construit un résultat "à la main" : clusters donnés, centres factices (seul leur nombre compte)
// members[c] = liste des labels des formes du cluster c. Remplit aussi data.
rf::KMeansResult makeResult(const std::vector<std::vector<int>>& members, rf::Dataset& data) {
    rf::KMeansResult r;
    r.centroids.assign(members.size(), rf::Features{0.0});
    data.clear();
    for (std::size_t c = 0; c < members.size(); ++c) {
        for (int label : members[c]) {
            rf::Sample s;
            s.label = label;
            s.index = static_cast<int>(data.size()) + 1;
            s.features = {0.0};
            data.push_back(s);
            r.assignment.push_back(static_cast<int>(c));
        }
    }
    return r;
}

// n copies du label
std::vector<int> repeat(int label, int n) {
    return std::vector<int>(n, label);
}

// Concatène deux listes de labels
std::vector<int> concat(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// 3 clusters calculés à la main : classes majoritaires 0, 1, 2 et pureté (10 + 9 + 9) / 36 = 0,778
void testPurityExampleSection7() {
    // Oiseau = 0, Clé = 1, Tortue = 2 ; N = 36
    //   A : 10 O, 2 C     B : 9 C, 3 T     C : 2 O, 1 C, 9 T
    rf::Dataset data;
    rf::KMeansResult r = makeResult({concat(repeat(0, 10), repeat(1, 2)),
                                     concat(repeat(1, 9), repeat(2, 3)),
                                     concat(concat(repeat(0, 2), repeat(1, 1)), repeat(2, 9))},
                                    data);
    CHECK((rf::clusterToClass(r, data, 3) == std::vector<int>{0, 1, 2}));
    // (10 + 9 + 9) / 36 = 0,778
    CHECK_NEAR(rf::purity(r, data, 3), 28.0 / 36.0, kEps);
}

// Deux clusters de même classe majoritaire : pureté 5/7, taux de la matrice = pureté
void testSameMajorityClassAndAccuracyEqualsPurity() {
    // Piège : deux clusters ont la même classe majoritaire (0) ; la classe 1 n'est jamais prédite
    //   cluster 0 : 3 x classe 0, 1 x classe 1     cluster 1 : 2 x classe 0, 1 x classe 2
    rf::Dataset data;
    rf::KMeansResult r = makeResult({{0, 0, 0, 1}, {0, 0, 2}}, data);
    const std::vector<int> clusterClass = rf::clusterToClass(r, data, 3);
    CHECK((clusterClass == std::vector<int>{0, 0}));
    const double p = rf::purity(r, data, 3);
    CHECK_NEAR(p, 5.0 / 7.0, kEps);

    // Matrice de confusion tirée du k-means : taux de reconnaissance = pureté
    rf::ConfusionMatrix m(3);
    for (std::size_t i = 0; i < data.size(); ++i) {
        m.add(data[i].label, clusterClass[r.assignment[i]]);
    }
    CHECK_NEAR(m.accuracy(), p, kEps);
    CHECK_NEAR(m.precision(1), 0.0, kEps);  // classe 1 jamais prédite
    CHECK_NEAR(m.precision(2), 0.0, kEps);  // classe 2 non plus
}

// Égalité dans un cluster -> plus petite classe ; cluster vide -> -1, ignoré dans la pureté
void testMajorityTieAndEmptyCluster() {
    // Cluster 0 : 2 x classe 1, 2 x classe 0 -> égalité -> plus petite classe (0)
    // Cluster 1 : vide -> -1 ; ne compte pas dans la pureté
    rf::Dataset data;
    rf::KMeansResult r = makeResult({{1, 1, 0, 0}, {}, {2}}, data);
    CHECK((rf::clusterToClass(r, data, 3) == std::vector<int>{0, -1, 2}));
    CHECK_NEAR(rf::purity(r, data, 3), 3.0 / 5.0, kEps);  // (2 + 0 + 1) / 5
}

// Deux nuages 2D étiquetés : le k-means retrouve les classes, pureté = 1
void testPurityEndToEnd() {
    // Deux nuages 2D bien séparés, labels 0 et 1 : k-means retrouve les classes, pureté = 1
    const rf::Dataset data = makeDataset({{0, 0}, {1, 0}, {0, 1}, {1, 1},
                                          {20, 20}, {21, 20}, {20, 21}, {21, 21}},
                                         {0, 0, 0, 0, 1, 1, 1, 1});
    rf::KMeansResult r = rf::bestOfRuns(data, 2, 100, 5, 0, rf::KMeansInit::KMeansPlusPlus);
    CHECK_NEAR(rf::purity(r, data, 2), 1.0, kEps);
    const std::vector<int> clusterClass = rf::clusterToClass(r, data, 2);
    CHECK(clusterClass[r.assignment[0]] == 0);
    CHECK(clusterClass[r.assignment[4]] == 1);
}

// Erreurs : nbClasses <= 0, label hors bornes, affectation de mauvaise taille, cluster hors bornes
void testPurityErrors() {
    rf::Dataset data;
    rf::KMeansResult r = makeResult({{0, 1}, {1}}, data);
    CHECK_THROWS(rf::purity(r, data, 0));          // nbClasses <= 0
    CHECK_THROWS(rf::clusterToClass(r, data, 1));  // label 1 hors de [0, 1[
    rf::KMeansResult wrongSize = r;
    wrongSize.assignment.pop_back();               // affectation plus courte que le dataset
    CHECK_THROWS(rf::purity(wrongSize, data, 2));
    rf::KMeansResult badCluster = r;
    badCluster.assignment[0] = 5;                  // cluster inexistant
    CHECK_THROWS(rf::clusterToClass(badCluster, data, 2));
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
    testBestOfRunsKeepsSmallestSse();
    testBestOfRunsFindsGlobalMinimum();
    testBestOfRunsSingleRunAndErrors();
    testPurityExampleSection7();
    testSameMajorityClassAndAccuracyEqualsPurity();
    testMajorityTieAndEmptyCluster();
    testPurityEndToEnd();
    testPurityErrors();
    return testResult();
}
