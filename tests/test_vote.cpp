// tests/test_vote.cpp
// Tests du vote majoritaire (sujet 2.c) : unanimité, majorité, égalité départagée
// par Borda (calcul à la main), classement fusionné, vérification de l'alignement.
// Dépendances : test_framework.hpp, vote (knn, common).
// Auteur : Ghiles Djennad.

#include "test_framework.hpp"
#include "vote/majority_vote.hpp"

using namespace rf;

// Petit dataset fabriqué à la main : chaque forme a un vecteur et un label.
// Les index valent 1, 2, 3... dans l'ordre : deux datasets construits avec les
// mêmes labels dans le même ordre sont donc "alignés" (mêmes formes).
static Dataset makeDataset(const std::vector<std::pair<Features, int>>& points) {
    Dataset data;
    int index = 1;
    for (const auto& [features, label] : points) {
        data.push_back(Sample{label, index++, features});
    }
    return data;
}

// n kNN identiques (k = 1, distance euclidienne)
static std::vector<KnnClassifier> makeClassifiers(int n) {
    return std::vector<KnnClassifier>(n, KnnClassifier(1, euclidean));
}

// Trois "méthodes" qui décrivent les mêmes 2 formes (classe 0 puis classe 1).
// La requête est placée dans chaque méthode près de la forme de classe 0
// ou de classe 1, pour contrôler le vote de chaque méthode.
static std::vector<Dataset> threeMethods() {
    return {
        makeDataset({{{0.0}, 0}, {{10.0}, 1}}),
        makeDataset({{{0.0}, 0}, {{10.0}, 1}}),
        makeDataset({{{0.0}, 0}, {{10.0}, 1}}),
    };
}

// Les 3 méthodes sont d'accord -> cette classe
static void testUnanimousVote() {
    MajorityVoteClassifier vote(makeClassifiers(3));
    vote.fit(threeMethods());
    CHECK(vote.predict({{1.0}, {1.0}, {1.0}}) == 0);
    CHECK(vote.predict({{9.0}, {9.0}, {9.0}}) == 1);
}

// 2 voix contre 1 -> la majorité l'emporte, dans les deux sens
static void testMajorityWins() {
    MajorityVoteClassifier vote(makeClassifiers(3));
    vote.fit(threeMethods());
    CHECK(vote.predict({{1.0}, {1.0}, {9.0}}) == 0);  // votes 0, 0, 1
    CHECK(vote.predict({{9.0}, {1.0}, {9.0}}) == 1);  // votes 1, 0, 1
}

// votes() renvoie la réponse de chaque méthode, dans l'ordre des méthodes
static void testVotesDetail() {
    MajorityVoteClassifier vote(makeClassifiers(3));
    vote.fit(threeMethods());
    const std::vector<int> v = vote.votes({{9.0}, {1.0}, {9.0}});
    CHECK(v.size() == 3);
    CHECK(v[0] == 1 && v[1] == 0 && v[2] == 1);
}

// Cas d'égalité construit à la main : 2 méthodes, 3 formes (classes 0, 1, 2).
// Requête = 0 dans les deux méthodes.
//   méthode 0 : formes en 10, 1, 5 -> classement f1, f2, f0 -> vote 1
//   méthode 1 : formes en 1, 2, 3  -> classement f0, f1, f2 -> vote 0
// Égalité 1 voix contre 1. Borda (n = 3) : f1 = 3 + 2 = 5, f0 = 1 + 3 = 4, f2 = 2 + 1 = 3
// -> f1 est en tête du classement fusionné, donc la classe 1 gagne.
static std::vector<Dataset> tieMethods() {
    return {
        makeDataset({{{10.0}, 0}, {{1.0}, 1}, {{5.0}, 2}}),
        makeDataset({{{1.0}, 0}, {{2.0}, 1}, {{3.0}, 2}}),
    };
}

// Égalité 1 voix contre 1 départagée par Borda : la classe 1 gagne (calcul ci-dessus)
static void testTieBrokenByBorda() {
    MajorityVoteClassifier vote(makeClassifiers(2));
    vote.fit(tieMethods());
    const std::vector<int> v = vote.votes({{0.0}, {0.0}});
    CHECK(v[0] == 1 && v[1] == 0);             // on vérifie qu'il y a bien égalité
    CHECK(vote.predict({{0.0}, {0.0}}) == 1);  // et que Borda la départage
}

// rankLabels : classement fusionné de Borda (même exemple : f1, f0, f2)
static void testBordaRanking() {
    MajorityVoteClassifier vote(makeClassifiers(2));
    vote.fit(tieMethods());
    const std::vector<int> labels = vote.rankLabels({{0.0}, {0.0}});
    CHECK(labels.size() == 3);
    CHECK(labels[0] == 1 && labels[1] == 0 && labels[2] == 2);
}

// Erreurs : chaque mauvaise utilisation doit être signalée
static void testErrors() {
    CHECK_THROWS(MajorityVoteClassifier(std::vector<KnnClassifier>{}));

    MajorityVoteClassifier vote(makeClassifiers(2));
    // nombre de bases différent du nombre de classifieurs
    CHECK_THROWS(vote.fit(threeMethods()));
    // bases de tailles différentes
    CHECK_THROWS(vote.fit({makeDataset({{{0.0}, 0}, {{1.0}, 1}}),
                           makeDataset({{{0.0}, 0}})}));
    // bases NON alignées : les classes ne sont pas dans le même ordre
    CHECK_THROWS(vote.fit({makeDataset({{{0.0}, 0}, {{1.0}, 1}}),
                           makeDataset({{{0.0}, 1}, {{1.0}, 0}})}));

    // nombre de vecteurs requête différent du nombre de méthodes
    vote.fit(tieMethods());
    CHECK_THROWS(vote.predict({{0.0}}));
}

int main() {
    testUnanimousVote();
    testMajorityWins();
    testVotesDetail();
    testTieBrokenByBorda();
    testBordaRanking();
    testErrors();
    return testResult();
}