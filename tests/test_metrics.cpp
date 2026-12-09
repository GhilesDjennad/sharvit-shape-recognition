// tests/test_metrics.cpp
// Tests de ConfusionMatrix sur de petits exemples calculés à la main.
// (Les fonctions "...Section7" reprennent les exemples de référence préparés par le binôme.)
// Sujet 3.b. Dépendances : test_framework.hpp, evaluation/metrics.
// Auteur : Ales Ferhani.

#include "test_framework.hpp"
#include "evaluation/metrics.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

const double kEps = 1e-3;

// Remplit une matrice 3x3 à partir d'un tableau de comptes [vrai][prédit]
rf::ConfusionMatrix makeMatrix(const int counts[3][3]) {
    rf::ConfusionMatrix m(3);
    for (int t = 0; t < 3; ++t) {
        for (int p = 0; p < 3; ++p) {
            for (int n = 0; n < counts[t][p]; ++n) {
                m.add(t, p);
            }
        }
    }
    return m;
}

// Exemple de référence : Oiseau (0), Clé (1), Tortue (2), N = 36
//         O   C   T
//   O    10   1   1
//   C     2   9   1
//   T     0   1  11
const int kExample[3][3] = {{10, 1, 1}, {2, 9, 1}, {0, 1, 11}};

// Matrice 3x3 (N = 36) : Trec, P, R, F1 et F1 macro comparés aux valeurs calculées à la main
void testExampleSection7() {
    rf::ConfusionMatrix m = makeMatrix(kExample);

    CHECK(m.total() == 36);
    CHECK(m.count(0, 0) == 10);
    CHECK(m.count(1, 0) == 2);  // 2 clés prises pour des oiseaux
    CHECK(m.count(2, 0) == 0);

    // Trec = 30 / 36
    CHECK_NEAR(m.accuracy(), 30.0 / 36.0, kEps);

    // Précision = diagonale / colonne : 10/12, 9/11, 11/13
    CHECK_NEAR(m.precision(0), 0.8333, kEps);
    CHECK_NEAR(m.precision(1), 0.8182, kEps);
    CHECK_NEAR(m.precision(2), 0.8462, kEps);

    // Rappel = diagonale / ligne : 10/12, 9/12, 11/12
    CHECK_NEAR(m.recall(0), 0.8333, kEps);
    CHECK_NEAR(m.recall(1), 0.75, kEps);
    CHECK_NEAR(m.recall(2), 0.9167, kEps);

    // F1 = 2PR / (P + R)
    CHECK_NEAR(m.fMeasure(0), 0.8333, kEps);
    CHECK_NEAR(m.fMeasure(1), 0.7826, kEps);
    CHECK_NEAR(m.fMeasure(2), 0.88, kEps);

    // F1 macro = moyenne des trois F1
    CHECK_NEAR(m.macroFMeasure(), 0.832, kEps);
}

// Classe jamais prédite : précision 0/0 -> 0 (pas de NaN), rappel et F1 nuls
void testClassNeverPredicted() {
    // La classe 2 existe (2 échantillons) mais n'est jamais prédite :
    // précision = 0/0 -> 0 (et non NaN), rappel = 0/2 = 0, F1 = 0
    rf::ConfusionMatrix m(3);
    m.add(0, 0);
    m.add(1, 1);
    m.add(2, 0);
    m.add(2, 1);

    CHECK_NEAR(m.precision(2), 0.0, kEps);
    CHECK_NEAR(m.recall(2), 0.0, kEps);
    CHECK_NEAR(m.fMeasure(2), 0.0, kEps);
    CHECK(!std::isnan(m.precision(2)));
    CHECK(!std::isnan(m.macroFMeasure()));

    // Les autres classes restent correctes : P(0) = 1/2, R(0) = 1/1
    CHECK_NEAR(m.precision(0), 0.5, kEps);
    CHECK_NEAR(m.recall(0), 1.0, kEps);
    CHECK_NEAR(m.accuracy(), 0.5, kEps);
}

// Matrice vide : tous les critères valent 0, sans division par zéro
void testEmptyMatrix() {
    // Aucune prédiction : tout vaut 0, pas de division par zéro
    rf::ConfusionMatrix m(4);
    CHECK(m.total() == 0);
    CHECK_NEAR(m.accuracy(), 0.0, kEps);
    CHECK_NEAR(m.precision(0), 0.0, kEps);
    CHECK_NEAR(m.recall(3), 0.0, kEps);
    CHECK_NEAR(m.macroFMeasure(), 0.0, kEps);
    CHECK(!std::isnan(m.macroFMeasure()));
}

// Classifieur parfait (diagonale seule) : Trec = P = R = F1 = 1
void testPerfectClassifier() {
    // Diagonale seule : Trec = P = R = F1 = 1
    rf::ConfusionMatrix m(2);
    for (int n = 0; n < 5; ++n) {
        m.add(0, 0);
        m.add(1, 1);
    }
    CHECK_NEAR(m.accuracy(), 1.0, kEps);
    CHECK_NEAR(m.precision(1), 1.0, kEps);
    CHECK_NEAR(m.recall(1), 1.0, kEps);
    CHECK_NEAR(m.macroFMeasure(), 1.0, kEps);
}

// Labels hors de [0, C[ refusés par exception, et jamais comptés
void testInvalidLabels() {
    // Labels à partir de 0 : avec 3 classes, seuls 0, 1, 2 sont valides
    CHECK_THROWS(rf::ConfusionMatrix(0));
    CHECK_THROWS(rf::ConfusionMatrix(-2));

    rf::ConfusionMatrix m(3);
    CHECK_THROWS(m.add(3, 0));   // oubli du "-1" typique
    CHECK_THROWS(m.add(0, -1));
    CHECK_THROWS(m.count(0, 3));
    CHECK_THROWS(m.precision(3));
    CHECK_THROWS(m.recall(-1));
    CHECK(m.total() == 0);       // un add refusé ne doit rien compter
}

// print : classes affichées à partir de 1, Trec et N présents dans le texte
void testPrint() {
    // print affiche les classes à partir de 1 et le taux de reconnaissance
    rf::ConfusionMatrix m = makeMatrix(kExample);
    std::ostringstream out;
    m.print(out);
    const std::string text = out.str();
    CHECK(text.find("0.8333") != std::string::npos);
    CHECK(text.find("N = 36") != std::string::npos);
}

// writeCsv : en-tête et lignes exactes ; exception si le dossier n'existe pas
void testWriteCsv() {
    rf::ConfusionMatrix m = makeMatrix(kExample);
    const std::string path = "test_metrics_confusion.csv";
    m.writeCsv(path);

    std::ifstream file(path);
    CHECK(file.good());
    std::string line;
    std::getline(file, line);
    CHECK(line == "vrai\\predit,1,2,3");  // en-tête, classes affichées à partir de 1
    std::getline(file, line);
    CHECK(line == "1,10,1,1");
    std::getline(file, line);
    CHECK(line == "2,2,9,1");
    std::getline(file, line);
    CHECK(line == "3,0,1,11");
    file.close();
    std::remove(path.c_str());  // ne pas laisser de fichier temporaire

    // Dossier inexistant -> exception
    CHECK_THROWS(m.writeCsv("dossier_qui_n_existe_pas/x.csv"));
}

}  // namespace

int main() {
    testExampleSection7();
    testClassNeverPredicted();
    testEmptyMatrix();
    testPerfectClassifier();
    testInvalidLabels();
    testPrint();
    testWriteCsv();
    return testResult();
}
