// tests/test_pr_curve.cpp
// Tests de la courbe précision / rappel et de l'AUC sur des classements inventés.
// Sujet 3.c. Dépendances : test_framework.hpp, evaluation/pr_curve.
// Auteur : Ales Ferhani.

#include "test_framework.hpp"
#include "evaluation/pr_curve.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

const double kEps = 1e-3;

// F1 au rang K, calculée à partir du dernier point de la courbe
double f1AtK(const std::vector<rf::PRPoint>& curve) {
    const double p = curve.back().precision;
    const double r = curve.back().recall;
    return (p + r == 0.0) ? 0.0 : 2.0 * p * r / (p + r);
}

// Exemple fait à la main (N_u = 4, K = 6) : précisions, rappels, AUC = 0,835, F1 = 0,80
void testExampleSection7() {
    // Requête de classe 0, N_u = 4, K = 6, classement ✔ ✔ ✘ ✔ ✘ ✔
    const std::vector<int> ranked = {0, 0, 5, 0, 3, 0, 2, 2};  // plus long que K : on coupe
    std::vector<rf::PRPoint> curve = rf::precisionRecallAtK(ranked, 0, 4, 6);
    CHECK(curve.size() == 6);

    const double precisions[6] = {1.0, 1.0, 0.6667, 0.75, 0.6, 0.6667};
    const double recalls[6] = {0.25, 0.5, 0.5, 0.75, 0.75, 1.0};
    for (int i = 0; i < 6; ++i) {
        CHECK_NEAR(curve[i].precision, precisions[i], kEps);
        CHECK_NEAR(curve[i].recall, recalls[i], kEps);
    }

    CHECK_NEAR(rf::areaUnderCurve(curve), 0.835, kEps);  // trapèzes depuis (0, 1)
    CHECK_NEAR(f1AtK(curve), 0.80, kEps);                // P = 4/6, R = 1
}

// Classement parfait en LOO (N_u = 11, K = 12) : précision 1 jusqu'au rang 11, puis 11/12 ; AUC = 1
void testPerfectRankingLeaveOneOut() {
    // En LOO, la requête est retirée : N_u = 11. Classement parfait sur K = 12 :
    // 11 bonnes réponses, puis forcément une forme d'une autre classe.
    std::vector<int> ranked(11, 2);
    ranked.push_back(4);
    ranked.push_back(4);
    std::vector<rf::PRPoint> curve = rf::precisionRecallAtK(ranked, 2, 11, 12);
    CHECK(curve.size() == 12);
    for (int i = 0; i < 11; ++i) {
        CHECK_NEAR(curve[i].precision, 1.0, kEps);  // précision 1 tant qu'il reste des pertinents
        CHECK_NEAR(curve[i].recall, (i + 1) / 11.0, kEps);
    }
    CHECK_NEAR(curve[10].recall, 1.0, kEps);           // rappel 1 au rang 11
    CHECK_NEAR(curve[11].precision, 11.0 / 12.0, kEps);  // borne 0,917 au rang 12
    CHECK_NEAR(curve[11].recall, 1.0, kEps);
    CHECK_NEAR(rf::areaUnderCurve(curve), 1.0, kEps);  // la chute finale est verticale
}

// Aucun pertinent dans les K premiers : précision, rappel et AUC nuls
void testWorstRanking() {
    // Aucun pertinent parmi les K premiers : tout vaut 0
    const std::vector<int> ranked = {1, 1, 2, 2};
    std::vector<rf::PRPoint> curve = rf::precisionRecallAtK(ranked, 0, 3, 4);
    for (const rf::PRPoint& point : curve) {
        CHECK_NEAR(point.precision, 0.0, kEps);
        CHECK_NEAR(point.recall, 0.0, kEps);
    }
    CHECK_NEAR(rf::areaUnderCurve(curve), 0.0, kEps);
}

// Rappel bloqué à 0,5 : l'aire s'arrête là (0,5), sans extrapolation ; courbe vide -> 0
void testNoExtrapolation() {
    // N_u = 4 mais seuls 2 pertinents dans les K = 2 premiers : le rappel s'arrête à 0,5.
    // Aire = 0,5 x 1 = 0,5 (pas d'extrapolation jusqu'au rappel 1)
    std::vector<rf::PRPoint> curve = rf::precisionRecallAtK({0, 0, 0, 0}, 0, 4, 2);
    CHECK_NEAR(curve.back().recall, 0.5, kEps);
    CHECK_NEAR(rf::areaUnderCurve(curve), 0.5, kEps);
    CHECK_NEAR(rf::areaUnderCurve({}), 0.0, kEps);  // courbe vide : aire nulle
}

// Moyenne rang par rang de deux courbes, calculée à la main ; erreurs de longueur et liste vide
void testAverageCurve() {
    // K = 2, N_u = 2 : requête A ✔✔, requête B ✘✔
    std::vector<rf::PRPoint> a = rf::precisionRecallAtK({0, 0}, 0, 2, 2);
    std::vector<rf::PRPoint> b = rf::precisionRecallAtK({1, 0}, 0, 2, 2);
    std::vector<rf::PRPoint> mean = rf::averageCurve({a, b});
    CHECK(mean.size() == 2);
    CHECK_NEAR(mean[0].recall, 0.25, kEps);    // (0,5 + 0) / 2
    CHECK_NEAR(mean[0].precision, 0.5, kEps);  // (1 + 0) / 2
    CHECK_NEAR(mean[1].recall, 0.75, kEps);    // (1 + 0,5) / 2
    CHECK_NEAR(mean[1].precision, 0.75, kEps); // (1 + 0,5) / 2

    // La moyenne d'une seule courbe est la courbe elle-même
    std::vector<rf::PRPoint> same = rf::averageCurve({a});
    CHECK_NEAR(same[1].precision, a[1].precision, 1e-12);

    std::vector<rf::PRPoint> shorter = rf::precisionRecallAtK({0}, 0, 2, 1);
    CHECK_THROWS(rf::averageCurve({a, shorter}));  // longueurs différentes
    CHECK_THROWS(rf::averageCurve({}));            // aucune courbe
}

// Garde-fous : plus de pertinents que N_u, classement trop court, K ou N_u <= 0, rappel décroissant
void testErrors() {
    const std::vector<int> ranked = {0, 0, 0, 0, 1, 1};
    // 4 pertinents trouvés mais nbRelevant = 3 : requête non retirée en LOO, par exemple
    CHECK_THROWS(rf::precisionRecallAtK(ranked, 0, 3, 6));
    CHECK_THROWS(rf::precisionRecallAtK(ranked, 0, 4, 7));   // classement plus court que K
    CHECK_THROWS(rf::precisionRecallAtK(ranked, 0, 4, 0));   // K <= 0
    CHECK_THROWS(rf::precisionRecallAtK(ranked, 0, 0, 6));   // nbRelevant <= 0

    // Rappel décroissant : ce n'est pas une courbe P/R valide
    const std::vector<rf::PRPoint> bad = {{0.5, 1.0}, {0.25, 1.0}};
    CHECK_THROWS(rf::areaUnderCurve(bad));
}

// writeCurveCsv : en-tête, 6 décimales, pas de point (0, 1) ; exception si le dossier n'existe pas
void testWriteCurveCsv() {
    std::vector<rf::PRPoint> curve = rf::precisionRecallAtK({0, 1, 0}, 0, 2, 3);
    const std::string path = "test_pr_curve.csv";
    rf::writeCurveCsv(curve, path);

    std::ifstream file(path);
    CHECK(file.good());
    std::string line;
    std::getline(file, line);
    CHECK(line == "rank,recall,precision");
    std::getline(file, line);
    CHECK(line == "1,0.500000,1.000000");  // pas de point (0, 1) : la 1re ligne est le rang 1
    std::getline(file, line);
    CHECK(line == "2,0.500000,0.500000");
    std::getline(file, line);
    CHECK(line == "3,1.000000,0.666667");
    file.close();
    std::remove(path.c_str());

    CHECK_THROWS(rf::writeCurveCsv(curve, "dossier_qui_n_existe_pas/x.csv"));
}

}  // namespace

int main() {
    testExampleSection7();
    testPerfectRankingLeaveOneOut();
    testWorstRanking();
    testNoExtrapolation();
    testAverageCurve();
    testErrors();
    testWriteCurveCsv();
    return testResult();
}
