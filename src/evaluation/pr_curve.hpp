#pragma once
#include <string>
#include <vector>

namespace rf {

struct PRPoint {
    double recall;
    double precision;
};

// Pour UNE requête : rankedLabels = labels de la base, du plus proche au plus
// éloigné (sortie de rankLabels). Calcule précision et rappel aux rangs 1..K.
// nbRelevant = nombre d'éléments de la classe de la requête présents dans la base.
std::vector<PRPoint> precisionRecallAtK(const std::vector<int>& rankedLabels,
                                        int queryLabel, int nbRelevant, int K = 12);

// Moyenne, rang par rang, des courbes de toutes les requêtes
std::vector<PRPoint> averageCurve(const std::vector<std::vector<PRPoint>>& curves);

// Aire sous la courbe précision/rappel (méthode des trapèzes)
double areaUnderCurve(const std::vector<PRPoint>& curve);

void writeCurveCsv(const std::vector<PRPoint>& curve, const std::string& path);

}  // namespace rf