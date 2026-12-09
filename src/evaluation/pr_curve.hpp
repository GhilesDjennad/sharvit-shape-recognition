// src/evaluation/pr_curve.hpp
// Courbe précision / rappel aux rangs 1..K et aire sous la courbe (sujet 3.c,
// K = 12, cours 2 section 2.5), pour le kNN (2.a) et le vote (2.c).
// Maillon "métriques" de la chaîne : reçoit le classement de la base fourni par
// le classifieur (KnnClassifier::rankLabels ou Borda du vote).
// Dépendances : bibliothèque standard uniquement.
// Auteur : Ales Ferhani.

#pragma once
#include <string>
#include <vector>

namespace rf {

// Un point de la courbe, à un rang donné.
struct PRPoint {
    double recall;
    double precision;
};

// Pour UNE requête : rankedLabels = labels de la base, du plus proche au plus
// éloigné (sortie de rankLabels). Calcule précision et rappel aux rangs 1..K :
// precision_r = n_r / r et rappel_r = n_r / N_u (n_r = pertinents parmi les r premiers).
// nbRelevant = N_u = nombre d'éléments de la classe de la requête présents dans la base
// (11 en leave-one-out, car la requête est retirée de la base).
// Renvoie K points. Lève std::invalid_argument si K <= 0, si nbRelevant <= 0,
// si le classement contient moins de K éléments, ou si plus de nbRelevant
// pertinents sont trouvés (requête oubliée dans la base, par exemple).
std::vector<PRPoint> precisionRecallAtK(const std::vector<int>& rankedLabels,
                                        int queryLabel, int nbRelevant, int K = 12);

// Moyenne, rang par rang, des courbes de toutes les requêtes.
// Lève std::invalid_argument si la liste est vide ou si les courbes n'ont pas la même longueur.
std::vector<PRPoint> averageCurve(const std::vector<std::vector<PRPoint>>& curves);

// Aire sous la courbe précision/rappel (méthode des trapèzes), en partant du point
// (rappel 0, précision 1), sans extrapolation au-delà du dernier point.
// Courbe vide -> 0. Lève std::invalid_argument si le rappel décroît.
double areaUnderCurve(const std::vector<PRPoint>& curve);

// CSV "rank,recall,precision" (rangs 1..K, 6 décimales), SANS le point (0, 1) :
// le script de tracé l'ajoute. Lève std::runtime_error si le fichier ne peut pas être créé.
void writeCurveCsv(const std::vector<PRPoint>& curve, const std::string& path);

}  // namespace rf