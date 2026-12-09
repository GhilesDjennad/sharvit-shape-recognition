// src/evaluation/pr_curve.cpp
// Courbe précision / rappel aux rangs 1..K et aire sous la courbe (sujet 3.c,
// cours 2, section 2.5). Le cours présente l'AUC avec la courbe ROC ; on l'applique
// ici à la courbe P/R, comme le demande le sujet, de façon identique pour toutes
// les méthodes. Les courbes du rapport sont faites en leave-one-out : N_u dépend
// du protocole (11, 9 ou 6), ce qui rendrait les courbes incomparables entre protocoles.
// Dépendances : evaluation/pr_curve.hpp.
// Auteur : Ales Ferhani.

#include "evaluation/pr_curve.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace rf {

std::vector<PRPoint> precisionRecallAtK(const std::vector<int>& rankedLabels,
                                        int queryLabel, int nbRelevant, int K) {
    if (K <= 0) {
        throw std::invalid_argument("precisionRecallAtK : K doit être > 0");
    }
    if (nbRelevant <= 0) {
        throw std::invalid_argument("precisionRecallAtK : nbRelevant doit être > 0");
    }
    if (static_cast<int>(rankedLabels.size()) < K) {
        throw std::invalid_argument("precisionRecallAtK : le classement contient " +
                                    std::to_string(rankedLabels.size()) +
                                    " éléments, moins que K = " + std::to_string(K));
    }

    std::vector<PRPoint> curve;
    curve.reserve(K);
    int nbFound = 0;  // n_i : éléments pertinents parmi les i premiers
    for (int i = 1; i <= K; ++i) {
        if (rankedLabels[i - 1] == queryLabel) {
            ++nbFound;
        }
        // Plus de pertinents trouvés qu'il n'en existe : l'entrée est incohérente.
        // Cas typique en leave-one-out : la requête n'a pas été retirée de la base
        // (ou on a passé N_u = 12 au lieu de 11 dans l'autre sens).
        if (nbFound > nbRelevant) {
            throw std::invalid_argument(
                "precisionRecallAtK : plus de pertinents trouvés (" +
                std::to_string(nbFound) + ") que nbRelevant (" +
                std::to_string(nbRelevant) + ")");
        }
        PRPoint point;
        point.precision = static_cast<double>(nbFound) / i;          // n_i / i
        point.recall = static_cast<double>(nbFound) / nbRelevant;    // n_i / N_u
        curve.push_back(point);
    }
    return curve;
}

std::vector<PRPoint> averageCurve(const std::vector<std::vector<PRPoint>>& curves) {
    if (curves.empty()) {
        throw std::invalid_argument("averageCurve : aucune courbe à moyenner");
    }
    const std::size_t K = curves[0].size();
    for (const std::vector<PRPoint>& curve : curves) {
        // On moyenne rang par rang : toutes les courbes doivent avoir K points
        if (curve.size() != K) {
            throw std::invalid_argument("averageCurve : les courbes n'ont pas la même longueur");
        }
    }

    // Moyenne à rang fixé (comme le cours), et non à niveau de rappel fixé
    std::vector<PRPoint> mean(K, PRPoint{0.0, 0.0});
    for (const std::vector<PRPoint>& curve : curves) {
        for (std::size_t i = 0; i < K; ++i) {
            mean[i].recall += curve[i].recall;
            mean[i].precision += curve[i].precision;
        }
    }
    const double nbCurves = static_cast<double>(curves.size());
    for (PRPoint& point : mean) {
        point.recall /= nbCurves;
        point.precision /= nbCurves;
    }
    return mean;
}

double areaUnderCurve(const std::vector<PRPoint>& curve) {
    // Point de départ conventionnel : rappel 0, précision 1
    double previousRecall = 0.0;
    double previousPrecision = 1.0;
    double area = 0.0;

    for (const PRPoint& point : curve) {
        // Le rappel ne diminue jamais quand le rang augmente : sinon la courbe
        // n'a pas été produite par precisionRecallAtK / averageCurve.
        if (point.recall < previousRecall - 1e-12) {
            throw std::invalid_argument("areaUnderCurve : rappel décroissant");
        }
        // Trapèze entre le point précédent et le point courant.
        // Une mauvaise réponse donne un segment vertical (largeur 0) : aire nulle,
        // mais la précision plus basse réduit la hauteur du trapèze suivant.
        const double width = point.recall - previousRecall;
        area += width * (point.precision + previousPrecision) / 2.0;

        previousRecall = point.recall;
        previousPrecision = point.precision;
    }
    // Pas d'extrapolation : si le rappel n'atteint pas 1 au rang K, l'aire s'arrête là
    // (une méthode qui ne retrouve pas tout est pénalisée).
    return area;
}

void writeCurveCsv(const std::vector<PRPoint>& curve, const std::string& path) {
    std::ofstream file(path);
    if (!file) {
        throw std::runtime_error("writeCurveCsv : impossible d'ouvrir " + path);
    }
    // Le point (0, 1) utilisé pour l'AUC n'est PAS écrit : c'est une convention
    // de calcul, pas un résultat. Le script de tracé doit l'ajouter.
    file << "rank,recall,precision\n";
    file << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < curve.size(); ++i) {
        file << (i + 1) << ',' << curve[i].recall << ',' << curve[i].precision << '\n';
    }
}

}  // namespace rf
