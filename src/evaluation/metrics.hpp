// src/evaluation/metrics.hpp
// Matrice de confusion et critères d'évaluation (sujet 3.b, cours 2 sections 2.2
// et 2.4) : taux de reconnaissance Trec, précision, rappel, F1, F1 macro.
// Maillon "métriques" de la chaîne : reçoit les prédictions des classifieurs
// (kNN, vote, k-means) et produit les CSV de confusion de results/.
// Dépendances : bibliothèque standard uniquement.
// Auteur : Ales Ferhani.

#pragma once
#include <ostream>
#include <string>
#include <vector>

namespace rf {

// Matrice de confusion nbClasses x nbClasses : lignes = vraie classe,
// colonnes = classe prédite. Labels à partir de 0 ; un rapport indéfini
// (division par 0) vaut 0, jamais NaN. Pas de classe de rejet.
class ConfusionMatrix {
public:
    // Matrice remplie de zéros. Lève std::invalid_argument si nbClasses <= 0.
    explicit ConfusionMatrix(int nbClasses);

    // Enregistre une prédiction (labels numérotés à partir de 0).
    // Lève std::out_of_range si un label est hors de [0, nbClasses[
    // (et dans ce cas rien n'est compté).
    void add(int trueLabel, int predictedLabel);

    // Case M[vrai][prédit] ; std::out_of_range si un label est invalide.
    int count(int trueLabel, int predictedLabel) const;
    // N = nombre total de prédictions enregistrées
    int total() const;

    double accuracy() const;            // taux de reconnaissance Trec = somme de la diagonale / N
    double precision(int label) const;  // P_i = M_ii / somme de la colonne i ; 0 si la classe n'est jamais prédite
    double recall(int label) const;     // R_i = M_ii / somme de la ligne i ; 0 si la classe est absente
    double fMeasure(int label) const;   // F1 = 2PR / (P + R) ; 0 si P + R = 0
    double macroFMeasure() const;       // moyenne des F1 de toutes les classes

    // Affichage lisible (classes numérotées à partir de 1), avec Trec et F1 macro
    void print(std::ostream& out) const;
    // CSV : en-tête "vrai\predit,1,...,C", puis une ligne par vraie classe.
    // Lève std::runtime_error si le fichier ne peut pas être créé.
    void writeCsv(const std::string& path) const;

private:
    int nbClasses_;
    std::vector<std::vector<int>> counts_;  // counts_[vrai][prédit]
};

}  // namespace rf