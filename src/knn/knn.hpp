// src/knn/knn.hpp
// Classifieur des k plus proches voisins (sujet 2.a), pour UNE méthode.
// Maillon "classifieur" de la chaîne : reçoit une base d'apprentissage
// (éventuellement normalisée), prédit la classe d'une forme de test, et fournit
// le classement complet de la base, entrée de la courbe précision/rappel (3.c).
// Réutilisé par le vote majoritaire (2.c), qui combine un kNN par méthode.
// Dépendances : common/dataset.hpp, common/distance.hpp.
// Auteur : Ghiles Djennad.

#pragma once
#include <vector>
#include "common/dataset.hpp"
#include "common/distance.hpp"

namespace rf {

// kNN : k et la distance (L1, L2, Lp) sont fixés à la construction.
class KnnClassifier {
public:
    // Lève std::invalid_argument si k < 1.
    KnnClassifier(int k, DistanceFn distance);

    // Le kNN n'apprend rien : il mémorise simplement la base d'apprentissage
    // (labels à partir de 0). Lève std::invalid_argument si la base est vide.
    void fit(const Dataset& train);

    // Classe majoritaire parmi les k plus proches voisins de x.
    // Égalité entre plusieurs classes : on prend celle du voisin le plus proche.
    // Si k dépasse la taille de la base, toute la base vote.
    // Lève std::logic_error si fit() n'a pas été appelé.
    int predict(const Features& x) const;

    // Indices de TOUTE la base d'apprentissage, du plus proche au plus éloigné de x
    // (utilisé par le vote pour fusionner les classements des 5 méthodes).
    // À distance égale, l'ordre de la base est conservé (résultat déterministe).
    // Lève std::logic_error si fit() n'a pas été appelé.
    std::vector<int> rankIndices(const Features& x) const;

    // Mêmes éléments que rankIndices, mais on renvoie leurs labels
    // (entrée de la courbe précision/rappel)
    std::vector<int> rankLabels(const Features& x) const;

    int k() const { return k_; }

private:
    int k_;
    DistanceFn distance_;
    Dataset train_;
};

}  // namespace rf