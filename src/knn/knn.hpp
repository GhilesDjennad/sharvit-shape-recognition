#pragma once
#include <vector>
#include "common/dataset.hpp"
#include "common/distance.hpp"

namespace rf {

class KnnClassifier {
public:
    KnnClassifier(int k, DistanceFn distance);

    // Le kNN n'apprend rien : il mémorise simplement la base d'apprentissage
    void fit(const Dataset& train);

    // Classe majoritaire parmi les k plus proches voisins de x
    // (règle en cas d'égalité : à décider, voir section 12)
    int predict(const Features& x) const;

    // Indices de TOUTE la base d'apprentissage, du plus proche au plus éloigné de x
    // (utilisé par le vote pour fusionner les classements des 5 méthodes)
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