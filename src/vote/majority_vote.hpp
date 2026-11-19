#pragma once
#include <vector>
#include "knn/knn.hpp"

namespace rf {

// Combine 5 classifieurs kNN (un par méthode M) par vote majoritaire
class MajorityVoteClassifier {
public:
    // classifiers[m] travaille sur la méthode kAllMethods[m]
    // (chacun peut avoir son propre k et sa propre distance)
    explicit MajorityVoteClassifier(std::vector<KnnClassifier> classifiers);

    // trainByMethod[m] = base d'apprentissage de la méthode m
    // (mêmes images dans le même ordre pour les 5 méthodes)
    void fit(const std::vector<Dataset>& trainByMethod);

    // Le vote de chaque classifieur, dans l'ordre des méthodes
    std::vector<int> votes(const std::vector<Features>& xByMethod) const;

    // Classe ayant reçu le plus de votes (règle d'égalité : voir section 12)
    int predict(const std::vector<Features>& xByMethod) const;

    // Classement fusionné des 5 méthodes (ex. fusion de Borda), renvoyé sous
    // forme de labels du plus au moins similaire : entrée de la courbe P/R
    std::vector<int> rankLabels(const std::vector<Features>& xByMethod) const;

private:
    std::vector<KnnClassifier> classifiers_;
    std::vector<int> trainLabels_;
};

}  // namespace rf