// src/vote/majority_vote.hpp
// Vote majoritaire à partir de plusieurs méthodes (sujet 2.c) : un kNN par
// méthode, chacun vote pour une classe, la classe la plus votée l'emporte.
// Fournit aussi un classement fusionné (Borda) pour la courbe P/R du vote (3.c).
// Maillon "classifieur" de la chaîne, comme le kNN dont il dépend.
// Dépendances : knn/knn.hpp (donc common/dataset, common/distance).
// Auteur : Ghiles Djennad.

#pragma once
#include <vector>
#include "knn/knn.hpp"

namespace rf {

// Combine plusieurs classifieurs kNN (un par méthode du "jury") par vote majoritaire.
// Le jury du sujet contient les 5 méthodes ; run_vote teste aussi 4 et 3 méthodes.
class MajorityVoteClassifier {
public:
    // classifiers[m] travaille sur la m-ième méthode du jury, c'est-à-dire sur
    // trainByMethod[m] et xByMethod[m] (chacun pourrait avoir son propre k et
    // sa propre distance ; run_vote leur donne la même configuration).
    // Lève std::invalid_argument si la liste est vide.
    explicit MajorityVoteClassifier(std::vector<KnnClassifier> classifiers);

    // trainByMethod[m] = base d'apprentissage de la méthode m.
    // INVARIANT vérifié : mêmes formes dans le même ordre pour toutes les méthodes
    // (même label et même numéro à chaque position). Lève std::invalid_argument
    // si le nombre de bases est faux, si les tailles diffèrent ou si les bases
    // ne sont pas alignées.
    void fit(const std::vector<Dataset>& trainByMethod);

    // Le vote de chaque classifieur, dans l'ordre des méthodes.
    // xByMethod[m] = vecteur de la forme requête dans la méthode m.
    // Lève std::invalid_argument si le nombre de vecteurs est faux.
    std::vector<int> votes(const std::vector<Features>& xByMethod) const;

    // Classe ayant reçu le plus de votes. En cas d'égalité (ex. 2-2-1), on
    // départage avec le classement de Borda : la classe ex aequo qui apparaît
    // le plus tôt dans ce classement gagne. Pas de rejet.
    int predict(const std::vector<Features>& xByMethod) const;

    // Classement fusionné des méthodes par la méthode de Borda, renvoyé sous
    // forme de labels du plus au moins similaire : entrée de la courbe P/R
    std::vector<int> rankLabels(const std::vector<Features>& xByMethod) const;

private:
    std::vector<KnnClassifier> classifiers_;
    std::vector<int> trainLabels_;
};

}  // namespace rf