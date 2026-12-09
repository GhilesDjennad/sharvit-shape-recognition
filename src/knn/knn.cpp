// src/knn/knn.cpp
// kNN (sujet 2.a) : classement de toute la base par distance croissante,
// puis vote des k premiers voisins. Pas d'apprentissage : fit() mémorise la base.
// Dans les apps, k = 1, 3, 5, 7, 9 et distance L1 ou L2 (run_knn) ;
// le meilleur réglage est choisi sur le taux en leave-one-out.
// Dépendances : knn/knn.hpp (common/dataset, common/distance).
// Auteur : Ghiles Djennad.

#include "knn/knn.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace rf {

KnnClassifier::KnnClassifier(int k, DistanceFn distance)
    : k_(k), distance_(std::move(distance)) {
    if (k_ < 1) {
        throw std::invalid_argument("KnnClassifier : k doit être >= 1");
    }
}

void KnnClassifier::fit(const Dataset& train) {
    if (train.empty()) {
        throw std::invalid_argument("KnnClassifier::fit : base d'apprentissage vide");
    }
    // Copie de la base : le classifieur reste valide même si l'appelant
    // modifie ou détruit sa propre base ensuite.
    train_ = train;
}

std::vector<int> KnnClassifier::rankIndices(const Features& x) const {
    if (train_.empty()) {
        throw std::logic_error("KnnClassifier : appeler fit() avant de classer");
    }

    // 1) Distance entre x et chaque forme de la base (calculée une seule fois)
    std::vector<double> distances(train_.size());
    for (std::size_t i = 0; i < train_.size(); ++i) {
        distances[i] = distance_(x, train_[i].features);
    }

    // 2) Indices 0, 1, 2, ..., n-1 triés par distance croissante.
    //    stable_sort : à distance égale, l'ordre de la base est conservé,
    //    donc le résultat est toujours le même d'une exécution à l'autre.
    std::vector<int> order(train_.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&distances](int a, int b) {
        return distances[a] < distances[b];
    });
    return order;
}

// Classement en labels : en leave-one-out, la requête n'est pas dans la base,
// donc sa classe y apparaît N_u = 11 fois (comptées par l'app pour la courbe P/R).
std::vector<int> KnnClassifier::rankLabels(const Features& x) const {
    std::vector<int> labels;
    for (int index : rankIndices(x)) {
        labels.push_back(train_[index].label);
    }
    return labels;
}

int KnnClassifier::predict(const Features& x) const {
    const std::vector<int> order = rankIndices(x);
    // Si k dépasse la taille de la base, on fait voter toute la base au lieu de planter
    const int k = std::min<int>(k_, static_cast<int>(order.size()));

    // Nombre de voix de chaque classe parmi les k plus proches voisins
    std::map<int, int> votes;
    for (int i = 0; i < k; ++i) {
        ++votes[train_[order[i]].label];
    }

    int bestCount = 0;
    for (const auto& [label, count] : votes) {
        bestCount = std::max(bestCount, count);
    }

    // Règle d'égalité : parmi les classes ex aequo, on prend celle du voisin
    // le plus proche. On parcourt donc les voisins du plus proche au plus loin
    // et on renvoie la première classe qui a le nombre maximal de voix.
    // Règle déterministe et sans rejet ; avec k = 2 et une égalité 1-1, elle
    // revient au 1-NN.
    for (int i = 0; i < k; ++i) {
        const int label = train_[order[i]].label;
        if (votes[label] == bestCount) {
            return label;
        }
    }
    return train_[order[0]].label;  // jamais atteint, mais rassure le compilateur
}

}  // namespace rf