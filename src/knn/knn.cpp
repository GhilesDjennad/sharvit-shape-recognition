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

std::vector<int> KnnClassifier::rankLabels(const Features& x) const {
    std::vector<int> labels;
    for (int index : rankIndices(x)) {
        labels.push_back(train_[index].label);
    }
    return labels;
}

int KnnClassifier::predict(const Features& x) const {
    const std::vector<int> order = rankIndices(x);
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
    for (int i = 0; i < k; ++i) {
        const int label = train_[order[i]].label;
        if (votes[label] == bestCount) {
            return label;
        }
    }
    return train_[order[0]].label;  // jamais atteint, mais rassure le compilateur
}

}  // namespace rf