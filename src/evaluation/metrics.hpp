#pragma once
#include <ostream>
#include <string>
#include <vector>

namespace rf {

class ConfusionMatrix {
public:
    explicit ConfusionMatrix(int nbClasses);

    // Enregistre une prédiction (labels numérotés à partir de 0)
    void add(int trueLabel, int predictedLabel);

    int count(int trueLabel, int predictedLabel) const;
    int total() const;

    double accuracy() const;            // taux de reconnaissance global
    double precision(int label) const;  // 0 si la classe n'est jamais prédite
    double recall(int label) const;
    double fMeasure(int label) const;   // F1 = 2PR / (P + R)
    double macroFMeasure() const;       // moyenne des F1 de toutes les classes

    void print(std::ostream& out) const;
    void writeCsv(const std::string& path) const;

private:
    int nbClasses_;
    std::vector<std::vector<int>> counts_;  // counts_[vrai][prédit]
};

}  // namespace rf