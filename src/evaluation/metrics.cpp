// src/evaluation/metrics.cpp
// Matrice de confusion et critères d'évaluation (sujet 3.b, cours 2, sections 2.2 et 2.4).
// Utilisée par les trois apps : une matrice par configuration et par protocole,
// cumulée sur tous les découpages (toutes les formes de test d'un protocole).
// Dépendances : evaluation/metrics.hpp.
// Auteur : Ales Ferhani.

#include "evaluation/metrics.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace rf {

namespace {

// Division "protégée" : renvoie 0 quand le dénominateur est nul.
// Cas concrets : classe jamais prédite (précision), classe absente (rappel),
// P + R = 0 (F1), matrice vide (taux de reconnaissance).
// On évite ainsi les NaN qui se propageraient dans les moyennes.
double safeDivide(double numerator, double denominator) {
    if (denominator == 0.0) {
        return 0.0;
    }
    return numerator / denominator;
}

// Vérifie qu'un label est dans [0, nbClasses[.
// Un label égal à nbClasses trahit souvent l'oubli du "-1" (labels à partir de 0).
void checkLabel(int label, int nbClasses) {
    if (label < 0 || label >= nbClasses) {
        throw std::out_of_range("ConfusionMatrix : label " + std::to_string(label) +
                                " hors de [0, " + std::to_string(nbClasses) + "[");
    }
}

}  // namespace

ConfusionMatrix::ConfusionMatrix(int nbClasses)
    : nbClasses_(nbClasses) {
    if (nbClasses <= 0) {
        throw std::invalid_argument("ConfusionMatrix : nbClasses doit être > 0");
    }
    // Matrice carrée nbClasses x nbClasses remplie de zéros
    counts_.assign(nbClasses, std::vector<int>(nbClasses, 0));
}

void ConfusionMatrix::add(int trueLabel, int predictedLabel) {
    checkLabel(trueLabel, nbClasses_);
    checkLabel(predictedLabel, nbClasses_);
    // Ligne = vraie classe, colonne = classe prédite
    ++counts_[trueLabel][predictedLabel];
}

int ConfusionMatrix::count(int trueLabel, int predictedLabel) const {
    checkLabel(trueLabel, nbClasses_);
    checkLabel(predictedLabel, nbClasses_);
    return counts_[trueLabel][predictedLabel];
}

int ConfusionMatrix::total() const {
    // N = somme de toutes les cases
    int n = 0;
    for (int t = 0; t < nbClasses_; ++t) {
        for (int p = 0; p < nbClasses_; ++p) {
            n += counts_[t][p];
        }
    }
    return n;
}

double ConfusionMatrix::accuracy() const {
    // Trec = somme de la diagonale / N (bonnes réponses / nombre total)
    int correct = 0;
    for (int c = 0; c < nbClasses_; ++c) {
        correct += counts_[c][c];
    }
    return safeDivide(correct, total());
}

double ConfusionMatrix::precision(int label) const {
    checkLabel(label, nbClasses_);
    // P_i = M_ii / somme de la COLONNE i (tout ce qui a été prédit "i")
    int predictedAsLabel = 0;
    for (int t = 0; t < nbClasses_; ++t) {
        predictedAsLabel += counts_[t][label];
    }
    return safeDivide(counts_[label][label], predictedAsLabel);
}

double ConfusionMatrix::recall(int label) const {
    checkLabel(label, nbClasses_);
    // R_i = M_ii / somme de la LIGNE i (tous les échantillons vraiment de classe i)
    int trulyLabel = 0;
    for (int p = 0; p < nbClasses_; ++p) {
        trulyLabel += counts_[label][p];
    }
    return safeDivide(counts_[label][label], trulyLabel);
}

double ConfusionMatrix::fMeasure(int label) const {
    // F1 = 2PR / (P + R) : moyenne harmonique de la précision et du rappel
    const double p = precision(label);
    const double r = recall(label);
    return safeDivide(2.0 * p * r, p + r);
}

double ConfusionMatrix::macroFMeasure() const {
    // Macro-moyenne : moyenne simple des F1, chaque classe pèse autant
    double sum = 0.0;
    for (int c = 0; c < nbClasses_; ++c) {
        sum += fMeasure(c);
    }
    return sum / nbClasses_;
}

void ConfusionMatrix::print(std::ostream& out) const {
    // Affichage lisible : classes numérotées à partir de 1 (convention d'affichage)
    const int width = 5;
    out << "vrai\\predit";
    for (int p = 0; p < nbClasses_; ++p) {
        out << std::setw(width) << (p + 1);
    }
    out << '\n';
    for (int t = 0; t < nbClasses_; ++t) {
        out << std::setw(11) << (t + 1);
        for (int p = 0; p < nbClasses_; ++p) {
            out << std::setw(width) << counts_[t][p];
        }
        out << '\n';
    }
    out << "Taux de reconnaissance : " << std::fixed << std::setprecision(4)
        << accuracy() << "  (N = " << total() << ")\n";
    out << "F1 macro               : " << macroFMeasure() << '\n';
    out.unsetf(std::ios::fixed);  // ne pas modifier durablement le flux de l'appelant
}

void ConfusionMatrix::writeCsv(const std::string& path) const {
    std::ofstream file(path);
    if (!file) {
        throw std::runtime_error("ConfusionMatrix::writeCsv : impossible d'ouvrir " + path);
    }
    // En-tête : vrai\predit,1,2,...,C (classes affichées à partir de 1)
    file << "vrai\\predit";
    for (int p = 0; p < nbClasses_; ++p) {
        file << ',' << (p + 1);
    }
    file << '\n';
    // Une ligne par vraie classe
    for (int t = 0; t < nbClasses_; ++t) {
        file << (t + 1);
        for (int p = 0; p < nbClasses_; ++p) {
            file << ',' << counts_[t][p];
        }
        file << '\n';
    }
}

}  // namespace rf
