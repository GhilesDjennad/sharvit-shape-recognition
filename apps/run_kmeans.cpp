// apps/run_kmeans.cpp
// Expériences k-means (approche 2.b, non supervisée) sur les 5 méthodes.
// Chaîne : lecture -> z-score éventuel (sur toutes les formes) -> k-means
// (meilleur J_e sur 10 lancements) -> évaluation a posteriori par classe
// majoritaire (pureté, matrice de confusion, sujet 3.b) -> CSV.
// Dépendances : common (dataset, normalization), evaluation (metrics), kmeans.
// Auteur : Ales Ferhani.
//
// Usage : ./build/run_kmeans <dossier_data> <nbClasses>     (à lancer depuis la racine du dépôt)
//
// Pour chaque méthode : k = nbClasses, init aléatoire et k-means++, 10 lancements
// (bestOfRuns, on garde le plus petit J_e), données brutes et z-score.
// Pas de découpage apprentissage / test : le k-means n'utilise pas les labels pour apprendre.
// Les labels ne servent qu'à l'évaluation (pureté, taux de reconnaissance).
//
// Sorties (<C> = nbClasses, comme dans run_knn et run_vote : un lancement avec
// 12 ou 18 classes n'écrase pas les résultats à 6 classes) :
//   results/kmeans_scores_<C>c.csv : method,init,normalized,nbClasses,sse,purity,accuracy
//   results/kmeans_confusion_<METHODE>_<raw|zscore>_<C>c.csv : matrices de confusion (k-means++)

#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/dataset.hpp"
#include "common/normalization.hpp"
#include "evaluation/metrics.hpp"
#include "kmeans/kmeans.hpp"

namespace {

// Paramètres des expériences (identiques pour toutes les méthodes)
const int kMaxIterations = 100;  // largement suffisant : convergence en < 20 tours en pratique
const int kNbRuns = 10;          // lancements de bestOfRuns (le k-means trouve un minimum local)
const unsigned kSeed = 0;        // graines 0..9 -> résultats reproductibles
// Grille : 5 méthodes x 2 normalisations (raw, zscore) x 2 initialisations
// (random, kmeans++) = 20 lignes dans kmeans_scores_<C>c.csv.

std::string initName(rf::KMeansInit init) {
    return init == rf::KMeansInit::RandomSamples ? "random" : "kmeans++";
}

// Résultat d'une configuration (méthode, init, normalisation)
struct Experiment {
    rf::Method method;
    rf::KMeansInit init;
    bool normalized;
    rf::KMeansResult result;
    double purity;
    double accuracy;
    rf::ConfusionMatrix confusion;  // lignes = vraie classe, colonnes = classe du cluster
};

// Lance bestOfRuns et évalue a posteriori avec les labels
Experiment runExperiment(const rf::Dataset& data, rf::Method method, rf::KMeansInit init,
                         bool normalized, int nbClasses) {
    Experiment e{method, init, normalized, {}, 0.0, 0.0, rf::ConfusionMatrix(nbClasses)};
    // k = nbClasses : on cherche autant de groupes que de classes
    e.result = rf::bestOfRuns(data, nbClasses, kMaxIterations, kNbRuns, kSeed, init);
    e.purity = rf::purity(e.result, data, nbClasses);

    // Matrice de confusion : vraie classe -> classe majoritaire du cluster de la forme
    const std::vector<int> clusterClass = rf::clusterToClass(e.result, data, nbClasses);
    for (std::size_t i = 0; i < data.size(); ++i) {
        e.confusion.add(data[i].label, clusterClass[e.result.assignment[i]]);
    }
    // Avec l'association majoritaire, ce taux est égal à la pureté (voir rapport)
    e.accuracy = e.confusion.accuracy();
    return e;
}

// Une matrice de confusion par méthode et par normalisation, en k-means++ :
// results/kmeans_confusion_<METHODE>_<raw|zscore>_<C>c.csv
// (la normalisation change trop les résultats pour n'en garder qu'une)
// suffix = "_<C>c.csv", construit dans main() à partir de nbClasses
void writeConfusionFiles(const std::vector<Experiment>& experiments, const std::string& suffix) {
    for (const Experiment& e : experiments) {
        if (e.init != rf::KMeansInit::KMeansPlusPlus) {
            continue;
        }
        const std::string path = "results/kmeans_confusion_" + rf::methodName(e.method) +
                                 (e.normalized ? "_zscore" : "_raw") + suffix;
        e.confusion.writeCsv(path);
    }
}

void writeScoresCsv(const std::vector<Experiment>& experiments, int nbClasses,
                    const std::string& path) {
    std::ofstream file(path);
    if (!file) {
        throw std::runtime_error("impossible d'ouvrir " + path +
                                 " (lancer le programme depuis la racine du dépôt)");
    }
    file << "method,init,normalized,nbClasses,sse,purity,accuracy\n";
    file << std::fixed << std::setprecision(6);
    for (const Experiment& e : experiments) {
        file << rf::methodName(e.method) << ',' << initName(e.init) << ','
             << (e.normalized ? "zscore" : "raw") << ',' << nbClasses << ','
             << e.result.sse << ',' << e.purity << ',' << e.accuracy << '\n';
    }
}

void printTable(const std::vector<Experiment>& experiments) {
    std::cout << std::left << std::setw(8) << "methode" << std::setw(10) << "init"
              << std::setw(8) << "norm" << std::right << std::setw(16) << "J_e"
              << std::setw(10) << "purete" << std::setw(8) << "iter" << '\n';
    for (const Experiment& e : experiments) {
        std::cout << std::left << std::setw(8) << rf::methodName(e.method)
                  << std::setw(10) << initName(e.init)
                  << std::setw(8) << (e.normalized ? "zscore" : "raw") << std::right
                  << std::setw(16) << std::setprecision(4) << std::fixed << e.result.sse
                  << std::setw(10) << e.purity
                  << std::setw(8) << e.result.iterations << '\n';
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage : " << argv[0] << " <dossier_data> <nbClasses>\n";
        return 1;
    }
    const std::string dataDir = argv[1];
    int nbClasses = 0;
    try {
        nbClasses = std::stoi(argv[2]);
    } catch (const std::exception&) {
        std::cerr << "nbClasses doit être un entier\n";
        return 1;
    }
    if (nbClasses < 1 || nbClasses > 18) {
        std::cerr << "nbClasses doit être entre 1 et 18\n";
        return 1;
    }

    // Suffixe des fichiers de résultats, comme dans run_knn et run_vote : "_6c.csv", "_12c.csv"...
    const std::string suffix = "_" + std::to_string(nbClasses) + "c.csv";
    const std::string scoresPath = "results/kmeans_scores" + suffix;

    try {
        std::vector<Experiment> experiments;
        for (rf::Method method : rf::kAllMethods) {
            const rf::Dataset raw = rf::loadDataset(dataDir, method, nbClasses);
            // z-score appris sur TOUTES les formes : ce n'est pas une fuite,
            // car le k-means n'utilise pas les labels et il n'y a pas de base de test.
            const rf::Dataset zscore = rf::normalize(raw, rf::fitNormalizer(raw));

            for (bool normalized : {false, true}) {
                const rf::Dataset& data = normalized ? zscore : raw;
                for (rf::KMeansInit init : {rf::KMeansInit::RandomSamples,
                                            rf::KMeansInit::KMeansPlusPlus}) {
                    experiments.push_back(
                        runExperiment(data, method, init, normalized, nbClasses));
                }
            }
        }

        std::cout << "k-means, " << nbClasses << " classes, k = " << nbClasses
                  << ", meilleur J_e sur " << kNbRuns << " lancements\n\n";
        printTable(experiments);
        writeScoresCsv(experiments, nbClasses, scoresPath);
        std::cout << "\nScores ecrits dans " << scoresPath << '\n';
        writeConfusionFiles(experiments, suffix);
        std::cout << "Matrices de confusion (k-means++) : results/kmeans_confusion_<METHODE>_<raw|zscore>"
                  << suffix << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Erreur : " << error.what() << '\n';
        return 1;
    }
    return 0;
}
