#pragma once
#include <string>
#include <vector>

namespace rf {

// Vecteur caractéristique d'une forme
using Features = std::vector<double>;

// Les 5 méthodes de représentation fournies par le prof
enum class Method { ART, ZRK, GFD, YNG, SA };
inline const std::vector<Method> kAllMethods = {
    Method::ART, Method::ZRK, Method::GFD, Method::YNG, Method::SA};

// Nom de la méthode = extension du fichier : Method::ART -> "ART"
std::string methodName(Method method);

// Une forme = un fichier SxxNyyy.MET
struct Sample {
    int label;          // classe, numérotée à partir de 0 : label = xx - 1
    int index;          // numéro d'échantillon yyy (1..12), pour l'affichage
    Features features;  // vecteur lu dans le fichier
};

using Dataset = std::vector<Sample>;

// Construit le nom de fichier : (classe 1, échantillon 3, ART) -> "s01n003.art"
std::string sampleFilePath(int classNumber, int sampleNumber, Method method);
std::string sampleFileName(int classNumber, int sampleNumber, Method method);

// Lit toutes les valeurs numériques d'un fichier .MET
// Lève std::runtime_error si le fichier est introuvable ou vide.
Features readFeatureFile(const std::string& path);

// Charge les nbClasses premières classes pour une méthode.
// INVARIANT : échantillons triés par classe puis par numéro, donc l'élément i
// est la même image dans les 5 datasets (indispensable pour le vote).
Dataset loadDataset(const std::string& dataDir, Method method,
                    int nbClasses = 6, int samplesPerClass = 12);

// Liste des labels d'un dataset (pratique pour les découpages et les métriques)
std::vector<int> labelsOf(const Dataset& data);

}  // namespace rf