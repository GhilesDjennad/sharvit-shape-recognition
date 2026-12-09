// src/common/dataset.cpp
// Lecture des fichiers de descripteurs et construction des bases (sujet, étape 1).
// Les noms réels diffèrent de l'énoncé : fichiers en minuscules sCCnNNN.<ext>,
// rangés dans un dossier par méthode (et non des fichiers SxxNyyy.MET à plat).
// Le fichier ZRK s05n011, nommé "s05n011.zrkt.txt" dans l'archive du prof,
// a été renommé en "s05n011.zrk.txt" dans data/ : aucun cas particulier ici.
// Dépendances : common/dataset.hpp.
// Auteur : Ghiles Djennad.

#include "common/dataset.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace rf {

// Extension des fichiers d'une méthode, différente de son nom (ZRK -> "zrk.txt").
// "static" : fonction visible uniquement dans ce .cpp, personne d'autre n'en a besoin.
static std::string fileExtension(Method method) {
    switch (method) {
        case Method::ART: return "art";
        case Method::ZRK: return "zrk.txt";
        case Method::GFD: return "gfd";
        case Method::YNG: return "yng";
        case Method::SA:  return "sa";
    }
    throw std::invalid_argument("fileExtension : méthode inconnue");
}

std::string methodName(Method method) {
    switch (method) {
        case Method::ART: return "ART";
        case Method::ZRK: return "ZRK";
        case Method::GFD: return "GFD";
        case Method::YNG: return "YNG";
        case Method::SA:  return "SA";
    }
    throw std::invalid_argument("methodName : méthode inconnue");
}

std::string sampleFilePath(int classNumber, int sampleNumber, Method method) {
    // setw + setfill('0') : zéros en tête, comme dans les vrais noms (s01n003).
    // Sous Linux et macOS la casse compte : les noms doivent rester en minuscules.
    std::ostringstream path;
    path << methodName(method) << '/'
         << 's' << std::setw(2) << std::setfill('0') << classNumber
         << 'n' << std::setw(3) << std::setfill('0') << sampleNumber
         << '.' << fileExtension(method);
    return path.str();
}

Features readFeatureFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("readFeatureFile : impossible d'ouvrir " + path);
    }

    // ">>" saute tous les blancs (espaces, retours à la ligne, \r des fichiers
    // Windows), donc le format "une valeur par ligne" est lu sans traitement spécial.
    Features features;
    double value;
    while (file >> value) {
        features.push_back(value);
    }

    // On sort de la boucle soit à la fin du fichier (normal), soit sur un texte
    // qui n'est pas un nombre (fichier corrompu) : il faut distinguer les deux.
    if (!file.eof()) {
        throw std::runtime_error("readFeatureFile : valeur non numérique dans " + path);
    }
    if (features.empty()) {
        throw std::runtime_error("readFeatureFile : fichier vide " + path);
    }
    return features;
}

Dataset loadDataset(const std::string& dataDir, Method method,
                    int nbClasses, int samplesPerClass) {
    Dataset data;
    data.reserve(static_cast<std::size_t>(nbClasses) * samplesPerClass);

    // Boucle classes PUIS échantillons : c'est ce qui garantit l'INVARIANT
    // (élément i = même image dans les 5 datasets).
    for (int classNumber = 1; classNumber <= nbClasses; ++classNumber) {
        for (int sampleNumber = 1; sampleNumber <= samplesPerClass; ++sampleNumber) {
            Sample sample;
            sample.label = classNumber - 1;  // labels numérotés à partir de 0
            sample.index = sampleNumber;
            sample.features = readFeatureFile(
                dataDir + "/" + sampleFilePath(classNumber, sampleNumber, method));

            // Tous les vecteurs d'une méthode doivent avoir la même taille,
            // sinon les distances n'ont pas de sens.
            if (!data.empty() && sample.features.size() != data.front().features.size()) {
                throw std::runtime_error("loadDataset : taille de vecteur incohérente pour " +
                                         sampleFilePath(classNumber, sampleNumber, method));
            }
            data.push_back(sample);
        }
    }
    return data;
}

std::vector<int> labelsOf(const Dataset& data) {
    std::vector<int> labels;
    labels.reserve(data.size());
    for (const Sample& sample : data) {
        labels.push_back(sample.label);
    }
    return labels;
}

}  // namespace rf