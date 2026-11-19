#include "common/dataset.hpp"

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

}  // namespace rf