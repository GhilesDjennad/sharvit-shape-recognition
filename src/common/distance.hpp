#pragma once
#include <functional>
#include "common/dataset.hpp"

namespace rf {

// Distance de Manhattan (norme L1)
double manhattan(const Features& a, const Features& b);

// Distance euclidienne (norme L2)
double euclidean(const Features& a, const Features& b);

// Distance de Minkowski (norme Lp), p >= 1
double minkowski(const Features& a, const Features& b, double p);

// "N'importe quelle fonction distance" : permet de passer la distance en paramètre
using DistanceFn = std::function<double(const Features&, const Features&)>;

// Fabrique la distance Lp : distanceLp(1) = manhattan, distanceLp(2) = euclidean
DistanceFn distanceLp(double p);

}  // namespace rf