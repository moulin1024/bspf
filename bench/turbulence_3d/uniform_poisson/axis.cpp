// Emit native uniform-sample BSPF cardinal functions on supplied evaluation points.
#include "bspf/line.hpp"
#include "bspf/op.hpp"
#include <algorithm>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    if (argc != 5 && argc != 9 && argc != 10) return 2;
    const int n=std::stoi(argv[1]), q=std::stoi(argv[2]), order=std::stoi(argv[3]);
    bspf::Vector z(q);
    if (!std::cin.read(reinterpret_cast<char*>(z.data()),q*sizeof(double))) return 2;
    bspf::LineOptions options;
    const std::string preset=argv[4];
    const bool refined=preset=="refined" || preset=="refined8" || preset=="refined12pt";
    const bool order8=preset=="jets8" || preset=="refined8";
    if (preset=="jets6" || refined || order8) {
        options.degree=9;
        options.n_basis=refined ? std::max(18,9+(n-1)/8) : 18;
        options.constraint_order=order8 ? 8 : 6;
        options.boundary_points=preset=="refined12pt" ? 12 : 16;
        options.endpoint_method=bspf::EndpointMethod::Chebyshev;
        options.chebyshev_modes=12;
        options.lam=1e-6;
    } else if (preset!="default") return 2;
    if (argc >= 9) {
        if (preset != "refined8") return 2;
        options.boundary_points = std::stoi(argv[5]);
        options.chebyshev_modes = std::stoi(argv[6]);
        options.chebyshev_alpha = std::stod(argv[7]);
        options.lam = std::stod(argv[8]);
    }
    if (argc == 10) {
        const int subdivisions = std::stoi(argv[9]);
        if (subdivisions < 1 || subdivisions > 8) return 2;
        const int spans = *options.n_basis - options.degree;
        std::vector<double> knots(options.degree + 1, 0.);
        for (int j = 0; j < spans; ++j) {
            const int parts = (j < 2 || j >= spans - 2) ? subdivisions : 1;
            for (int k = 1; k <= parts; ++k)
                knots.push_back((j + double(k) / parts) / spans);
        }
        knots.insert(knots.end(), options.degree, 1.);
        options.knots = Eigen::Map<bspf::Vector>(knots.data(), knots.size());
        options.n_basis.reset();
    }
    const bspf::Line line(bspf::Vector::LinSpaced(n,0.,1.), options);
    if (order == -2) {
        const bspf::Matrix fit = line.fit_samples() + line.fit_jets() * line.jet_map();
        const auto& knots = line.knots();
        std::cout.write(reinterpret_cast<const char*>(knots.data()), knots.size()*sizeof(double));
        std::cout.write(reinterpret_cast<const char*>(fit.data()), fit.size()*sizeof(double));
        return std::cout ? 0 : 1;
    }
    if (order == -1) {
        const auto weights = line.quadrature().matrix();
        std::cout.write(reinterpret_cast<const char*>(weights.data()), n*sizeof(double));
        return std::cout ? 0 : 1;
    }
    for (int k=0;k<=order;++k) {
        const Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> a=line.evaluate(z,k).matrix();
        std::cout.write(reinterpret_cast<const char*>(a.data()),a.size()*sizeof(double));
    }
    return std::cout ? 0 : 1;
}
