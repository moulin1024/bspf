// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-patch structured uniform grids in 2D with ghost-zone interface coupling.
#pragma once

#include <array>
#include <memory>
#include <vector>

#include "bspf/uniform/mapped.hpp"

namespace bspf::uniform {

struct Face {
    int patch = 0;
    int axis = 0;
    int side = 0;
};

struct PatchInterface {
    Face left, right;
    bool reverse = false;
    std::array<double, 2> shift{0.0, 0.0};
};

class MultiPatch2D {
public:
    MultiPatch2D(std::vector<MappedGrid2D> patches, std::vector<PatchInterface> interfaces, double tolerance = 1e-10,
                 int overlap = 8, int stencil = 12);
    int overlap() const { return overlap_; }
    int ghost_depth(const Face& f) const;

    int patch_count() const { return static_cast<int>(patches_.size()); }
    const MappedGrid2D& patch(int p) const;
    const std::vector<PatchInterface>& interfaces() const { return interfaces_; }
    std::vector<Face> boundary_faces() const;
    Eigen::Index node_count() const { return node_count_; }

    std::vector<Field> partial(const std::vector<FieldView>& f, int order_x, int order_y,
                               bool average_shared = true) const;
    std::pair<std::vector<Field>, std::vector<Field>> gradient(const std::vector<FieldView>& f,
                                                               bool average_shared = true) const;
    std::vector<Field> laplacian(const std::vector<FieldView>& f, bool average_shared = true) const;
    std::vector<Field> average_shared(const std::vector<FieldView>& f) const;
    double shared_jump(const std::vector<FieldView>& f) const;

private:
    struct Ghosts {
        int depth = 0;
        std::vector<int> patch;
        std::vector<Eigen::Index> i0, j0;
        std::vector<Eigen::Index> size;
        std::vector<double> wi, wj;
        std::vector<double> dx[2];
    };
    std::vector<std::array<double, 2>> translations_;
    bool locate(int p, const double X[2], double guess[2], double scale) const;
    struct Extension {
        int low = 0, high = 0;
        Ghosts ghosts[2];
        std::shared_ptr<Op> derivative[3];
    };
    void build_extensions(int stencil);
    std::vector<double> ghost_values(int p, int axis, int end, const std::vector<FieldView>& f, int inner_axis = -1,
                                     const std::vector<FieldView>* gy = nullptr) const;
    Field reference_derivative(int p, int axis, int order, const FieldView& own, const std::vector<double>* low,
                               const std::vector<double>* high) const;
    std::pair<Field, Field> reference_derivative_pair(int p, int axis, const FieldView& own,
                                                      const std::vector<double>* low,
                                                      const std::vector<double>* high) const;
    std::vector<Field> physical(const std::vector<FieldView>& f, int order_x, int order_y,
                                bool laplacian_mode = false) const;
    void check(const std::vector<FieldView>& f) const;
    int overlap_ = 0, stencil_ = 12;
    std::vector<std::array<Extension, 2>> extensions_;
    std::vector<MappedGrid2D> patches_;
    std::vector<PatchInterface> interfaces_;
    std::vector<std::vector<std::pair<int, Eigen::Index>>> shared_;
    Eigen::Index node_count_ = 0;
};

}  // namespace bspf::uniform
