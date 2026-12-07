"""Regenerate all 16 manuscript and supplement figures into ../figures/."""
import plot_basin_acoustics
import plot_basin_refinement
import plot_five_hole_comparison
import plot_five_hole_preview
import plot_landau_damping
import plot_landau_spatial_cost
import plot_landau_three_spaces
import plot_landau_velocity_slice
import plot_same_space
import plot_shelf_cpp_ab2
import plot_shelf_fitted
import plot_square_dirichlet
import plot_square_stabilized
import plot_tb_endpoint_condition


def main():
    modules = [
        plot_tb_endpoint_condition,
        plot_same_space,
        plot_square_dirichlet,
        plot_square_stabilized,
        plot_five_hole_preview,
        plot_five_hole_comparison,
        plot_basin_acoustics,
        plot_landau_damping,
        plot_landau_three_spaces,
        plot_landau_velocity_slice,
        plot_shelf_cpp_ab2,
        plot_basin_refinement,
        plot_landau_spatial_cost,
        plot_shelf_fitted,
    ]
    for mod in modules:
        print(f"Running {mod.__name__}...", flush=True)
        mod.main()
    print("All 16 figures generated in docs/paper/CMAME2027/figures/.")


if __name__ == "__main__":
    main()
