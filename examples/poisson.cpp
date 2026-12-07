#include "gutil.hpp"
#include "geovox.hpp"

#include <Eigen/Sparse>
#include <Eigen/IterativeLinearSolvers>
#include <vector>
#include <cmath>
#include <iostream>
#include <span>
#include <string>

#ifndef GV_TEST_DOMAIN_PERIOD
	#define GV_TEST_DOMAIN_PERIOD 0b111
#endif

///////////////////////////////////////////////////////////////////////////
/// Diffuse Domain solver for the Laplace/Poisson equation, single analytic
/// sphere obstacle (no octree/assembly -- the SDF is one closed-form lambda):
///     -Delta(u) = f    in the true domain (outside the sphere)
///     u = g            on the diffuse interface (sphere surface)
///     periodic         on the outer box boundary
///
/// DDM1 (Benfield & Dedner, arXiv:2509.25115):
///     a(u,v) = int_B  phi*grad(u).grad(v) + eps^-3*(1-phi)*u*v  dx
///     l(v)   = int_B  phi*f*v             + eps^-3*(1-phi)*g*v  dx
///
/// g is evaluated directly at the quadrature point (no gradient-based
/// boundary-extension logic) -- we use constant functions for g in these tests.
///////////////////////////////////////////////////////////////////////////

using Scalar_t      = double;
using Point_t       = gutil::Point<3,Scalar_t>;
using Box_t         = gutil::Box<3,Scalar_t>;
constexpr size_t NQ = 4; //number of quadrature points per-axis (NQ^3 per element)

constexpr Box_t domain{{-1.25,-1.25,-1.25},{1.25,1.25,1.25}};
constexpr Scalar_t sphere_radius = 1.0;
inline constexpr auto sphere_sdf = [](std::span<Scalar_t> sdf, std::span<const Scalar_t> x, std::span<const Scalar_t> y, std::span<const Scalar_t> z) noexcept {
	const size_t N = x.size();
	GUTIL_SIMD()
	for (size_t i=0; i<N; ++i) {
		sdf[i] = std::sqrt(x[i]*x[i] + y[i]*y[i] + z[i]*z[i]) - sphere_radius; //inside the sphere is the domain of interest
	}
};

using SDFunction_t  = GV::SDFunction<Scalar_t, decltype(sphere_sdf)>;
using MeshHandler_t = GV::DiffuseDomainMeshHandler<SDFunction_t>;

using Mesh_t  = typename MeshHandler_t::Mesh_t;
using Elem_t  = typename Mesh_t::Elem_t;
using Vert_t  = typename Mesh_t::Vert_t;

using DOF_t         = GV::Keys::DOFS::VoxelQ1<GV_TEST_DOMAIN_PERIOD>;
using DofHandler_t  = GV::CharmsHandlerQH<Mesh_t,DOF_t>;
using CoefHandler_t = GV::CoefHandler<DofHandler_t,Scalar_t,1>;

inline constexpr auto f_source   = [](Scalar_t, Scalar_t, Scalar_t) constexpr noexcept { return Scalar_t{1}; };
inline constexpr auto g_boundary = [](Scalar_t, Scalar_t, Scalar_t) constexpr noexcept { return Scalar_t{0}; };

inline constexpr auto u_exact    = [](Scalar_t x, Scalar_t y, Scalar_t z) constexpr noexcept {
	return Scalar_t{-0.166666666666666667} * (x*x + y*y + z*z - sphere_radius*sphere_radius); };
inline constexpr auto u_grad_x   = [](Scalar_t x, Scalar_t y, Scalar_t z) constexpr noexcept { return Scalar_t{-0.3333333333333333}*x; };
inline constexpr auto u_grad_y   = [](Scalar_t x, Scalar_t y, Scalar_t z) constexpr noexcept { return Scalar_t{-0.3333333333333333}*y; };
inline constexpr auto u_grad_z   = [](Scalar_t x, Scalar_t y, Scalar_t z) constexpr noexcept { return Scalar_t{-0.3333333333333333}*z; };


///////////////////////////////////////////////////////////////////////////
/// Utility functions
///////////////////////////////////////////////////////////////////////////
struct TestConfig {
	std::string test_name     = "ddm_laplace_sphere";
	size_t      initial_depth = 3;
	Scalar_t    tol           = 0.25;
	uint8_t     n_refine      = 3;
	bool        save_intermediate_vtk = 0;
	bool        save_final_vtk        = 0;
};

TestConfig parse_args(int argc, char* argv[]) {
	TestConfig cfg;
	std::vector<std::string> args(argv, argv+argc);
	for (size_t i=0; i<args.size(); ++i) {
		if      (args[i] == "-name") { cfg.test_name     = args[++i]; }
		else if (args[i] == "-ID")   { cfg.initial_depth = atoi(args[++i].c_str()); }
		else if (args[i] == "-TOL")  { cfg.tol           = atof(args[++i].c_str()); }
		else if (args[i] == "-NR")   { cfg.n_refine      = atoi(args[++i].c_str()); }
		else if (args[i] == "-SALL") { cfg.save_intermediate_vtk = true; cfg.save_final_vtk = true;}
		else if (args[i] == "-S")    { cfg.save_final_vtk = true;}
	}
	return cfg;
}


///////////////////////////////////////////////////////////////////////////
/// Set up diffuse domain form weights
///////////////////////////////////////////////////////////////////////////
using InteriorWeight_t = GV::AssemblyPhaseFieldWeight<SDFunction_t,true>;
using ExteriorWeight_t = GV::AssemblyPhaseFieldWeight<SDFunction_t,false>;
using SourceWeight_t   = decltype(GV::FunctionWeight<f_source>{} * InteriorWeight_t{});
using BoundaryWeight_t = decltype(GV::FunctionWeight<g_boundary>{} * ExteriorWeight_t{});


///////////////////////////////////////////////////////////////////////////
/// Solution routines
///////////////////////////////////////////////////////////////////////////
void solve_uniform_refine(const TestConfig& cfg) {
	GUTIL_TIMER("Diffuse Domain Laplace: uniform_refine");

	std::cout << "Initial depth= " << (int)cfg.initial_depth << "\n"
	          << "N_Refinements= " << (int)cfg.n_refine << "\n";

	/// Set up mesh and diffuse domain
	MeshHandler_t mesh_handler(domain, cfg.initial_depth + cfg.n_refine);
	SDFunction_t sdfunction(sphere_sdf, nullptr, nullptr); //only need the signed distance
	mesh_handler.set_sdfunction(&sdfunction);
	mesh_handler.mesh.set_depth(cfg.initial_depth);

	/// Set up the degrees of freedom and coefficients
	DofHandler_t d_handler(mesh_handler.mesh);
	d_handler.init_dofs();

	CoefHandler_t c_handler(d_handler);
	c_handler.init_coefs();

	/// Set up diffuse domain form weights
	/// NOTE: due to the way that the form is implemented, the sdfunction must be statically linked
	InteriorWeight_t::set_sdfunction(&sdfunction);
	ExteriorWeight_t::set_sdfunction(&sdfunction);

	/// Set up storage for h_min, n_dofs, eps, H1 err, L2 err
	std::vector<Scalar_t> h_min, eps_vals, h1_err, l2_err;
	std::vector<size_t> n_dofs;

	/// Primary loop
	for (uint8_t level=0; level<=cfg.n_refine; ++level) {
		//uniform refine
		if (level > 0) {
			d_handler.refine(mesh_handler.mesh.element_begin(), mesh_handler.mesh.element_end());
			mesh_handler.mesh.process_refine();
			c_handler.prolong_coefs();
		}

		//set diffuse domain interface parameter
		const Scalar_t eps = Scalar_t{1.5} * mesh_handler.min_element_size();
		sdfunction.set_eps(eps);
		const Scalar_t eps3_inv = Scalar_t{1} / (eps*eps*eps);

		//record current state
		std::cout << "level: " << (int)level << "/" << (int)cfg.n_refine << "\n"
		          << "h_min: " << mesh_handler.min_element_size() << "\n"
		          << "  eps: " << sdfunction.read_eps() << "\n"
		          << "n_dof: " << d_handler.n_dofs() << "\n";
		h_min.push_back(mesh_handler.min_element_size());
		eps_vals.push_back(sdfunction.read_eps());
		n_dofs.push_back(d_handler.n_dofs());

		// LHS bilinear forms
		auto laplace_form = GV::MakeBilinearForm<NQ,Scalar_t>(d_handler, GV::H1BilinearKernel<InteriorWeight_t>{});
		auto penalty_form = GV::MakeBilinearForm<NQ,Scalar_t>(d_handler, eps3_inv*GV::L2BilinearKernel<ExteriorWeight_t>{});

		// RHS linear forms
		auto source_form   = GV::MakeLinearForm<NQ,Scalar_t>(d_handler, GV::L2LinearKernel<SourceWeight_t>{});
		auto boundary_form = GV::MakeLinearForm<NQ,Scalar_t>(d_handler, eps3_inv*GV::L2LinearKernel<BoundaryWeight_t>{});

		// Assemble the LHS
		const size_t n = d_handler.n_dofs();
		Eigen::SparseMatrix<Scalar_t> A(n,n);
		{
			std::vector<GV::Triplet<Scalar_t,Eigen::Index>> triplets;
			laplace_form.build_triplets(triplets);
			penalty_form.build_triplets(triplets);
			A.setFromTriplets(triplets.begin(), triplets.end());
		}

		// Assemble the RHS
		std::vector<Scalar_t> rhs(n, 0);
		{
			source_form.evaluate_vector(std::span<Scalar_t>(rhs));
			boundary_form.evaluate_vector(std::span<Scalar_t>(rhs));
		}
		Eigen::Map<Eigen::VectorXd> b(rhs.data(), n);

		// Solve via conjugate gradient
		{
			Eigen::Map<Eigen::VectorXd> x(c_handler.get_coefs(0).data(), c_handler.get_coefs(0).size());
			Eigen::ConjugateGradient<Eigen::SparseMatrix<Scalar_t>> solver;
			// Eigen::SimplicialLDLT<Eigen::SparseMatrix<Scalar_t>> solver;
			solver.compute(A);
			if (solver.info() != Eigen::Success) {
				GUTIL_LOG("ERROR: matrix factorization failed at level ", (int)level);
				return;
			}
			Eigen::VectorXd solved = solver.solveWithGuess(b, x);
			// Eigen::VectorXd solved = solver.solve(b);
			x = solved;
			GUTIL_LOG("  CG iterations: ", solver.iterations(), "   estimated error: ", solver.error());
			if (solver.info() != Eigen::Success) {
				GUTIL_LOG("WARNING: CG did not converge at level ", (int)level);
			}
		}

		// Post-process: compute errors
		auto l2_err_form  = GV::MakeLinearForm<NQ,Scalar_t>(d_handler, GV::L2ExactErrorKernel<u_exact,InteriorWeight_t>{});
		auto h1_err_form  = GV::MakeLinearForm<NQ,Scalar_t>(d_handler, GV::H1ExactErrorKernel<u_grad_x,u_grad_y,u_grad_z,InteriorWeight_t>{});
		l2_err.push_back(l2_err_form.evaluate(c_handler.get_coefs(0)));
		h1_err.push_back(h1_err_form.evaluate(c_handler.get_coefs(0)));

		// Post-process: save solution to .vtk file
		if ( (level<cfg.n_refine && cfg.save_intermediate_vtk) || (level==cfg.n_refine && cfg.save_final_vtk)) {
			std::string filename;
			if (cfg.save_intermediate_vtk) {
				filename =  cfg.test_name + "_level" + std::to_string(level) + ".vtk";
			}
			else {
				filename = cfg.test_name + ".vtk";
			}

			 
			GUTIL_TIMER("Saving mesh as ", filename);
			mesh_handler.mesh.collect_vertices();
			mesh_handler.mesh.save_as_binary(filename);

			const Mesh_t& mesh = mesh_handler.mesh;
			auto sd_lookup = GV::make_feature_lookup<Vert_t>(
				[&](Vert_t vtx) { return sdfunction.signed_distance(mesh.geo_coord(vtx)); }, "signed_distance");
			auto phi_lookup = GV::make_feature_lookup<Vert_t>(
				[&](Vert_t vtx) { return sdfunction.heaviside(mesh.geo_coord(vtx)); }, "phi");


			std::vector<Scalar_t> u_vals = c_handler.evaluate(0, mesh.vertex_begin(), mesh.vertex_end());
			auto u_lookup = GV::make_index_lookup<float>([&](uint64_t idx) { return (float)u_vals[idx]; }, "u");
			auto err_lookup = GV::make_index_lookup<float>([&](uint64_t idx) {
				Vert_t vtx = mesh_handler.mesh.vertex(idx);
				auto pt = mesh_handler.mesh.geo_coord(vtx);
				return (float)(u_vals[idx] - u_exact(pt[0],pt[1],pt[2]));
			}, "err");

			mesh.append_point_data_field_binary(filename, "point_data", sd_lookup, phi_lookup, u_lookup, err_lookup);
		}
	}


	/// Make final summary log (csv format)
	std::cout << "\nSummary:";

	std::cout << "\nn_dofs";
	for (auto val : n_dofs) { std::cout << ", " << val; }

	std::cout << "\nh_min";
	for (auto val : h_min) { std::cout << ", " << val; }

	std::cout << "\neps";
	for (auto val : eps_vals) { std::cout << ", " << val; }

	std::cout << "\nh_min";
	for (auto val : h_min) { std::cout << ", " << val; }

	std::cout << "\nl2_err";
	for (auto val : l2_err) { std::cout << ", " << std::sqrt(val); }

	std::cout << "\nh1_err";
	for (auto val : h1_err) { std::cout << ", " << std::sqrt(val); }

	std::cout << std::endl;
}





int main(int argc, char* argv[]) {
	auto cfg = parse_args(argc, argv);

	solve_uniform_refine(cfg);

	return 0;
}