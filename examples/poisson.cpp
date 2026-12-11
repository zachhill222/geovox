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

#ifndef GV_GIT_HASH
	#define GV_GIT_HASH "unknown"   // -DGV_GIT_HASH=\"$(git rev-parse --short HEAD)\"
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
///
/// Results are written as DATA-tagged tsv rows (see GV::DataTable) so that
/// sweeps over eps_ratio/handler/etc. can simply be concatenated and
/// post-processed in python/excel/matlab.
///////////////////////////////////////////////////////////////////////////

using Scalar_t      = double;
using Point_t       = gutil::Point<3,Scalar_t>;
using Box_t         = gutil::Box<3,Scalar_t>;
constexpr size_t NQ = 2; //number of quadrature points per-axis (NQ^3 per element)

constexpr Scalar_t box_l{1.25};
constexpr Box_t domain{{-box_l,-box_l,-box_l},{box_l,box_l,box_l}};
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
#ifdef CHARMS_TH
	using DofHandler_t  = GV::CharmsHandlerTH<Mesh_t,DOF_t>;
	constexpr const char* HANDLER_NAME = "CharmsTH";
#else
	using DofHandler_t  = GV::CharmsHandlerQH<Mesh_t,DOF_t>;
	constexpr const char* HANDLER_NAME = "CharmsQH";
#endif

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
	std::string test_name             = "ddm_laplace_sphere";
	size_t      initial_depth         = 3;
	size_t      n_refine              = 3;
	Scalar_t    eps_ratio             = 1.5;
	bool        save_intermediate_vtk = 0;
	bool        save_final_vtk        = 0;

	bool is_valid() const {
		if (initial_depth + n_refine > 15) {return false;}
		if (eps_ratio<Scalar_t{0}) {return false;}
		return true;
	}

	std::string to_string() const {
		std::string str = "test_name=\t" + test_name + "\n";
		str += "initial_depth=\t" + std::to_string(initial_depth) + "\n";
		str += "n_refine=\t" + std::to_string(n_refine) + "\n";
		str += "eps_ratio=\t" + std::to_string(eps_ratio) + "\n";
		str += "save_intermediate_vtk=\t" + std::to_string(save_intermediate_vtk) + "\n";
		str += "save_final_vtk=\t" + std::to_string(save_final_vtk) + "\n";
		return str;
	}
};


TestConfig parse_args(int argc, char* argv[]) {
	TestConfig cfg;
	std::vector<std::string> args(argv, argv+argc);
	for (size_t i=0; i<args.size(); ++i) {
		if      (args[i] == "-name") { cfg.test_name     = args[++i]; }
		else if (args[i] == "-ID")   { cfg.initial_depth = atoi(args[++i].c_str()); }
		else if (args[i] == "-EPS")  { cfg.eps_ratio     = atof(args[++i].c_str()); }
		else if (args[i] == "-NR")   { cfg.n_refine      = atoi(args[++i].c_str()); }
		else if (args[i] == "-SALL") { cfg.save_intermediate_vtk = true; cfg.save_final_vtk = true;}
		else if (args[i] == "-S")    { cfg.save_final_vtk = true;}
	}
	return cfg;
}


///////////////////////////////////////////////////////////////////////////
/// Set up diffuse domain form weights
///////////////////////////////////////////////////////////////////////////
using ErrorWeight_t    = GV::AssemblyPhaseFieldWeight<SDFunction_t,true, -1>; //static tag to allow an independent value of epsilon
using InteriorWeight_t = GV::AssemblyPhaseFieldWeight<SDFunction_t,true,  0>;
using ExteriorWeight_t = GV::AssemblyPhaseFieldWeight<SDFunction_t,false, 0>;
using SourceWeight_t   = decltype(GV::FunctionWeight<f_source>{} * InteriorWeight_t{});
using BoundaryWeight_t = decltype(GV::FunctionWeight<g_boundary>{} * ExteriorWeight_t{});


///////////////////////////////////////////////////////////////////////////
/// Solution routines
///////////////////////////////////////////////////////////////////////////
void solve_uniform_refine(const TestConfig& cfg) {
	GUTIL_TIMER("Diffuse Domain Laplace: uniform_refine");

	/// Set up the results table. Study-identity columns are sticky, so every
	/// row is self-describing and output from different sweeps concatenates.
	GV::DataTable table(cfg.test_name + ".tsv");
	table.sticky(GV::DataSection("study")
		.set("test_name",     cfg.test_name)
		.set("problem",       "poisson")
		.set("handler",       HANDLER_NAME)
		.set("refine_method", "uniform")
		.set("phi_func",      "poly5")
		.set("period",        GV_TEST_DOMAIN_PERIOD)
		.set("nq",            NQ)
		.set("eps_ratio",     cfg.eps_ratio)
		.set("initial_depth", cfg.initial_depth)
		.set("sphere_r",      sphere_radius)
		.set("box_l",         box_l)
		.set("git_hash",      GV_GIT_HASH));

	/// Set up mesh and diffuse domain
	MeshHandler_t mesh_handler(domain, cfg.initial_depth + cfg.n_refine);
	SDFunction_t sdfunction(sphere_sdf, nullptr, nullptr); //only need the signed distance
	mesh_handler.set_sdfunction(&sdfunction);
	mesh_handler.mesh.set_depth(cfg.initial_depth);

	/// Set up the degrees of freedom and coefficients
	DofHandler_t d_handler(mesh_handler.mesh);
	d_handler.init_dofs();
	d_handler.max_depth_distance = 2;

	CoefHandler_t c_handler(d_handler);
	c_handler.init_coefs();

	/// Set up diffuse domain form weights
	/// NOTE: due to the way that the form is implemented, the sdfunction must be statically linked
	InteriorWeight_t::set_sdfunction(&sdfunction);
	ExteriorWeight_t::set_sdfunction(&sdfunction);

	SDFunction_t err_sdfunction(sphere_sdf, nullptr, nullptr);
	ErrorWeight_t::set_sdfunction(&err_sdfunction);
	err_sdfunction.set_eps(1E-6);

	/// Primary loop
	for (size_t level=0; level<=cfg.n_refine; ++level) {
		//prepare data sections for consistent file outputs
		GV::DataSection mesh_sec("mesh");
		mesh_sec.declare({"max_depth", "min_el_depth", "max_el_depth", "n_elements", "h_min", "eps"});

		GV::DataSection dof_sec("dof");
		dof_sec.declare({"n_dofs", "nnz", "sparsity_percent"});

		GV::DataSection solver_sec("solver");
		solver_sec.declare({"type","iters","est_err","converged"});

		GV::DataSection err_sec("err");
		err_sec.declare({"l2", "h1"});


		//uniform refine
		if (level > 0) {
			d_handler.refine(mesh_handler.mesh.element_begin(), mesh_handler.mesh.element_end());
			mesh_handler.mesh.process_refine();
			c_handler.prolong_coefs();
		}

		//set diffuse domain interface parameter
		const Scalar_t eps = cfg.eps_ratio * mesh_handler.min_element_size();
		sdfunction.set_eps(eps);
		const Scalar_t eps3_inv = Scalar_t{1} / (eps*eps*eps);

		GUTIL_TIMER("level: ", level, "/", cfg.n_refine);

		mesh_sec.set("min_el_depth", mesh_handler.mesh.min_el_depth())
				.set("max_el_depth", mesh_handler.mesh.max_el_depth())
				.set("n_elements",   mesh_handler.mesh.n_elements())
				.set("h_min",        mesh_handler.min_element_size())
		        .set("eps",          sdfunction.read_eps())
		        .set("max_depth",    (int)mesh_handler.mesh.max_depth);

		dof_sec.set("n_dofs", d_handler.n_dofs());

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
			dof_sec.set("nnz", A.nonZeros());
			dof_sec.set("sparsity_percent", 100.0* (double) A.nonZeros() / (double) (d_handler.n_dofs()*d_handler.n_dofs()));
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
				GUTIL_LOG("ERROR: matrix factorization failed at level ", level);
				solver_sec.set("type","cg").set("converged",0);
				table.push(mesh_sec, dof_sec, solver_sec);   //record the failure, then stop
				return;
			}
			x = solver.solve(b);
			solver_sec.set("type","cg")
			          .set("iters",     solver.iterations())
			          .set("est_err",   solver.error())
			          .set("converged", solver.info()==Eigen::Success ? 1 : 0);
			if (solver.info() != Eigen::Success) {
				GUTIL_LOG("WARNING: CG did not converge at level ", level);
			}
		}

		// Post-process: compute errors
		auto l2_err_form  = GV::MakeLinearForm<NQ,Scalar_t>(d_handler, GV::L2ExactErrorKernel<u_exact,ErrorWeight_t>{});
		auto h1_err_form  = GV::MakeLinearForm<NQ,Scalar_t>(d_handler, GV::H1ExactErrorKernel<u_grad_x,u_grad_y,u_grad_z,ErrorWeight_t>{});

		err_sec.set("l2", std::sqrt(l2_err_form.evaluate(c_handler.get_coefs(0))))
		       .set("h1", std::sqrt(h1_err_form.evaluate(c_handler.get_coefs(0))));

		table.push(mesh_sec, dof_sec, solver_sec, err_sec);

		// Post-process: save solution to .vtk file
		if ( (level<cfg.n_refine && cfg.save_intermediate_vtk) || (level==cfg.n_refine && cfg.save_final_vtk)) {
			std::string filename;
			if (cfg.save_intermediate_vtk) {
				filename =  cfg.test_name + "_level_" + std::to_string(level) + ".vtk";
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

	/// Configuration echo. The results themselves were streamed as DATA rows
	/// above and written to <test_name>.tsv.
	std::cout << "\n===== Configuration =====\n" << cfg.to_string()
	          << "rows written to " << cfg.test_name << ".tsv\n";
}


int main(int argc, char* argv[]) {
	auto cfg = parse_args(argc, argv);
	if (not cfg.is_valid()) {
		std::cerr << "invalid argument\n";
		return 1;
	}

	solve_uniform_refine(cfg);

	gutil::print_all_profiles();
	return 0;
}