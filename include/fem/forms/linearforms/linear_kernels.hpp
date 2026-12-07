#pragma once

#include "gutil.hpp"

#include "fem/forms/util.hpp"
#include "fem/forms/base_k_linear_kernel.hpp"
#include "fem/forms/weights.hpp"

#include <concepts>
#include <type_traits>

namespace GV {


	///////////////////////////////////////////////////////////////////
	/// A concept for linear kernels
	///////////////////////////////////////////////////////////////////
	template<typename Kernel>
	concept IsLinearKernel = IsKLinearKernel<Kernel> && (Kernel::K==1);


	///////////////////////////////////////////////////////////////////
	/// A few standard linear kernels
	///////////////////////////////////////////////////////////////////
	using ZeroLinearKernel = ZeroKernel<1>;
	static_assert(IsLinearKernel<ZeroLinearKernel>);

	template<IsKernelWeight Weight=void>
	using UnitLinearKernel = UnitKernel<1,Weight>;
	static_assert(IsLinearKernel<UnitLinearKernel<void>>);


	///////////////////////////////////////////////////////////////////
	/// The L2 linear kernel (L2-dual pairing between a scalar field and a given weight)
	/// For the problem -laplace(u) = f(x), the linear rhs should be L(v)=int_D(v*f)
	/// so the weight shoudld be a method to evaluate the function f at each quadrature point.
	/// The quadrature rule will supply the geometric coordinates of x for easier evaluation.
	/// Use GV::FunctionWeight<fun> where fun is a lambda to do the final evaluations.
	/// 	L(v) = int_D(v*wt)
	///////////////////////////////////////////////////////////////////
	template<IsKernelWeight Weight=void>
	struct L2LinearKernel : public KLinearKernel<1,Weight,0,L2LinearKernel<Weight>> {
		using BASE = KLinearKernel<1,Weight,0,L2LinearKernel<Weight>>;
		template<typename QR>
		using ValueArgType = BASE::template ValueArgType<QR>;
		template<typename QR>
		using GradArgType = BASE::template GradArgType<QR>;
		template<typename QR>
		using WeightArgType = BASE::template WeightArgType<QR>;
		template<typename QR>
		using ValueArg = typename BASE::template ValueArg<QR>;
		template<typename QR>
		using GradArg = typename BASE::template GradArg<QR>;
		template<typename QR>
		using WeightArg = typename BASE::template WeightArg<QR>;
		using WeightType = Weight;
		
		using BASE::BASE;

		static constexpr std::array<bool,1> NEED_VALS{true};
		static constexpr std::array<bool,1> NEED_GRAD{false};
		static constexpr bool IMPL_NEEDS_GEO_POINTS = false;
		
		template<typename QuadRule>
		[[nodiscard]] static typename QuadRule::Scalar_t CachedEvalImpl(ValueArg<QuadRule> vals,	
				GradArg<QuadRule>, WeightArg<QuadRule> wt_ptr, const QuadRule& qr) noexcept {
			//sanity check
			GUTIL_ASSERT(BASE::IsValArgValid(vals));
			if constexpr (BASE::NEEDS_WEIGHT) {GUTIL_ASSERT(wt_ptr);}

			//types and compile constants
			using Scalar_t = typename QuadRule::Scalar_t;
			static constexpr size_t N = QuadRule::TOTAL_QUAD_POINTS;
			static constexpr auto qw = QuadRule::quad_w();

			const auto& v_vals = *(vals[0]); //convert pointer to reference

			Scalar_t val{0};
			GUTIL_SIMD(reduction(+:val))
			for (size_t i=0; i<N; ++i) {
				if constexpr (BASE::NEEDS_WEIGHT) {
					val += v_vals[i] * (*wt_ptr)[i] * qw[i];
				}
				else {
					val += v_vals[i] * qw[i];
				}
			}
			return val * qr.jac_det();
		}
	};
	static_assert(IsLinearKernel<L2LinearKernel<void>>);



	///////////////////////////////////////////////////////////////////
	/// Pseudo linear forms
	///////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////
	///////////////////////////////////////////////////////////////////
	/// Not a linear form, but can be evaluated as such.
	///
	/// Compute the value E_L2(v) = int_D( |v-f|^2 * wt) given a function f
	/////////////////////////////////////////////////////////////////// 
	template<auto f, IsKernelWeight Weight=void>
	struct L2ExactErrorKernel : public KLinearKernel<1,Weight,0,L2ExactErrorKernel<f,Weight>> {
		using BASE = KLinearKernel<1,Weight,0,L2ExactErrorKernel<f,Weight>>;
		template<typename QR>
		using ValueArgType = BASE::template ValueArgType<QR>;
		template<typename QR>
		using GradArgType = BASE::template GradArgType<QR>;
		template<typename QR>
		using WeightArgType = BASE::template WeightArgType<QR>;
		template<typename QR>
		using ValueArg = typename BASE::template ValueArg<QR>;
		template<typename QR>
		using GradArg = typename BASE::template GradArg<QR>;
		template<typename QR>
		using WeightArg = typename BASE::template WeightArg<QR>;
		using WeightType = Weight;
		
		using BASE::BASE;

		static constexpr std::array<bool,1> NEED_VALS{true};
		static constexpr std::array<bool,1> NEED_GRAD{false};
		static constexpr bool IMPL_NEEDS_GEO_POINTS = true;
		
		template<typename QuadRule>
		[[nodiscard]] static typename QuadRule::Scalar_t CachedEvalImpl(ValueArg<QuadRule> vals,	
				GradArg<QuadRule>, WeightArg<QuadRule> wt_ptr, const QuadRule& qr) noexcept {
			//sanity check
			GUTIL_ASSERT(BASE::IsValArgValid(vals));
			if constexpr (BASE::NEEDS_WEIGHT) {GUTIL_ASSERT(wt_ptr);}

			//types and compile constants
			using Scalar_t = typename QuadRule::Scalar_t;
			static constexpr size_t N = QuadRule::TOTAL_QUAD_POINTS;
			static constexpr auto qw = QuadRule::quad_w();

			const auto& v_vals = *(vals[0]); //convert pointer to reference
			const auto x = qr.geo_x();
			const auto y = qr.geo_y();
			const auto z = qr.geo_z();

			Scalar_t val{0};
			GUTIL_SIMD(reduction(+:val))
			for (size_t i=0; i<N; ++i) {
				Scalar_t delta = v_vals[i] - f(x[i], y[i], z[i]);
				if constexpr (BASE::NEEDS_WEIGHT) {
					val += delta*delta * (*wt_ptr)[i] * qw[i];
				}
				else {
					val += delta*delta * qw[i];
				}
			}
			return val * qr.jac_det();
		}
	};
	static_assert(IsLinearKernel<L2ExactErrorKernel<[](float,float,float){return 0.f;}, void>>);


	


	///////////////////////////////////////////////////////////////////
	/// Not a linear form, but can be evaluated as such.
	///
	/// Compute the value E_h1(v) = int_D( |grad(v)-grad(f)|^2 * wt) given a function f
	/////////////////////////////////////////////////////////////////// 
	template<auto fx, auto fy, auto fz, IsKernelWeight Weight=void>
	struct H1ExactErrorKernel : public KLinearKernel<1,Weight,0,H1ExactErrorKernel<fx,fy,fz,Weight>> {
		using BASE = KLinearKernel<1,Weight,0,H1ExactErrorKernel<fx,fy,fz,Weight>>;
		template<typename QR>
		using ValueArgType = BASE::template ValueArgType<QR>;
		template<typename QR>
		using GradArgType = BASE::template GradArgType<QR>;
		template<typename QR>
		using WeightArgType = BASE::template WeightArgType<QR>;
		template<typename QR>
		using ValueArg = typename BASE::template ValueArg<QR>;
		template<typename QR>
		using GradArg = typename BASE::template GradArg<QR>;
		template<typename QR>
		using WeightArg = typename BASE::template WeightArg<QR>;
		using WeightType = Weight;
		
		using BASE::BASE;

		static constexpr std::array<bool,1> NEED_VALS{false};
		static constexpr std::array<bool,1> NEED_GRAD{true};
		static constexpr bool IMPL_NEEDS_GEO_POINTS = true;
		
		template<typename QuadRule>
		[[nodiscard]] static typename QuadRule::Scalar_t CachedEvalImpl(ValueArg<QuadRule>,	
				GradArg<QuadRule> grad, WeightArg<QuadRule> wt_ptr, const QuadRule& qr) noexcept {
			//sanity check
			GUTIL_ASSERT(BASE::IsGradArgValid(grad));
			if constexpr (BASE::NEEDS_WEIGHT) {GUTIL_ASSERT(wt_ptr);}

			//types and compile constants
			using Scalar_t = typename QuadRule::Scalar_t;
			static constexpr size_t N = QuadRule::TOTAL_QUAD_POINTS;
			static constexpr auto qw = QuadRule::quad_w();

			//NOTE: to use this, the gradient values must be pre-computed and summed over all dofs on the current element
			//thus, the inverse jacobian must have already been applied and we have the final gradient field on the current element
			const auto& v_grad = *(grad[0]); //convert pointer to reference
			const auto x = qr.geo_x();
			const auto y = qr.geo_y();
			const auto z = qr.geo_z();

			Scalar_t val{0};
			GUTIL_SIMD(reduction(+:val))
			for (size_t i=0; i<N; ++i) {
				Scalar_t delta_x = v_grad[0][i] - fx(x[i], y[i], z[i]);
				Scalar_t delta_y = v_grad[1][i] - fy(x[i], y[i], z[i]);
				Scalar_t delta_z = v_grad[2][i] - fz(x[i], y[i], z[i]);

				if constexpr (BASE::NEEDS_WEIGHT) {
					val += (delta_x*delta_x + delta_y*delta_y + delta_z*delta_z) * (*wt_ptr)[i] * qw[i];
				}
				else {
					val += (delta_x*delta_x + delta_y*delta_y + delta_z*delta_z) * qw[i];
				}
			}
			return val * qr.jac_det();
		}
	};
	static_assert(IsLinearKernel<H1ExactErrorKernel<[](float,float,float){return 0.f;},[](float,float,float){return 0.f;},[](float,float,float){return 0.f;}, void>>);
}