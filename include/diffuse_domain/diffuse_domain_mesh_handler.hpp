#pragma once

#include "gutil.hpp"

#include "mesh/mesh.hpp"

#include <cstdint>
#include <string>


namespace GV {


	//////////////////////////////////////////////////////////////////
	/// A class to coordinate an assembly of particles with an unstructured
	/// voxel mesh.
	//////////////////////////////////////////////////////////////////
	template<typename SDFunctionType>
	struct DiffuseDomainMeshHandler {
		
		
		//////////////////////////////////////////////////////////////
		/// Aliases and constants
		//////////////////////////////////////////////////////////////
		using SDFunction_t 	= SDFunctionType;
		using Scalar_t 		= typename SDFunctionType::Scalar_t;
		using Point_t       = gutil::Point<3,Scalar_t>;
		using Box_t		  	= gutil::Box<3,Scalar_t>;

		using Mesh_t		= UnstructuredVoxelMesh<Scalar_t>;
		static_assert(std::same_as<Box_t, typename Mesh_t::Box_t>);
		static_assert(std::same_as<Point_t, typename Mesh_t::GeoPoint_t>);


		///////////////////////////////////////////////////////////////
		/// Own the mesh, point to sdfunction
		///////////////////////////////////////////////////////////////
		Mesh_t mesh;
		const SDFunction_t* sdfunction{nullptr};

		constexpr void set_sdfunction(const SDFunction_t* ptr) noexcept {sdfunction=ptr;}


		///////////////////////////////////////////////////////////////
		/// Construcors
		///////////////////////////////////////////////////////////////
		DiffuseDomainMeshHandler() = delete;
		DiffuseDomainMeshHandler(const Box_t& domain, uint8_t max_depth, const SDFunction_t* ptr=nullptr) : mesh(domain, max_depth), sdfunction{ptr} {}
		DiffuseDomainMeshHandler(DiffuseDomainMeshHandler&&) = default;
		DiffuseDomainMeshHandler(const DiffuseDomainMeshHandler&) = delete;
		DiffuseDomainMeshHandler& operator=(DiffuseDomainMeshHandler&&) = delete;
		DiffuseDomainMeshHandler& operator=(const DiffuseDomainMeshHandler&) = delete;


		///////////////////////////////////////////////////////////////
		/// Get the finest element size in the mesh to use with the heaviside/dirac function
		///////////////////////////////////////////////////////////////
		[[nodiscard]] Scalar_t min_element_size() const noexcept {
			GUTIL_ASSERT(mesh.is_depth_sorted());
			for (int dd=(int)mesh.max_depth; dd>=0; --dd) {
				if (mesh.get_depth(dd).size()>0) {
					Scalar_t scale = gutil::ldexp(Scalar_t{1},-dd);
					return scale * mesh.diag.norminfty();
				}
			}

			GUTIL_ERROR("No elements found");
			return -1;
		}


		///TODO: implement geometry mesh refinement/element selection
	};
}



