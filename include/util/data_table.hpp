#pragma once

#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace GV {

	/////////////////////////////////////////////////////////////////////
	/// An ordered set of (name -> stringified value) pairs. This is the
	/// shared substrate for everything below: a row fragment, a whole row,
	/// and a table's sticky values are all just NamedValues with different
	/// merge semantics layered on top.
	///
	/// Knows nothing about rows, files, prefixes, or ordering beyond
	/// first-set order.
	/////////////////////////////////////////////////////////////////////
	class NamedValues {
	public:
		template<typename T>
		NamedValues& set(const std::string& col, const T& value) {
			std::ostringstream os;
			os << std::setprecision(12) << value;
			assign(col, Sanitize(os.str()));
			return *this;
		}

		/// assign an already-stringified value (no re-formatting)
		void assign(const std::string& col, std::string value) {
			if (!values_.count(col)) {order_.push_back(col);}
			values_[col] = std::move(value);
		}

		/// copy every entry of other into this, preserving other's order
		void merge(const NamedValues& other) {
			for (const auto& col : other.order()) {assign(col, other.get(col));}
		}

		/// register a column without a value -- it renders as "NA"
		void declare(const std::string& col) {
			if (!values_.count(col)) {assign(col, "NA");}
		}

		/// keep the schema, drop the data (for reuse across levels)
		void clear_values() noexcept {
			for (auto& [name, val] : values_) {val = "NA";}
		}

		[[nodiscard]] bool empty() const noexcept {return order_.empty();}
		[[nodiscard]] bool has(const std::string& col) const noexcept {return values_.count(col)>0;}
		[[nodiscard]] const std::vector<std::string>& order() const noexcept {return order_;}

		[[nodiscard]] const std::string& get(const std::string& col) const noexcept {
			static const std::string na{"NA"};
			auto it = values_.find(col);
			return (it==values_.end()) ? na : it->second;
		}

		/// tabs and newlines would corrupt the tsv layout
		[[nodiscard]] static std::string Sanitize(std::string s) {
			std::replace(s.begin(), s.end(), '\t', ' ');
			std::replace(s.begin(), s.end(), '\n', ' ');
			std::replace(s.begin(), s.end(), '\r', ' ');
			return s;
		}

	private:
		std::map<std::string,std::string> values_;
		std::vector<std::string>          order_;
	};


	/////////////////////////////////////////////////////////////////////
	/// A named group of columns within a row. Column names are emitted as
	/// "<section>.<name>" so sections stay visually grouped and two
	/// subsystems can both have e.g. "n_dofs" without colliding.
	///
	/// Build a section anywhere (the solver can fill its own), then attach
	/// it to a row. Sections are appended horizontally in attach order.
	/// An empty section name disables the prefix.
	/////////////////////////////////////////////////////////////////////
	class DataSection {
	public:
		explicit DataSection(std::string name = "") : name_{std::move(name)} {}

		template<typename T>
		DataSection& set(const std::string& col, const T& value) {
			values_.set(qualify(col), value);
			return *this;
		}

		/// Declare the columns this section always emits, in order. Any that
		/// are never set render as "NA". This keeps a section's schema stable
		/// across runs even when a quantity is unavailable -- e.g. a direct
		/// solve has no iteration count, but the column should still exist so
		/// that output from different solvers concatenates cleanly.
		DataSection& declare(std::initializer_list<std::string> cols) {
			for (const auto& c : cols) {values_.declare(qualify(c));}
			return *this;
		}

		void clear_values() noexcept {values_.clear_values();}

		[[nodiscard]] const std::string&  name()   const noexcept {return name_;}
		[[nodiscard]] const NamedValues&  values() const noexcept {return values_;}

		[[nodiscard]] std::string qualify(const std::string& col) const {
			return name_.empty() ? col : name_ + '.' + col;
		}

	private:
		std::string name_;
		NamedValues values_;
	};


	/////////////////////////////////////////////////////////////////////
	/// One row, assembled from sections appended horizontally.
	/////////////////////////////////////////////////////////////////////
	class DataRow {
	public:
		DataRow() = default;

		/// convenience: DataRow{mesh, dof, solver, err}
		template<typename... Sections> requires (std::same_as<std::remove_cvref_t<Sections>,DataSection> && ...)
		explicit DataRow(const Sections&... sections) {(attach(sections), ...);}

		DataRow& attach(const DataSection& s) {
			values_.merge(s.values());
			return *this;
		}

		/// one-off values that do not warrant a section
		template<typename T>
		DataRow& set(const std::string& col, const T& value) {
			values_.set(col, value);
			return *this;
		}

		[[nodiscard]] const NamedValues& values() const noexcept {return values_;}
		[[nodiscard]] const std::string& get(const std::string& col) const noexcept {return values_.get(col);}
		[[nodiscard]] const std::vector<std::string>& order() const noexcept {return values_.order();}

	private:
		NamedValues values_;
	};


	/////////////////////////////////////////////////////////////////////
	/// A tiny append-only table of tab-separated, DATA-tagged rows.
	///
	/// Columns appear as they are first used; rows pushed before a column
	/// existed render "NA" for it. Sticky values are merged into every row
	/// -- use them for study identity (problem, handler, eps_scale, git
	/// hash, ...) so that every row is self-describing and files from many
	/// runs can simply be concatenated.
	///
	/// Analysis (rates, plots) is deliberately left to python/excel/matlab;
	/// this only emits the raw table.
	///
	/// The file is rewritten in full on each push, so an interrupted run
	/// still leaves a complete, well-formed table on disk.
	/////////////////////////////////////////////////////////////////////
	class DataTable {
	public:
		explicit DataTable(std::string filename = "", bool echo_stdout = true)
			: filename_{std::move(filename)}, echo_{echo_stdout} {}

		/// study-identity columns, merged into every subsequent row
		DataTable& sticky(const DataSection& s) {
			sticky_.merge(s.values());
			return *this;
		}

		template<typename T>
		DataTable& sticky(const std::string& col, const T& value) {
			sticky_.set(col, value);
			return *this;
		}

		void push(const DataRow& row) {
			NamedValues merged;
			merged.merge(sticky_);        //sticky first, so identity columns land left
			merged.merge(row.values());   //row values win on a name collision

			for (const auto& c : merged.order()) {add_column(c);}
			rows_.push_back(std::move(merged));

			if (echo_) {
				//re-print the header whenever the schema grew, so stdout stays parseable
				if (echoed_cols_ != columns_.size()) {
					std::cout << header_line() << std::endl;
					echoed_cols_ = columns_.size();
				}
				std::cout << row_line(rows_.back()) << std::endl;
			}
			if (!filename_.empty()) {write_file();}
		}

		/// convenience: table.push(mesh, dof, solver, err)
		template<typename... Sections> requires (sizeof...(Sections)>0 &&
			(std::same_as<std::remove_cvref_t<Sections>,DataSection> && ...))
		void push(const Sections&... sections) {push(DataRow{sections...});}

		[[nodiscard]] const std::vector<std::string>& columns() const noexcept {return columns_;}
		[[nodiscard]] const std::vector<NamedValues>& rows()    const noexcept {return rows_;}

		void print(std::ostream& os) const {
			os << header_line() << '\n';
			for (const auto& r : rows_) {os << row_line(r) << '\n';}
			os << std::flush;
		}

	private:
		std::string              filename_;
		bool                     echo_{true};
		std::vector<std::string> columns_;
		NamedValues              sticky_;
		std::vector<NamedValues> rows_;
		size_t                   echoed_cols_{0};

		void add_column(const std::string& c) {
			if (std::find(columns_.begin(), columns_.end(), c) == columns_.end()) {columns_.push_back(c);}
		}

		[[nodiscard]] std::string header_line() const {
			std::string s = "";
			int i=0;
			for (const auto& c : columns_) {
				s+= i==0 ? c : '\t' + c;
				++i;
			}
			return s;
		}

		[[nodiscard]] std::string row_line(const NamedValues& r) const {
			std::string s = "";
			int i=0;
			for (const auto& c : columns_) {
				s+= i==0 ? r.get(c) : '\t' + r.get(c);
				++i;
			}
			return s;
		}

		void write_file() const {
			std::ofstream f(filename_, std::ios::trunc);
			if (!f) {GUTIL_ERROR("could not write data table: ", filename_); return;}
			print(f);
		}
	};
}