#pragma once
// The shape of a Pivot-Ring database.
//
// The database is polys() polynomials of n entries each; one polynomial is
// one record, which is what a query returns. The polynomials form a matrix of
// `rest` rows and `first_dim` columns: polynomial k sits at row k / first_dim
// and column k % first_dim.
//
//   first dimension  selects the column: it leaves one ciphertext per row
//   fold             selects the row with fold_levels() selector bits
#include "ring_params.h"
#include <bit>
#include <cstddef>
#include <stdexcept>

struct RingShape {
  size_t first_dim = 0;  // columns: the length of the one-hot vector
  size_t rest = 0;       // rows: ciphertexts after the first dimension

  size_t polys() const { return first_dim * rest; }
  size_t fold_levels() const { return rest <= 1 ? 0 : std::bit_width(rest - 1); }
  // Expansion leaves one query uses: the one-hot vector, then fold.ell leaves
  // for each fold level.
  size_t leaves() const { return first_dim + fold_levels() * ring_params::fold.ell; }
  size_t roots() const {
    const size_t per_root = size_t{1} << ring_params::tree_height;
    return (leaves() + per_root - 1) / per_root;
  }

  // The shape for at least `target_polys` polynomials. It takes the fewest
  // fold levels whose selectors still leave a first dimension wide enough,
  // and the first dimension is a multiple of 16 (the kernel's vector width).
  static RingShape plan(size_t target_polys) {
    const size_t capacity = ring_params::leaf_capacity, ell = ring_params::fold.ell;
    for (size_t levels = 0; levels * ell < capacity; ++levels) {
      const size_t first = (capacity - levels * ell) & ~size_t{15};
      if (first == 0) break;
      if ((first << levels) < target_polys) continue;
      RingShape s;
      s.first_dim = first;
      s.rest = (target_polys + first - 1) / first;
      return s;
    }
    throw std::invalid_argument("RingShape::plan: the database does not fit the leaf capacity");
  }
};
