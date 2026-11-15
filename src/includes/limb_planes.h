#pragma once
// Residue planes: a set of R rows of n values mod q = q1*q2 (NTT form), stored
// as two planes of 32-bit residues, mod q1 and mod q2, in a transposed tile
// layout: plane[k][(j/8)*R*8 + r*8 + j%8]. For each tile of 8 slots all R rows
// are contiguous, so the multiply-accumulate keeps an 8-lane accumulator in
// registers while it streams its operands. PivotPack and InspiRING store their
// tables this way.
#include "pir.h"
#include <cstdint>
#include <vector>

// Write rows_here contiguous n-blocks of v (values in [0, q)) into the planes
// `out`, as rows r0, r0+1, ... of R rows in all. Allocates `out` on first use.
// `slot_at`, when given, is a permutation of the slots: plane position p holds
// the value of slot slot_at[p] (PivotPack passes the log order). The planes
// are written in position order either way, so the writes stay sequential.
void scatter_limbs(std::vector<uint32_t> out[2], const uint64_t *v, size_t rows_here, size_t r0,
                   size_t R, const CompositeRnsTables &crt, const uint32_t *slot_at = nullptr);

// sum[j] = sum_r tabs[r][j] * yb[r][j] mod q over R rows, per residue with
// delayed reduction, then one CRT composition per slot. Overwrites `sum`.
// Both operands are planes (InspiRING).
void macc_limb_planes(std::vector<uint64_t> &sum, const std::vector<uint32_t> tabs[2],
                      const std::vector<uint32_t> yb[2], size_t R, const CompositeRnsTables &crt);

// The same sum where the second operand of every row is a rotation of a key
// row (PivotPack). `tabs` is in log order (poly::NttLogOrder). At the tile of
// position (c, t), row r reads the 8 consecutive residues kbx[k][yoff[c][r] + t
// .. + 7]: kbx holds every key row twice in a row per coset, so a rotated
// read never wraps, and it is small enough to stay in cache. Only the tables
// are streamed from memory. `sum` comes out in NTT slot order (slot_at maps a
// position to its slot).
void macc_limb_planes_rotated(std::vector<uint64_t> &sum, const std::vector<uint32_t> tabs[2],
                              const std::vector<uint32_t> kbx[2],
                              const std::vector<uint32_t> yoff[2], size_t R,
                              const CompositeRnsTables &crt, const uint32_t *slot_at);
