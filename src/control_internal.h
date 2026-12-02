#pragma once

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "stem/control.h"

namespace stem::control::detail {

using keel::ArenaTemp;
using keel::ErrorCode;
using keel::i32;

[[nodiscard]] inline bool is_finite_scalar(f64 v) noexcept { return keel::is_finite(v); }
[[nodiscard]] inline bool is_finite_scalar(c64 v) noexcept {
    return keel::is_finite(v.real()) && keel::is_finite(v.imag());
}

template <typename T>
[[nodiscard]] inline bool all_finite(ArrayRef<T> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite_scalar(v[i])) return false;
    }
    return true;
}

template <typename T>
[[nodiscard]] inline bool all_finite_mat(MatRef<T> m) noexcept {
    const usize n = m.size();
    const T* p = m.data();
    for (usize i = 0; i < n; ++i) {
        if (!is_finite_scalar(p[i])) return false;
    }
    return true;
}

/// Validates MIMO state-space matrix dimensions `(A: n x n, B: n x m, C: p x n, D: p x m)`,
/// handling `n == 0`, `m == 0`, or `p == 0` where empty 2D `MatRef`s have `0 x 0` extents.
[[nodiscard]] inline bool resolve_ss_dims(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    usize& n_out,
    usize& m_out,
    usize& p_out,
    bool allow_empty_d = false
) noexcept {
    if (a.rows() != a.cols()) return false;
    const usize n = a.rows();
    usize m = 0;
    usize p = 0;
    if (n > 0) {
        if (!b.empty()) {
            if (b.rows() != n) return false;
            m = b.cols();
        } else if (!d.empty()) {
            m = d.cols();
        }
        if (!c.empty()) {
            if (c.cols() != n) return false;
            p = c.rows();
        } else if (!d.empty()) {
            p = d.rows();
        }
        if (m > 0 && b.empty()) return false;
        if (p > 0 && c.empty()) return false;
    } else {
        if (!b.empty() || !c.empty()) return false;
        p = d.rows();
        m = d.cols();
    }
    if (p > 0 && m > 0) {
        if (d.empty()) {
            if (!allow_empty_d) return false;
        } else if (d.rows() != p || d.cols() != m) {
            return false;
        }
    } else if (!d.empty()) {
        return false;
    }
    n_out = n;
    m_out = m;
    p_out = p;
    return true;
}

/// Overwrites `a` (`n x n`) with its LU factors and `b` (`n x nrhs`) with `X = A^{-1} * B`,
/// rejecting singular or severely ill-conditioned (`rcond <= 1e-15`) matrices via `keel::linalg`.
template <typename T>
[[nodiscard]] inline Error solve_square_in_place(
    MutMatRef<T> a,
    MutMatRef<T> b,
    Allocator* alloc = nullptr
) {
    if (a.rows() != a.cols()) return Error{ErrorCode::InvalidArgument};
    const usize n = a.rows();
    if (n == 0) return Error::ok();
    if (!b.empty() && b.rows() != n) return Error{ErrorCode::InvalidArgument};
    if (!all_finite_mat(a.as_ref())) return Error{ErrorCode::Singular};

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const Result<f64> anorm_res =
        keel::linalg::matrix_norm(a.as_ref(), keel::linalg::MatrixNorm::One, sa);
    if (!anorm_res.is_ok() || !keel::is_finite(anorm_res.value()) || anorm_res.value() == 0.0) {
        return Error{ErrorCode::Singular};
    }
    const f64 anorm = anorm_res.value();

    Array<i32> piv(n, 0, sa);
    Error err = keel::linalg::lu_factor(a, piv.as_mut_ref());
    if (!err.is_ok()) return Error{ErrorCode::Singular};

    Result<f64> rc = keel::linalg::lu_rcond(a.as_ref(), anorm, keel::linalg::MatrixNorm::One, sa);
    if (!rc.is_ok() || !keel::is_finite(rc.value()) || rc.value() <= 1e-15) {
        return Error{ErrorCode::Singular};
    }

    if (!b.empty()) {
        err = keel::linalg::lu_solve(a.as_ref(), piv.as_ref(), b);
        if (!err.is_ok()) return Error{ErrorCode::Singular};
        if (!all_finite_mat(b.as_ref())) return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

[[nodiscard]] inline Error invert_square(
    MatRef<f64> a,
    MutMatRef<f64> out,
    Allocator* alloc = nullptr
) {
    const usize n = a.rows();
    if (a.cols() != n || out.rows() != n || out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> lu = Array<f64>::from(ArrayRef<f64>(a.data(), n * n), sa);
    for (usize i = 0; i < n * n; ++i) out.data()[i] = 0.0;
    for (usize i = 0; i < n; ++i) out(i, i) = 1.0;
    return solve_square_in_place(MutMatRef<f64>(lu.as_mut_ref(), n, n), out, sa);
}

} // namespace stem::control::detail
