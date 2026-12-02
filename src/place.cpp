#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::control {

namespace {

template <typename T>
Error acker_from_poly_impl(
    MatRef<T> a,
    ArrayRef<T> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<T> k_out,
    Allocator* alloc
) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (b.size() < n || char_poly_coeffs.size() < n + 1 || k_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::all_finite_mat(a) || !detail::all_finite(b.slice(0, n)) ||
        !detail::all_finite(char_poly_coeffs.slice(0, n + 1))) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    // Horner evaluation of phi(A) = c[0]*A^n + ... + c[n]*I
    Array<T> phi(n * n, T{0}, sa);
    Array<T> tmp(n * n, T{0}, sa);
    for (usize i = 0; i < n; ++i) phi[i * n + i] = T(char_poly_coeffs[0]);
    for (usize k = 1; k <= n; ++k) {
        const Error err = keel::linalg::matmul(
            MatRef<T>(phi.as_ref(), n, n), a, MutMatRef<T>(tmp.as_mut_ref(), n, n)
        );
        if (!err.is_ok()) return err;
        for (usize i = 0; i < n; ++i) tmp[i * n + i] += T(char_poly_coeffs[k]);
        keel::swap(phi, tmp);
    }

    Array<T> co(n * n, T{0}, sa);
    const Error ct_err =
        ctrb(a, MatRef<T>(b.slice(0, n), n, 1), MutMatRef<T>(co.as_mut_ref(), n, n), sa);
    if (!ct_err.is_ok()) return ct_err;

    Array<T> co_t(n * n, T{0}, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            co_t[j * n + i] = co[i * n + j];
        }
    }

    Array<T> e_n(n, T{0}, sa);
    e_n[n - 1] = T{1};
    const Error slv_err = detail::solve_square_in_place(
        MutMatRef<T>(co_t.as_mut_ref(), n, n),
        MutMatRef<T>(e_n.as_mut_ref(), n, 1),
        sa
    );
    if (!slv_err.is_ok()) return slv_err;

    for (usize k = 0; k < n; ++k) {
        T s{0};
        for (usize j = 0; j < n; ++j) {
            s += e_n[j] * phi[k * n + j];
        }
        k_out[k] = s;
    }
    return Error::ok();
}

} // namespace

Error acker_from_poly(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<f64> k_out,
    Allocator* alloc
) {
    return acker_from_poly_impl(a, b, char_poly_coeffs, k_out, alloc);
}

Error acker_from_poly(
    MatRef<c64> a,
    ArrayRef<c64> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<c64> k_out,
    Allocator* alloc
) {
    return acker_from_poly_impl(a, b, char_poly_coeffs, k_out, alloc);
}

Error acker(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<c64> poles,
    MutArrayRef<f64> k_out,
    Allocator* alloc
) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (poles.size() < n || !detail::all_finite(poles.slice(0, n))) {
        return Error{ErrorCode::InvalidArgument};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<c64> cp(n + 1, c64(0.0, 0.0), sa);
    cp[0] = c64(1.0, 0.0);
    for (usize k = 0; k < n; ++k) {
        const c64 p = poles[k];
        for (usize j = k + 1; j >= 1; --j) {
            cp[j] = cp[j] - p * cp[j - 1];
        }
    }
    f64 max_re = 1.0;
    for (usize i = 0; i <= n; ++i) {
        max_re = keel::max(max_re, keel::abs(cp[i].real()));
    }
    Array<f64> cr(n + 1, 0.0, sa);
    for (usize i = 0; i <= n; ++i) {
        if (keel::abs(cp[i].imag()) > 1e-8 * max_re) {
            return Error{ErrorCode::InvalidArgument};
        }
        cr[i] = cp[i].real();
    }
    return acker_from_poly(a, b, cr.as_ref(), k_out, sa);
}

} // namespace stem::control
