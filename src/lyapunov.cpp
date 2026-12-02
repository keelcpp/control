#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::control {

namespace {

inline f64 conj_if_complex(f64 v) noexcept { return v; }
inline c64 conj_if_complex(c64 v) noexcept { return keel::conj(v); }

template <typename T>
Error lyap_impl(MatRef<T> a, MatRef<T> q, MutMatRef<T> x, Allocator* alloc) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (q.rows() != n || q.cols() != n || x.rows() != n || x.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    const usize n2 = n * n;
    if (n2 > Limits<usize>::kMax / n2) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(q)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> m(n2 * n2, T{0}, sa);
    for (usize p = 0; p < n; ++p) {
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) {
                const usize row = i + n * p;
                const usize col = j + n * p;
                m[col * n2 + row] += a(i, j);
            }
        }
    }
    for (usize p = 0; p < n; ++p) {
        for (usize q_idx = 0; q_idx < n; ++q_idx) {
            for (usize i = 0; i < n; ++i) {
                const usize row = i + n * p;
                const usize col = i + n * q_idx;
                m[col * n2 + row] += conj_if_complex(a(p, q_idx));
            }
        }
    }

    Array<T> rhs(n2, T{0}, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            rhs[i + n * j] = -q(i, j);
        }
    }

    const Error err = detail::solve_square_in_place(
        MutMatRef<T>(m.as_mut_ref(), n2, n2),
        MutMatRef<T>(rhs.as_mut_ref(), n2, 1),
        sa
    );
    if (!err.is_ok()) return err;

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            x(i, j) = rhs[i + n * j];
        }
    }
    return Error::ok();
}

template <typename T>
Error dlyap_impl(MatRef<T> a, MatRef<T> q, MutMatRef<T> x, Allocator* alloc) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (q.rows() != n || q.cols() != n || x.rows() != n || x.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    const usize n2 = n * n;
    if (n2 > Limits<usize>::kMax / n2) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(q)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> m(n2 * n2, T{0}, sa);
    for (usize p = 0; p < n; ++p) {
        for (usize q_idx = 0; q_idx < n; ++q_idx) {
            for (usize i = 0; i < n; ++i) {
                for (usize j = 0; j < n; ++j) {
                    const usize row = i + n * p;
                    const usize col = j + n * q_idx;
                    m[col * n2 + row] += conj_if_complex(a(p, q_idx)) * a(i, j);
                }
            }
        }
    }
    for (usize k = 0; k < n2; ++k) {
        m[k * n2 + k] -= T{1};
    }

    Array<T> rhs(n2, T{0}, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            rhs[i + n * j] = -q(i, j);
        }
    }

    const Error err = detail::solve_square_in_place(
        MutMatRef<T>(m.as_mut_ref(), n2, n2),
        MutMatRef<T>(rhs.as_mut_ref(), n2, 1),
        sa
    );
    if (!err.is_ok()) return err;

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            x(i, j) = rhs[i + n * j];
        }
    }
    return Error::ok();
}

} // namespace

Error lyap(MatRef<f64> a, MatRef<f64> q, MutMatRef<f64> x, Allocator* alloc) {
    return lyap_impl(a, q, x, alloc);
}

Error lyap(MatRef<c64> a, MatRef<c64> q, MutMatRef<c64> x, Allocator* alloc) {
    return lyap_impl(a, q, x, alloc);
}

Error dlyap(MatRef<f64> a, MatRef<f64> q, MutMatRef<f64> x, Allocator* alloc) {
    return dlyap_impl(a, q, x, alloc);
}

Error dlyap(MatRef<c64> a, MatRef<c64> q, MutMatRef<c64> x, Allocator* alloc) {
    return dlyap_impl(a, q, x, alloc);
}

} // namespace stem::control
