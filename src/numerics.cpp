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
Error ctrb_impl(MatRef<T> a, MatRef<T> b, MutMatRef<T> out, Allocator* alloc) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (n == 0 || b.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (b.rows() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize m = b.cols();
    if (n > Limits<usize>::kMax / m) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize total_cols = n * m;
    if (out.rows() != n || out.cols() != total_cols) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> cur = Array<T>::from(ArrayRef<T>(b.data(), n * m), sa);
    Array<T> nxt(n * m, T{0}, sa);

    for (usize k = 0; k < n; ++k) {
        const usize col_off = k * m;
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < n; ++i) {
                out(i, col_off + j) = cur[j * n + i];
            }
        }
        if (k + 1 < n) {
            const Error err = keel::linalg::matmul(
                a, MatRef<T>(cur.as_ref(), n, m), MutMatRef<T>(nxt.as_mut_ref(), n, m)
            );
            if (!err.is_ok()) return err;
            keel::swap(cur, nxt);
        }
    }
    return Error::ok();
}

template <typename T>
Error obsv_impl(MatRef<T> a, MatRef<T> c, MutMatRef<T> out, Allocator* alloc) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (n == 0 || c.empty()) {
        return out.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (c.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize p = c.rows();
    if (n > Limits<usize>::kMax / p) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize total_rows = n * p;
    if (out.rows() != total_rows || out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> cur = Array<T>::from(ArrayRef<T>(c.data(), p * n), sa);
    Array<T> nxt(p * n, T{0}, sa);

    for (usize k = 0; k < n; ++k) {
        const usize row_off = k * p;
        for (usize col = 0; col < n; ++col) {
            for (usize r = 0; r < p; ++r) {
                out(row_off + r, col) = cur[col * p + r];
            }
        }
        if (k + 1 < n) {
            const Error err = keel::linalg::matmul(
                MatRef<T>(cur.as_ref(), p, n), a, MutMatRef<T>(nxt.as_mut_ref(), p, n)
            );
            if (!err.is_ok()) return err;
            keel::swap(cur, nxt);
        }
    }
    return Error::ok();
}

} // namespace

Error char_poly(MatRef<f64> a, MutArrayRef<f64> out, Allocator* alloc) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (out.size() < n + 1) {
        return Error{ErrorCode::InvalidArgument};
    }
    out[0] = 1.0;
    if (n == 0) {
        return Error::ok();
    }
    if (!detail::all_finite_mat(a)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize n2 = n * n;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> m(n2, 0.0, sa);
    Array<f64> am(n2, 0.0, sa);
    for (usize i = 0; i < n; ++i) m[i * n + i] = 1.0;

    for (usize k = 1; k <= n; ++k) {
        const Error err = keel::linalg::matmul(
            a, MatRef<f64>(m.as_ref(), n, n), MutMatRef<f64>(am.as_mut_ref(), n, n)
        );
        if (!err.is_ok()) return err;
        f64 tr = 0.0;
        for (usize i = 0; i < n; ++i) tr += am[i * n + i];
        const f64 ck = -tr / as<f64>(k);
        out[k] = ck;
        for (usize i = 0; i < n; ++i) am[i * n + i] += ck;
        keel::swap(m, am);
    }
    return Error::ok();
}

Error ctrb(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out, Allocator* alloc) {
    return ctrb_impl(a, b, out, alloc);
}

Error ctrb(MatRef<c64> a, MatRef<c64> b, MutMatRef<c64> out, Allocator* alloc) {
    return ctrb_impl(a, b, out, alloc);
}

Error obsv(MatRef<f64> a, MatRef<f64> c, MutMatRef<f64> out, Allocator* alloc) {
    return obsv_impl(a, c, out, alloc);
}

Error obsv(MatRef<c64> a, MatRef<c64> c, MutMatRef<c64> out, Allocator* alloc) {
    return obsv_impl(a, c, out, alloc);
}

} // namespace stem::control
