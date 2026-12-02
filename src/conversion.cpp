#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::control {

namespace {

ArrayRef<f64> strip_leading_zeros(ArrayRef<f64> v) noexcept {
    usize i = 0;
    while (i + 1 < v.size() && v[i] == 0.0) {
        ++i;
    }
    return v.slice(i);
}

} // namespace

Result<StateSpace> tf2ss(ArrayRef<f64> num, ArrayRef<f64> den, Allocator* alloc) {
    if (!detail::all_finite(num) || !detail::all_finite(den)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> num_s = strip_leading_zeros(num);
    const ArrayRef<f64> den_s = strip_leading_zeros(den);
    if (den_s.empty() || den_s[0] == 0.0) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (num_s.size() > den_s.size()) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 a0 = den_s[0];
    const usize m = den_s.size();
    Array<f64> a(m, 0.0, scratch.allocator());
    for (usize i = 0; i < m; ++i) {
        a[i] = den_s[i] / a0;
    }

    Array<f64> b(m, 0.0, scratch.allocator());
    const usize pad = m - num_s.size();
    for (usize i = 0; i < num_s.size(); ++i) {
        b[pad + i] = num_s[i] / a0;
    }

    const usize n = m - 1;
    StateSpace out;
    out.n = n;
    out.a = Array<f64>(n * n, 0.0, alloc);
    out.b = Array<f64>(n, 0.0, alloc);
    out.c = Array<f64>(n, 0.0, alloc);
    out.d = b.empty() ? 0.0 : b[0];

    if (n == 0) {
        return out;
    }

    // Controllable canonical form (column-major): first row has -a[1..n], subdiagonal has 1s, B = [1, 0, ...]^T.
    for (usize j = 0; j < n; ++j) {
        out.a[j * n + 0] = -a[j + 1];
    }
    for (usize i = 0; i + 1 < n; ++i) {
        out.a[i * n + (i + 1)] = 1.0;
    }
    out.b[0] = 1.0;
    for (usize j = 0; j < n; ++j) {
        out.c[j] = b[j + 1] - b[0] * a[j + 1];
    }
    return out;
}

Result<TransferFunction> ss2tf(
    MatRef<f64> a,
    MatRef<f64> b,
    ArrayRef<f64> c,
    f64 d_scalar,
    usize iu,
    Allocator* alloc
) {
    if (a.rows() != a.cols() || !keel::is_finite(d_scalar)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (c.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }

    if (n == 0) {
        if (!b.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        TransferFunction tf;
        tf.den = Array<f64>(1, 1.0, alloc);
        if (d_scalar != 0.0) {
            tf.num = Array<f64>(1, d_scalar, alloc);
        } else {
            tf.num = Array<f64>(alloc);
        }
        return tf;
    }

    if (b.rows() != n || iu >= b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite(c.slice(0, n))) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_finite(b(i, iu))) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> bv(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        bv[i] = b(i, iu);
    }

    // Faddeev-LeVerrier: M_0 = I, c_k = -(1/k) * tr(A * M_{k-1}), M_k = A * M_{k-1} + c_k * I.
    Array<f64> m_cur(n * n, 0.0, sa);
    Array<f64> am(n * n, 0.0, sa);
    Array<f64> mb(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        m_cur[i * n + i] = 1.0;
    }

    Array<f64> coeff(n + 1, 0.0, alloc);
    coeff[0] = 1.0;
    Array<f64> num_acc(n, 0.0, sa);

    {
        f64 cb = 0.0;
        for (usize i = 0; i < n; ++i) {
            cb += c[i] * bv[i];
        }
        num_acc[0] = cb;
    }

    for (usize k = 1; k <= n; ++k) {
        const Error err = keel::linalg::matmul(
            a, MatRef<f64>(m_cur.as_ref(), n, n), MutMatRef<f64>(am.as_mut_ref(), n, n)
        );
        if (!err.is_ok()) return err;
        f64 tr = 0.0;
        for (usize i = 0; i < n; ++i) {
            tr += am[i * n + i];
        }
        const f64 ck = -tr / as<f64>(k);
        coeff[k] = ck;

        for (usize i = 0; i < n * n; ++i) {
            m_cur[i] = am[i];
        }
        for (usize i = 0; i < n; ++i) {
            m_cur[i * n + i] += ck;
        }

        if (k < n) {
            for (usize i = 0; i < n; ++i) {
                f64 s = 0.0;
                for (usize j = 0; j < n; ++j) {
                    s += m_cur[j * n + i] * bv[j];
                }
                mb[i] = s;
            }
            f64 cmb = 0.0;
            for (usize i = 0; i < n; ++i) {
                cmb += c[i] * mb[i];
            }
            num_acc[k] = cmb;
        }
    }

    TransferFunction tf;
    if (d_scalar != 0.0) {
        tf.num = Array<f64>(n + 1, 0.0, alloc);
        for (usize i = 0; i <= n; ++i) {
            tf.num[i] = d_scalar * coeff[i];
        }
        for (usize k = 0; k < n; ++k) {
            tf.num[k + 1] += num_acc[k];
        }
    } else {
        tf.num = Array<f64>::from(num_acc.as_ref(), alloc);
    }
    tf.den = keel::move(coeff);
    return tf;
}

Result<TransferFunction> minreal_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    f64 tol,
    Allocator* alloc
) {
    if (keel::is_nan(tol) || !detail::all_finite(num) || !detail::all_finite(den)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> num_s = strip_leading_zeros(num);
    const ArrayRef<f64> den_s = strip_leading_zeros(den);
    if (den_s.empty() || den_s[0] == 0.0) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (tol <= 0.0) {
        tol = keel::sqrt(Limits<f64>::kEpsilon);
    }

    const f64 num_lead = num_s.empty() ? 0.0 : num_s[0];
    const f64 den_lead = den_s[0];

    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const Array<c64> z, stem::poly::roots(num_s, scratch.allocator()));
    KEEL_TRY_ASSIGN(const Array<c64> p, stem::poly::roots(den_s, scratch.allocator()));

    Array<u8> zused(z.size(), u8{0}, scratch.allocator());
    Array<c64> rem_p(scratch.allocator());
    Array<c64> rem_z(scratch.allocator());
    rem_p.reserve(p.size());
    rem_z.reserve(z.size());

    for (usize j = 0; j < p.size(); ++j) {
        const c64 pj = p[j];
        usize best = z.size();
        f64 best_dist = Limits<f64>::kMax;
        for (usize i = 0; i < z.size(); ++i) {
            if (zused[i] == 0) {
                const f64 d = keel::abs(z[i] - pj);
                if (d < best_dist) {
                    best_dist = d;
                    best = i;
                }
            }
        }
        if (best < z.size() && best_dist <= tol * keel::max(1.0, keel::abs(pj))) {
            zused[best] = 1;
        } else {
            rem_p.push_back(pj);
        }
    }
    for (usize i = 0; i < z.size(); ++i) {
        if (zused[i] == 0) {
            rem_z.push_back(z[i]);
        }
    }

    TransferFunction tf;
    tf.num = stem::poly::from_roots(rem_z.as_ref(), alloc);
    for (usize i = 0; i < tf.num.size(); ++i) {
        tf.num[i] *= num_lead;
    }
    tf.den = stem::poly::from_roots(rem_p.as_ref(), alloc);
    for (usize i = 0; i < tf.den.size(); ++i) {
        tf.den[i] *= den_lead;
    }
    return tf;
}

} // namespace stem::control
