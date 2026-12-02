#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace keel::specfun {

// ============================================================================
// 1. Gamma, Digamma & Incomplete Gamma Functions
// ============================================================================

/// Complete gamma function Gamma(x). Non-positive integer poles return +Inf.
[[nodiscard]] f64 gamma(f64 x) noexcept;

/// Natural logarithm of |Gamma(x)|. Non-positive integer poles return +Inf.
[[nodiscard]] f64 gammaln(f64 x) noexcept;

/// Digamma function psi(x) = Gamma'(x) / Gamma(x).
[[nodiscard]] f64 psi(f64 x) noexcept;

/// Regularized lower incomplete gamma P(a, x) = (1 / Gamma(a)) * integral_0^x t^(a-1) e^-t dt.
[[nodiscard]] f64 gammainc(f64 x, f64 a) noexcept;

/// Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x).
[[nodiscard]] f64 gammainc_upper(f64 x, f64 a) noexcept;

/// Inverse regularized lower incomplete gamma: solves gammainc(x, a) = p for x >= 0.
[[nodiscard]] f64 gammaincinv(f64 p, f64 a) noexcept;

// ============================================================================
// 2. Beta & Incomplete Beta Functions
// ============================================================================

/// Complete beta function B(z, w) = Gamma(z) * Gamma(w) / Gamma(z + w).
[[nodiscard]] f64 beta(f64 z, f64 w) noexcept;

/// Natural logarithm of |B(z, w)|.
[[nodiscard]] f64 betaln(f64 z, f64 w) noexcept;

/// Regularized incomplete beta I_x(a, b) = B(x; a, b) / B(a, b) for x in [0, 1], a > 0, b > 0.
[[nodiscard]] f64 betainc(f64 x, f64 a, f64 b) noexcept;

/// Inverse regularized incomplete beta: solves betainc(x, a, b) = p for x in [0, 1].
[[nodiscard]] f64 betaincinv(f64 p, f64 a, f64 b) noexcept;

// ============================================================================
// 3. Error Functions
// ============================================================================

/// Error function erf(x) = (2 / sqrt(pi)) * integral_0^x e^(-t^2) dt.
[[nodiscard]] f64 erf(f64 x) noexcept;

/// Complementary error function erfc(x) = 1 - erf(x).
[[nodiscard]] f64 erfc(f64 x) noexcept;

/// Scaled complementary error function erfcx(x) = exp(x^2) * erfc(x).
[[nodiscard]] f64 erfcx(f64 x) noexcept;

/// Inverse error function erfinv(y) for y in [-1, 1].
[[nodiscard]] f64 erfinv(f64 y) noexcept;

/// Inverse complementary error function erfcinv(y) for y in [0, 2].
[[nodiscard]] f64 erfcinv(f64 y) noexcept;

// ============================================================================
// 4. Exponential Integral
// ============================================================================

/// Exponential integral E_1(x) = integral_x^inf (e^-t / t) dt for x > 0.
[[nodiscard]] f64 expint(f64 x) noexcept;

// ============================================================================
// 5. Bessel, Modified Bessel & Hankel Functions
// ============================================================================

/// Bessel function of the first kind J_nu(x).
[[nodiscard]] f64 besselj(f64 nu, f64 x) noexcept;

/// Bessel function of the second kind (Neumann) Y_nu(x).
[[nodiscard]] f64 bessely(f64 nu, f64 x) noexcept;

/// Modified Bessel function of the first kind I_nu(x).
[[nodiscard]] f64 besseli(f64 nu, f64 x) noexcept;

/// Modified Bessel function of the second kind K_nu(x).
[[nodiscard]] f64 besselk(f64 nu, f64 x) noexcept;

enum class HankelKind : u8 {
    First = 1,
    Second = 2,
};

/// Hankel function H_nu^(k)(x) = J_nu(x) +/- i * Y_nu(x).
[[nodiscard]] c64 besselh(f64 nu, f64 x, HankelKind kind = HankelKind::First) noexcept;

// ============================================================================
// 6. Airy Functions
// ============================================================================

enum class AiryKind : u8 {
    Ai = 0,
    AiPrime = 1,
    Bi = 2,
    BiPrime = 3,
};

/// Airy function Ai(x), Ai'(x), Bi(x), or Bi'(x).
[[nodiscard]] f64 airy(f64 x, AiryKind kind = AiryKind::Ai) noexcept;

// ============================================================================
// 7. Associated Legendre Functions
// ============================================================================

/// Computes associated Legendre functions P_n^m(x) for m = 0..n (with Condon-Shortley phase)
/// into `out` (which must have size >= n + 1). Returns InvalidArgument if n < 0, |x| > 1, !is_finite(x), or out is too small.
[[nodiscard]] Error legendre(i32 n, f64 x, MutArrayRef<f64> out) noexcept;

// ============================================================================
// 8. Complete Elliptic Integrals & Jacobi Elliptic Functions
// ============================================================================

struct EllipKE {
    f64 k = 0.0;
    f64 e = 0.0;
};

/// Complete elliptic integrals of the first and second kinds K(m), E(m) for m in [0, 1].
[[nodiscard]] EllipKE ellipke(f64 m) noexcept;

struct EllipJ {
    f64 sn = 0.0;
    f64 cn = 0.0;
    f64 dn = 0.0;
};

/// Jacobi elliptic functions sn(u | m), cn(u | m), dn(u | m) for m in [0, 1].
[[nodiscard]] EllipJ ellipj(f64 u, f64 m) noexcept;

// ============================================================================
// 9. Marcum Q-Function
// ============================================================================

/// Generalized Marcum Q-function Q_m(a, b) for integer order m >= 1.
[[nodiscard]] f64 marcumq(f64 a, f64 b, i32 m = 1) noexcept;

// ============================================================================
// 10. Combinatorics & Number Theory
// ============================================================================

/// Exact double factorial n! (returns +Inf for n > 170).
[[nodiscard]] f64 factorial(u64 n) noexcept;

/// Binomial coefficient C(n, k) as IEEE-754 double (returns 0 if k > n).
[[nodiscard]] f64 nchoosek(u64 n, u64 k) noexcept;

/// Deterministic trial-division / Miller-Rabin primality check for 64-bit unsigned integer.
[[nodiscard]] bool is_prime_u64(u64 n) noexcept;

/// Sieve of Eratosthenes returning all primes <= n in ascending order.
[[nodiscard]] Array<u64> primes_up_to(u64 n, Allocator* alloc = nullptr);

/// Prime factorization of n in ascending order with multiplicity (`InvalidArgument` if n == 0, empty if n == 1).
[[nodiscard]] Result<Array<u64>> factor_u64(u64 n, Allocator* alloc = nullptr);

// ============================================================================
// 11. Batch / Vectorized Special Functions (f32 / f64, SIMD + multi-threaded)
// ============================================================================

#define KEEL_SPECFUN_DECL_BATCH_UNARY(fn)                                             \
    void fn(const f32* in, f32* out, usize n) noexcept;                               \
    void fn(const f64* in, f64* out, usize n) noexcept;                               \
    inline void fn(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept {                 \
        KEEL_ASSERT(in.size() == out.size());                                         \
        fn(in.data(), out.data(), in.size());                                         \
    }                                                                                 \
    inline void fn(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {                 \
        KEEL_ASSERT(in.size() == out.size());                                         \
        fn(in.data(), out.data(), in.size());                                         \
    }

KEEL_SPECFUN_DECL_BATCH_UNARY(erf)
KEEL_SPECFUN_DECL_BATCH_UNARY(erfc)
KEEL_SPECFUN_DECL_BATCH_UNARY(erfcx)
KEEL_SPECFUN_DECL_BATCH_UNARY(gamma)
KEEL_SPECFUN_DECL_BATCH_UNARY(gammaln)

#undef KEEL_SPECFUN_DECL_BATCH_UNARY

} // namespace keel::specfun
