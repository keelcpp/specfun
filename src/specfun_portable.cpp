#include "stem/specfun.h"

#if defined(STEM_SPECFUN_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

namespace stem::specfun {

using keel::as;

namespace {

inline constexpr usize kSpecfunThreshold = 2048;

template <typename F>
inline void specfun_parallel(usize n, F&& fn) noexcept {
    if (n == 0) return;
#if defined(STEM_SPECFUN_WITH_THREADS)
    keel::parallel_for(n, kSpecfunThreshold, keel::forward<F>(fn));
#else
    fn(as<usize>(0), n);
#endif
}

} // namespace

#define SPECFUN_PORTABLE_BATCH(fn)                                                    \
    void fn(const f32* in, f32* out, usize n) noexcept {                              \
        specfun_parallel(n, [=](usize s, usize e) {                                   \
            for (usize i = s; i < e; ++i) out[i] = as<f32>(stem::specfun::fn(as<f64>(in[i]))); \
        });                                                                           \
    }                                                                                 \
    void fn(const f64* in, f64* out, usize n) noexcept {                              \
        specfun_parallel(n, [=](usize s, usize e) {                                   \
            for (usize i = s; i < e; ++i) out[i] = stem::specfun::fn(in[i]);          \
        });                                                                           \
    }

SPECFUN_PORTABLE_BATCH(erf)
SPECFUN_PORTABLE_BATCH(erfc)
SPECFUN_PORTABLE_BATCH(erfcx)
SPECFUN_PORTABLE_BATCH(gamma)
SPECFUN_PORTABLE_BATCH(gammaln)

#undef SPECFUN_PORTABLE_BATCH

} // namespace stem::specfun
