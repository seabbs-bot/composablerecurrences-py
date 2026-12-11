#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__cplusplus) && \
    (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 199901L)
#define inline __inline
#endif

#include "composablerecurrences.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef int32_t (*cr_sizes_fn)(
    int32_t *, int32_t *, const cr_kernel_t *, int32_t,
    const cr_modifier_t *, int32_t
);
typedef int32_t (*cr_step_particles_fn)(
    double *, double *, double *, double *, const cr_kernel_t *,
    const cr_coupling_t *, int32_t, const cr_modifier_t *,
    const cr_param_t *, const cr_param_t *, const double *, int32_t,
    int32_t, const double *, int32_t, int32_t, int32_t, int32_t
);
typedef int32_t (*cr_contributions_fn)(
    double *, const double *, int32_t, const cr_kernel_t *,
    const cr_param_t *, const double *, int32_t, int32_t, int32_t,
    int32_t, int32_t
);

/* Fast splitmix64 + xoshiro256** PRNG per run so SMC calls remain thread-safe
   and reproducibly seeded from Python without global R RNG state. */
typedef struct {
  uint64_t s[4];
  int has_spare;
  double spare;
} cr_rng_t;

static inline uint64_t rotl64(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *x) {
  uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void rng_seed(cr_rng_t *rng, uint64_t seed) {
  uint64_t st = seed ^ 0x6a09e667f3bcc909ULL;
  for (int i = 0; i < 4; ++i) {
    rng->s[i] = splitmix64(&st);
  }
  rng->has_spare = 0;
  rng->spare = 0.0;
}

static inline uint64_t rng_next(cr_rng_t *rng) {
  uint64_t *s = rng->s;
  const uint64_t res = rotl64(s[1] * 5ULL, 7) * 9ULL;
  const uint64_t t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rotl64(s[3], 45);
  return res;
}

static inline double rng_unif(cr_rng_t *rng) {
  return ((rng_next(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double rng_norm(cr_rng_t *rng) {
  if (rng->has_spare) {
    rng->has_spare = 0;
    return rng->spare;
  }
  double u1 = rng_unif(rng);
  if (u1 < 1e-300) {
    u1 = 1e-300;
  }
  double u2 = rng_unif(rng);
  double r = sqrt(-2.0 * log(u1));
  double theta = 2.0 * M_PI * u2;
  rng->spare = r * sin(theta);
  rng->has_spare = 1;
  return r * cos(theta);
}

static double rng_gamma(cr_rng_t *rng, double shape, double scale) {
  if (!(shape > 0.0) || !(scale > 0.0) ||
      !isfinite(shape) || !isfinite(scale)) {
    return 0.0;
  }
  if (shape < 1.0) {
    double g = rng_gamma(rng, shape + 1.0, scale);
    double u = rng_unif(rng);
    return g * pow(u, 1.0 / shape);
  }
  const double d = shape - 1.0 / 3.0;
  const double c = 1.0 / sqrt(9.0 * d);
  for (;;) {
    double x = rng_norm(rng);
    double v = 1.0 + c * x;
    if (v <= 0.0) {
      continue;
    }
    v = v * v * v;
    double u = rng_unif(rng);
    if (u < 1.0 - 0.0331 * (x * x) * (x * x)) {
      return d * v * scale;
    }
    if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) {
      return d * v * scale;
    }
  }
}

static double rng_poisson(cr_rng_t *rng, double mu) {
  if (!(mu > 0.0) || !isfinite(mu)) {
    return 0.0;
  }
  if (mu < 30.0) {
    double L = exp(-mu);
    double k = 0.0;
    double p = 1.0;
    do {
      k += 1.0;
      p *= rng_unif(rng);
    } while (p > L);
    return k - 1.0;
  }
  /* Rejection-free normal+Gamma fallback is slightly biased; use Atkinson
     PTRS algorithm via Ahrens-Dieter / rejection or small-mu loop. */
  const double smu = sqrt(mu);
  const double b = 0.931 + 2.53 * smu;
  const double a = -0.059 + 0.02483 * b;
  const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
  const double v_r = 0.9277 - 3.6224 / (b - 2.0);
  const double lmu = log(mu);
  for (;;) {
    double u = rng_unif(rng) - 0.5;
    double v = rng_unif(rng);
    double us = 0.5 - fabs(u);
    double k = floor((2.0 * a / us + b) * u + mu + 0.43);
    if (k < 0.0) {
      continue;
    }
    if (us >= 0.07 && v <= v_r) {
      return k;
    }
    if (us < 0.013 && v > us) {
      continue;
    }
    if (log(v * inv_alpha / (a / (us * us) + b)) <=
        -mu + k * lmu - lgamma(k + 1.0)) {
      return k;
    }
  }
}

static double obs_loglik(double y, double mu, double disp) {
  if (!isfinite(y)) {
    return 0.0;
  }
  double m = (mu > 1e-12) ? mu : 1e-12;
  if (disp <= 0.0) {
    return y * log(m) - m - lgamma(y + 1.0);
  }
  return lgamma(y + disp) - lgamma(disp) - lgamma(y + 1.0) +
         disp * log(disp / (disp + m)) + y * log(m / (disp + m));
}

static double obs_draw(cr_rng_t *rng, double mu, double disp) {
  if (!(mu > 0.0) || !isfinite(mu)) {
    return 0.0;
  }
  if (disp <= 0.0) {
    return rng_poisson(rng, mu);
  }
  double scale = mu / disp;
  if (!isfinite(scale) || !(scale > 0.0)) {
    return 0.0;
  }
  double lam = rng_gamma(rng, disp, scale);
  return rng_poisson(rng, lam);
}

static void systematic_resample(
    cr_rng_t *rng, int32_t P, const double *w, int32_t *anc
) {
  double u0 = rng_unif(rng) / (double)P;
  double csum = w[0];
  int32_t j = 0;
  for (int32_t i = 0; i < P; ++i) {
    double u = u0 + (double)i / (double)P;
    while (u > csum && j < P - 1) {
      ++j;
      csum += w[j];
    }
    anc[i] = j;
  }
}

typedef struct {
  cr_sizes_fn sizes;
  cr_step_particles_fn step_particles;
  cr_contributions_fn contributions;
  cr_kernel_t gi_kernel;
  cr_coupling_t coupling;
  const cr_modifier_t *mods;
  int32_t n_mods;
  int32_t state_len;
  int32_t S;
  int32_t T;
  int32_t P;
  int32_t L_delay;
  int32_t start_time;
  int32_t n_init_hist;
  int32_t n_delay_tail;
  int obs_mode;
  const double *obs_cases;
  const double *obs_tri;
  const double *delay_w;
  const double *rho;
  const double *imports;
  const double *init_hist;
  const double *init_state;
  const double *init_lrt;
  const double *init_dtail;
  const double *mu_log_r;
  double ess_thresh;
} cr_pf_spec_t;

static double cr_pf_eval(
    cr_rng_t *rng,
    const cr_pf_spec_t *sp,
    double sigma_global,
    double sigma_local,
    double phi,
    double disp,
    double init_sd,
    double *state_cur,
    double *state_tmp,
    double *lrt_cur,
    double *lrt_tmp,
    double *rt_step,
    double *y_step,
    double *inf_buf,
    double *inf_tmp,
    double *log_w,
    double *norm_w,
    int32_t *anc_step,
    int32_t *anc_mat,
    double *lrt_all,
    double *ess_out,
    int record_out
) {
  const int32_t S = sp->S;
  const int32_t T = sp->T;
  const int32_t P = sp->P;
  const int32_t L_d = sp->L_delay;
  const int32_t st_len = sp->state_len;
  const int32_t tail_len = sp->n_delay_tail;
  const int32_t tot_len = tail_len + T;
  const size_t sp_bytes = (size_t)S * sizeof(double);
  const size_t st_bytes = (size_t)st_len * sizeof(double);
  const size_t ib_stride = (size_t)S * (size_t)tot_len;

  memset(inf_buf, 0, ib_stride * (size_t)P * sizeof(double));
  if (record_out) {
    if (lrt_all != NULL) {
      memset(lrt_all, 0, (size_t)S * (size_t)T * (size_t)P * sizeof(double));
    }
    if (ess_out != NULL) {
      memset(ess_out, 0, (size_t)T * sizeof(double));
    }
    if (anc_mat != NULL) {
      for (int32_t t = 0; t < T; ++t) {
        for (int32_t p = 0; p < P; ++p) {
          anc_mat[p + P * t] = p;
        }
      }
    }
  }

  if (sp->init_dtail != NULL && tail_len > 0) {
    for (int32_t p = 0; p < P; ++p) {
      memcpy(
          inf_buf + (size_t)p * ib_stride,
          sp->init_dtail + (size_t)p * (size_t)S * (size_t)tail_len,
          (size_t)S * (size_t)tail_len * sizeof(double)
      );
    }
  } else if (sp->init_hist != NULL && tail_len > 0) {
    int32_t copy_n = (tail_len < sp->n_init_hist) ? tail_len : sp->n_init_hist;
    int32_t src_off = sp->n_init_hist - copy_n;
    int32_t dst_off = tail_len - copy_n;
    for (int32_t p = 0; p < P; ++p) {
      memcpy(
          inf_buf + (size_t)p * ib_stride + (size_t)dst_off * (size_t)S,
          sp->init_hist + (size_t)src_off * (size_t)S,
          (size_t)S * (size_t)copy_n * sizeof(double)
      );
    }
  }

  int have_state = (sp->init_state != NULL);
  if (have_state) {
    memcpy(state_cur, sp->init_state, st_bytes * (size_t)P);
  }
  if (sp->init_lrt != NULL) {
    memcpy(lrt_cur, sp->init_lrt, sp_bytes * (size_t)P);
  } else {
    for (int32_t p = 0; p < P; ++p) {
      double g0 = (init_sd > 0.0) ? init_sd * rng_norm(rng) : 0.0;
      for (int32_t k = 0; k < S; ++k) {
        double l0 = (sigma_local > 0.0) ? sigma_local * rng_norm(rng) : 0.0;
        lrt_cur[k + S * p] = sp->mu_log_r[k] + g0 + l0;
      }
    }
  }

  for (int32_t p = 0; p < P; ++p) {
    log_w[p] = 0.0;
    norm_w[p] = 1.0 / (double)P;
  }

  double total_ll = 0.0;
  int weights_dirty = 0;
  for (int32_t t = 0; t < T; ++t) {
    int32_t t_abs = sp->start_time + t;
    for (int32_t p = 0; p < P; ++p) {
      double eta = (sigma_global > 0.0) ? sigma_global * rng_norm(rng) : 0.0;
      for (int32_t k = 0; k < S; ++k) {
        double eps = (sigma_local > 0.0) ? sigma_local * rng_norm(rng) : 0.0;
        double prev = lrt_cur[k + S * p];
        double mu_k = sp->mu_log_r[k];
        double nxt = mu_k + phi * (prev - mu_k) + eta + eps;
        if (nxt > 4.0) nxt = 4.0;
        if (nxt < -4.0) nxt = -4.0;
        lrt_cur[k + S * p] = nxt;
        rt_step[k + S * p] = exp(nxt);
      }
    }

    cr_param_t p_gain = cr_param_particle_strata(rt_step);
    cr_param_t p_add;
    const cr_param_t *add_ptr = NULL;
    if (sp->imports != NULL) {
      p_add = cr_param_strata_time(sp->imports);
      add_ptr = &p_add;
    }
    int32_t st = sp->step_particles(
        y_step, state_cur, NULL, NULL,
        &sp->gi_kernel, &sp->coupling, sp->n_mods, sp->mods,
        &p_gain, add_ptr,
        have_state ? NULL : sp->init_hist,
        have_state ? 0 : sp->n_init_hist,
        0,
        have_state ? state_cur : NULL,
        t_abs, S, 1, P
    );
    if (st != CR_OK) {
      return -INFINITY;
    }
    have_state = 1;

    int32_t cur_slot = tail_len + t;
    for (int32_t p = 0; p < P; ++p) {
      double *ib_p = inf_buf + (size_t)p * ib_stride;
      for (int32_t k = 0; k < S; ++k) {
        ib_p[k + S * cur_slot] = y_step[k + S * p];
        if (record_out && lrt_all != NULL) {
          lrt_all[k + S * (t + T * p)] = lrt_cur[k + S * p];
        }
      }
    }

    double max_lw = -INFINITY;
    int any_obs = 0;
    for (int32_t p = 0; p < P; ++p) {
      const double *ib_p = inf_buf + (size_t)p * ib_stride;
      double ll_p = 0.0;
      if (sp->obs_mode == 0) {
        for (int32_t k = 0; k < S; ++k) {
          double y_obs = sp->obs_cases[k + S * t];
          if (isfinite(y_obs)) {
            any_obs = 1;
            double mu = 0.0;
            int32_t d_max = (L_d - 1 < cur_slot) ? (L_d - 1) : cur_slot;
            for (int32_t d = 0; d <= d_max; ++d) {
              mu += sp->delay_w[k + S * d] * ib_p[k + S * (cur_slot - d)];
            }
            ll_p += obs_loglik(y_obs, sp->rho[k] * mu, disp);
          }
        }
      } else {
        int32_t d_max = (L_d - 1 < cur_slot) ? (L_d - 1) : cur_slot;
        for (int32_t d = 0; d <= d_max; ++d) {
          int32_t s_col = cur_slot - d;
          for (int32_t k = 0; k < S; ++k) {
            size_t tri_idx =
                (size_t)k + (size_t)S * ((size_t)d + (size_t)L_d * s_col);
            double y_obs = sp->obs_tri[tri_idx];
            if (isfinite(y_obs)) {
              any_obs = 1;
              double w_kd = sp->delay_w[k + S * d];
              double mu = sp->rho[k] * w_kd * ib_p[k + S * s_col];
              ll_p += obs_loglik(y_obs, mu, disp);
            }
          }
        }
      }
      log_w[p] += ll_p;
      if (log_w[p] > max_lw) {
        max_lw = log_w[p];
      }
    }

    if (!isfinite(max_lw)) {
      return -INFINITY;
    }

    double sum_exp = 0.0;
    for (int32_t p = 0; p < P; ++p) {
      double ew = isfinite(log_w[p]) ? exp(log_w[p] - max_lw) : 0.0;
      norm_w[p] = ew;
      sum_exp += ew;
    }
    if (!(sum_exp > 0.0) || !isfinite(sum_exp)) {
      return -INFINITY;
    }

    if (any_obs) {
      total_ll += max_lw + log(sum_exp / (double)P);
      weights_dirty = 1;
    }

    double sum_sq = 0.0;
    for (int32_t p = 0; p < P; ++p) {
      norm_w[p] /= sum_exp;
      sum_sq += norm_w[p] * norm_w[p];
    }
    double ess = 1.0 / sum_sq;
    if (record_out && ess_out != NULL) {
      ess_out[t] = ess;
    }

    int do_resamp =
        (any_obs && ess < sp->ess_thresh * (double)P) ||
        (t == T - 1 && weights_dirty);
    if (do_resamp) {
      systematic_resample(rng, P, norm_w, anc_step);
      for (int32_t p = 0; p < P; ++p) {
        int32_t a = anc_step[p];
        memcpy(
            state_tmp + (size_t)p * (size_t)st_len,
            state_cur + (size_t)a * (size_t)st_len,
            st_bytes
        );
        memcpy(
            lrt_tmp + (size_t)p * (size_t)S,
            lrt_cur + (size_t)a * (size_t)S,
            sp_bytes
        );
        memcpy(
            inf_tmp + (size_t)p * ib_stride,
            inf_buf + (size_t)a * ib_stride,
            (size_t)S * (size_t)(cur_slot + 1) * sizeof(double)
        );
        log_w[p] = 0.0;
        norm_w[p] = 1.0 / (double)P;
        if (record_out && anc_mat != NULL) {
          anc_mat[p + P * t] = a;
        }
      }
      memcpy(state_cur, state_tmp, st_bytes * (size_t)P);
      memcpy(lrt_cur, lrt_tmp, sp_bytes * (size_t)P);
      memcpy(inf_buf, inf_tmp, ib_stride * (size_t)P * sizeof(double));
      weights_dirty = 0;
    } else {
      if (record_out && anc_mat != NULL) {
        for (int32_t p = 0; p < P; ++p) {
          anc_mat[p + P * t] = p;
        }
      }
      if (any_obs) {
        for (int32_t p = 0; p < P; ++p) {
          log_w[p] =
              (norm_w[p] > 0.0) ? log(norm_w[p] * (double)P) : -INFINITY;
        }
      }
    }
  }
  return total_ll;
}

static void trace_pf_slice(
    const cr_pf_spec_t *sp,
    int32_t p_lo,
    int32_t p_hi,
    const double *inf_buf,
    const double *lrt_all,
    const int32_t *anc_mat,
    double *rt_out,
    double *inf_out,
    double *rep_out
) {
  const int32_t S = sp->S;
  const int32_t T = sp->T;
  const int32_t P = sp->P;
  const int32_t L_d = sp->L_delay;
  const int32_t tail_len = sp->n_delay_tail;
  const size_t ib_stride = (size_t)S * (size_t)(tail_len + T);

  for (int32_t p = p_lo; p < p_hi; ++p) {
    const double *ib_p = inf_buf + (size_t)p * ib_stride;
    int32_t idx = p;
    for (int32_t t = T - 1; t >= 0; --t) {
      idx = anc_mat[idx + P * t];
      int32_t slot = tail_len + t;
      for (int32_t k = 0; k < S; ++k) {
        size_t pos = (size_t)k + (size_t)S * ((size_t)t + (size_t)T * p);
        rt_out[pos] = exp(lrt_all[k + S * (t + T * idx)]);
        inf_out[pos] = ib_p[k + S * slot];
        double mu = 0.0;
        int32_t d_max = (L_d - 1 < slot) ? (L_d - 1) : slot;
        for (int32_t d = 0; d <= d_max; ++d) {
          mu += sp->delay_w[k + S * d] * ib_p[k + S * (slot - d)];
        }
        rep_out[pos] = sp->rho[k] * mu;
      }
    }
  }
}

static int build_nowcast_draws(
    cr_rng_t *rng,
    const cr_pf_spec_t *sp,
    const double *disp_per_p,
    int32_t n_nowcast_draws,
    const double *inf_buf,
    double *nc_out
) {
  const int32_t S = sp->S;
  const int32_t T = sp->T;
  const int32_t P = sp->P;
  const int32_t L_d = sp->L_delay;
  const int32_t tail_len = sp->n_delay_tail;
  const int32_t tot_len = tail_len + T;
  if (n_nowcast_draws <= 0 || T <= 0 || nc_out == NULL) {
    return 0;
  }
  const size_t ib_stride = (size_t)S * (size_t)tot_len;
  int32_t D = (n_nowcast_draws < P) ? n_nowcast_draws : P;
  double *tri_exp = (double *)malloc(
      (size_t)S * (size_t)L_d * (size_t)tot_len * sizeof(double)
  );
  if (tri_exp == NULL) {
    return -1;
  }
  cr_kernel_t k_del = {CR_KERNEL_FIXED, L_d, 0, 1, sp->delay_w};
  cr_param_t p_rho = cr_param_per_stratum(sp->rho);
  int32_t full_stop = tot_len + L_d - 1;

  for (int32_t m = 0; m < D; ++m) {
    int32_t p = (int32_t)((double)m * (double)P / (double)D);
    double disp_p = disp_per_p[p];
    const double *ib_p = inf_buf + (size_t)p * ib_stride;
    int32_t st = sp->contributions(
        tri_exp, ib_p, tot_len, &k_del, &p_rho, NULL, 0,
        1, full_stop, S, 1
    );
    if (st != CR_OK) {
      free(tri_exp);
      return -2;
    }
    for (int32_t t = 0; t < T; ++t) {
      int32_t s_col = tail_len + t;
      for (int32_t k = 0; k < S; ++k) {
        double tot_ks = 0.0;
        for (int32_t d = 0; d < L_d; ++d) {
          size_t tidx =
              (size_t)k + (size_t)S * ((size_t)d + (size_t)L_d * s_col);
          double mu_cell = tri_exp[tidx];
          if (sp->obs_mode == 1 && (s_col + d < tot_len)) {
            double y_obs = sp->obs_tri[tidx];
            if (isfinite(y_obs)) {
              tot_ks += y_obs;
            } else {
              tot_ks += obs_draw(rng, mu_cell, disp_p);
            }
          } else {
            tot_ks += obs_draw(rng, mu_cell, disp_p);
          }
        }
        nc_out[k + S * (t + T * m)] = tot_ks;
      }
    }
  }
  free(tri_exp);
  return 0;
}

static double prior_logpdf(
    const double *th, const double *lo, const double *hi
) {
  for (int i = 0; i < 4; ++i) {
    if (th[i] < lo[i] || th[i] > hi[i]) {
      return -INFINITY;
    }
  }
  return 0.0;
}

/* Python wrapper: run_smc(ptrs, structs, dims, arrays, scalars) -> log_lik.
   All output buffers are allocated in Python as Fortran-order NumPy arrays and
   written in place via PyBUF_WRITABLE views so zero copies occur. */
typedef struct {
  Py_buffer view;
  int active;
} py_buf_t;

static int get_opt_buf(PyObject *obj, int writable, py_buf_t *out) {
  out->active = 0;
  if (obj == Py_None) {
    return 0;
  }
  int flags = PyBUF_F_CONTIGUOUS | PyBUF_FORMAT;
  if (writable) {
    flags |= PyBUF_WRITABLE;
  }
  if (PyObject_GetBuffer(obj, &out->view, flags) != 0) {
    return -1;
  }
  if (out->view.itemsize != (Py_ssize_t)sizeof(double) ||
      (out->view.format != NULL && strcmp(out->view.format, "d") != 0)) {
    PyBuffer_Release(&out->view);
    PyErr_SetString(PyExc_TypeError, "Expected float64 buffer");
    return -1;
  }
  out->active = 1;
  return 0;
}

static int check_req_buf(
    const py_buf_t *b, size_t min_elems, const char *name
) {
  if (!b->active) {
    PyErr_Format(PyExc_ValueError, "Missing required buffer: %s", name);
    return -1;
  }
  if ((size_t)b->view.len < min_elems * sizeof(double)) {
    PyErr_Format(
        PyExc_ValueError,
        "Buffer %s too small (%zd bytes, need %zu doubles)",
        name, b->view.len, min_elems
    );
    return -1;
  }
  return 0;
}

static int check_opt_len(
    const py_buf_t *b, size_t min_elems, const char *name
) {
  if (!b->active) {
    return 0;
  }
  if ((size_t)b->view.len < min_elems * sizeof(double)) {
    PyErr_Format(
        PyExc_ValueError,
        "Buffer %s too small (%zd bytes, need %zu doubles)",
        name, b->view.len, min_elems
    );
    return -1;
  }
  return 0;
}

static void rel_buf(py_buf_t *b) {
  if (b->active) {
    PyBuffer_Release(&b->view);
    b->active = 0;
  }
}

typedef struct {
  double *state_cur;
  double *state_tmp;
  double *lrt_cur;
  double *lrt_tmp;
  double *rt_step;
  double *y_step;
  double *inf_buf;
  double *inf_tmp;
  double *log_w;
  double *norm_w;
  int32_t *anc_step;
  int32_t *anc_mat;
  double *lrt_all;
  double *ess_vec;
  double *disp_per_p;
} pf_work_t;

static void free_pf_work(pf_work_t *w) {
  free(w->state_cur);
  free(w->state_tmp);
  free(w->lrt_cur);
  free(w->lrt_tmp);
  free(w->rt_step);
  free(w->y_step);
  free(w->inf_buf);
  free(w->inf_tmp);
  free(w->log_w);
  free(w->norm_w);
  free(w->anc_step);
  free(w->anc_mat);
  free(w->lrt_all);
  free(w->ess_vec);
  free(w->disp_per_p);
  memset(w, 0, sizeof(*w));
}

static int alloc_pf_work(
    const cr_pf_spec_t *sp, int need_trace, pf_work_t *w
) {
  memset(w, 0, sizeof(*w));
  size_t st_n = (size_t)sp->state_len * (size_t)sp->P;
  size_t sp_n = (size_t)sp->S * (size_t)sp->P;
  size_t tot_len = (size_t)(sp->n_delay_tail + sp->T);
  size_t ib_n = (size_t)sp->S * tot_len * (size_t)sp->P;
  size_t st_nz = st_n > 0 ? st_n : 1;
  size_t ib_nz = ib_n > 0 ? ib_n : 1;

  w->state_cur = (double *)calloc(st_nz, sizeof(double));
  w->state_tmp = (double *)calloc(st_nz, sizeof(double));
  w->lrt_cur = (double *)calloc(sp_n > 0 ? sp_n : 1, sizeof(double));
  w->lrt_tmp = (double *)calloc(sp_n > 0 ? sp_n : 1, sizeof(double));
  w->rt_step = (double *)calloc(sp_n > 0 ? sp_n : 1, sizeof(double));
  w->y_step = (double *)calloc(sp_n > 0 ? sp_n : 1, sizeof(double));
  w->inf_buf = (double *)calloc(ib_nz, sizeof(double));
  w->inf_tmp = (double *)calloc(ib_nz, sizeof(double));
  w->log_w = (double *)calloc((size_t)sp->P, sizeof(double));
  w->norm_w = (double *)calloc((size_t)sp->P, sizeof(double));
  w->anc_step = (int32_t *)calloc((size_t)sp->P, sizeof(int32_t));
  w->disp_per_p = (double *)calloc((size_t)sp->P, sizeof(double));
  if (need_trace) {
    size_t pt = (size_t)sp->P * (size_t)sp->T;
    size_t stp = (size_t)sp->S * (size_t)sp->T * (size_t)sp->P;
    w->anc_mat = (int32_t *)calloc(pt > 0 ? pt : 1, sizeof(int32_t));
    w->lrt_all = (double *)calloc(stp > 0 ? stp : 1, sizeof(double));
    w->ess_vec = (double *)calloc(sp->T > 0 ? (size_t)sp->T : 1, sizeof(double));
  }
  if (!w->state_cur || !w->state_tmp || !w->lrt_cur || !w->lrt_tmp ||
      !w->rt_step || !w->y_step || !w->inf_buf || !w->inf_tmp || !w->log_w ||
      !w->norm_w || !w->anc_step || !w->disp_per_p ||
      (need_trace && (!w->anc_mat || !w->lrt_all || !w->ess_vec))) {
    free_pf_work(w);
    PyErr_NoMemory();
    return -1;
  }
  return 0;
}

static void pack_terminal(
    const cr_pf_spec_t *sp,
    const double *state_cur,
    const double *lrt_cur,
    const double *inf_buf,
    const double *ess_vec,
    double *ess_out,
    double *state_out,
    double *lrt_out,
    double *dtail_out
) {
  const int32_t S = sp->S;
  const int32_t T = sp->T;
  const int32_t P = sp->P;
  const int32_t L_d = sp->L_delay;
  const int32_t tot_len = sp->n_delay_tail + T;
  const size_t ib_stride = (size_t)S * (size_t)tot_len;
  int32_t keep_tail = (L_d - 1 < tot_len) ? (L_d - 1) : tot_len;

  if (ess_out != NULL && ess_vec != NULL && T > 0) {
    memcpy(ess_out, ess_vec, (size_t)T * sizeof(double));
  }
  if (state_out != NULL && sp->state_len > 0) {
    memcpy(
        state_out, state_cur,
        (size_t)sp->state_len * (size_t)P * sizeof(double)
    );
  }
  if (lrt_out != NULL) {
    memcpy(lrt_out, lrt_cur, (size_t)S * (size_t)P * sizeof(double));
  }
  if (dtail_out != NULL && keep_tail > 0) {
    int32_t off = tot_len - keep_tail;
    for (int32_t p = 0; p < P; ++p) {
      memcpy(
          dtail_out + (size_t)p * (size_t)S * (size_t)keep_tail,
          inf_buf + (size_t)p * ib_stride + (size_t)off * (size_t)S,
          (size_t)S * (size_t)keep_tail * sizeof(double)
      );
    }
  }
}

static int parse_pf_common(
    PyObject *fn_ptrs,
    PyObject *spec_ints,
    PyObject *in_bufs,
    cr_pf_spec_t *sp,
    int *n_nc_out,
    uint64_t *seed_out,
    py_buf_t bufs[10]
) {
  unsigned long long fn_sz, fn_st, fn_ct;
  unsigned long long k_addr, c_addr, m_addr, seed_ull;
  int32_t n_mods, S, T, P, L_d, start_time, n_init_hist, n_delay_tail;
  int obs_mode, n_nc;

  memset(sp, 0, sizeof(*sp));
  for (int i = 0; i < 10; ++i) {
    bufs[i].active = 0;
  }
  if (!PyArg_ParseTuple(fn_ptrs, "KKK", &fn_sz, &fn_st, &fn_ct)) {
    return -1;
  }
  if (fn_sz == 0 || fn_st == 0 || fn_ct == 0) {
    PyErr_SetString(PyExc_ValueError, "Function pointers must be non-null");
    return -1;
  }
  if (!PyArg_ParseTuple(
          spec_ints,
          "KKKiiiiiiiiiiK",
          &k_addr, &c_addr, &m_addr,
          &n_mods, &S, &T, &P, &L_d, &start_time, &n_init_hist,
          &n_delay_tail, &obs_mode, &n_nc, &seed_ull
      )) {
    return -1;
  }
  if (k_addr == 0 || c_addr == 0) {
    PyErr_SetString(PyExc_ValueError, "Kernel and coupling addresses required");
    return -1;
  }
  if (S < 1 || T < 1 || P < 1 || L_d < 1 || start_time < 1 || n_init_hist < 0 ||
      n_delay_tail < 0 || n_mods < 0 || n_nc < 0 ||
      (obs_mode != 0 && obs_mode != 1)) {
    PyErr_SetString(PyExc_ValueError, "Invalid integer dimensions in spec");
    return -1;
  }
  if (n_mods > 0 && m_addr == 0) {
    PyErr_SetString(PyExc_ValueError, "Modifiers pointer null for n_mods > 0");
    return -1;
  }
  sp->sizes = (cr_sizes_fn)(uintptr_t)fn_sz;
  sp->step_particles = (cr_step_particles_fn)(uintptr_t)fn_st;
  sp->contributions = (cr_contributions_fn)(uintptr_t)fn_ct;
  sp->gi_kernel = *(const cr_kernel_t *)(uintptr_t)k_addr;
  sp->coupling = *(const cr_coupling_t *)(uintptr_t)c_addr;
  sp->mods = (m_addr != 0) ? (const cr_modifier_t *)(uintptr_t)m_addr : NULL;
  sp->n_mods = n_mods;
  sp->S = S;
  sp->T = T;
  sp->P = P;
  sp->L_delay = L_d;
  sp->start_time = start_time;
  sp->n_init_hist = n_init_hist;
  sp->n_delay_tail = n_delay_tail;
  sp->obs_mode = obs_mode;

  if (!PyTuple_Check(in_bufs) || PyTuple_Size(in_bufs) != 10) {
    PyErr_SetString(PyExc_ValueError, "in_bufs must be a 10-tuple");
    return -1;
  }
  for (int i = 0; i < 10; ++i) {
    if (get_opt_buf(PyTuple_GET_ITEM(in_bufs, i), 0, &bufs[i]) != 0) {
      for (int j = 0; j < i; ++j) {
        rel_buf(&bufs[j]);
      }
      return -1;
    }
  }
  int32_t tr_rows = 0;
  int32_t st = sp->sizes(
      &sp->state_len, &tr_rows, &sp->gi_kernel, sp->n_mods, sp->mods, sp->S
  );
  if (st != CR_OK) {
    for (int i = 0; i < 10; ++i) rel_buf(&bufs[i]);
    PyErr_Format(
        PyExc_RuntimeError, "cr_recurrence_sizes failed with code %d", (int)st
    );
    return -1;
  }
  int bad = 0;
  if (obs_mode == 0) {
    bad |= check_req_buf(&bufs[0], (size_t)S * (size_t)T, "obs_cases");
  } else {
    bad |= check_req_buf(
        &bufs[1], (size_t)S * (size_t)L_d * (size_t)(n_delay_tail + T),
        "obs_tri"
    );
  }
  bad |= check_req_buf(&bufs[2], (size_t)S * (size_t)L_d, "delay_w");
  bad |= check_req_buf(&bufs[3], (size_t)S, "rho");
  bad |= check_opt_len(
      &bufs[4], (size_t)S * (size_t)(start_time + T - 1), "imports"
  );
  if (n_init_hist > 0) {
    bad |= check_req_buf(
        &bufs[5], (size_t)S * (size_t)n_init_hist, "init_hist"
    );
  }
  if (sp->state_len > 0) {
    bad |= check_opt_len(
        &bufs[6], (size_t)sp->state_len * (size_t)P, "init_state"
    );
  }
  bad |= check_opt_len(&bufs[7], (size_t)S * (size_t)P, "init_lrt");
  if (n_delay_tail > 0) {
    bad |= check_opt_len(
        &bufs[8], (size_t)S * (size_t)n_delay_tail * (size_t)P, "init_dtail"
    );
  }
  bad |= check_req_buf(&bufs[9], (size_t)S, "mu_log_r");
  if (bad != 0) {
    for (int i = 0; i < 10; ++i) rel_buf(&bufs[i]);
    return -1;
  }

  sp->obs_cases = bufs[0].active ? (const double *)bufs[0].view.buf : NULL;
  sp->obs_tri = bufs[1].active ? (const double *)bufs[1].view.buf : NULL;
  sp->delay_w = (const double *)bufs[2].view.buf;
  sp->rho = (const double *)bufs[3].view.buf;
  sp->imports = bufs[4].active ? (const double *)bufs[4].view.buf : NULL;
  sp->init_hist = bufs[5].active ? (const double *)bufs[5].view.buf : NULL;
  sp->init_state = bufs[6].active ? (const double *)bufs[6].view.buf : NULL;
  sp->init_lrt = bufs[7].active ? (const double *)bufs[7].view.buf : NULL;
  sp->init_dtail = bufs[8].active ? (const double *)bufs[8].view.buf : NULL;
  sp->mu_log_r = (const double *)bufs[9].view.buf;

  *n_nc_out = n_nc;
  *seed_out = (uint64_t)seed_ull;
  return 0;
}

static PyObject *py_smc_run(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *fn_ptrs, *spec_ints, *pf_params, *in_bufs, *out_bufs;
  if (!PyArg_ParseTuple(
          args, "OOOOO", &fn_ptrs, &spec_ints, &pf_params, &in_bufs, &out_bufs
      )) {
    return NULL;
  }
  double sigma_global, sigma_local, phi, disp, init_sd, ess_thresh;
  if (!PyArg_ParseTuple(
          pf_params, "dddddd",
          &sigma_global, &sigma_local, &phi, &disp, &init_sd, &ess_thresh
      )) {
    return NULL;
  }
  if (!PyTuple_Check(out_bufs) || PyTuple_Size(out_bufs) != 8) {
    PyErr_SetString(PyExc_ValueError, "out_bufs must have 8 elements");
    return NULL;
  }

  cr_pf_spec_t sp;
  int n_nc = 0;
  uint64_t seed = 0;
  py_buf_t in_b[10];
  py_buf_t out_b[8];
  for (int i = 0; i < 8; ++i) {
    out_b[i].active = 0;
  }
  if (parse_pf_common(fn_ptrs, spec_ints, in_bufs, &sp, &n_nc, &seed, in_b) !=
      0) {
    return NULL;
  }
  sp.ess_thresh = ess_thresh;

  for (int i = 0; i < 8; ++i) {
    if (get_opt_buf(PyTuple_GET_ITEM(out_bufs, i), 1, &out_b[i]) != 0) {
      for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
      for (int j = 0; j < i; ++j) rel_buf(&out_b[j]);
      return NULL;
    }
  }
  size_t stp = (size_t)sp.S * (size_t)sp.T * (size_t)sp.P;
  int obad = 0;
  obad |= check_req_buf(&out_b[1], stp, "rt_draws");
  obad |= check_req_buf(&out_b[2], stp, "inf_draws");
  obad |= check_req_buf(&out_b[3], stp, "rep_draws");
  obad |= check_opt_len(&out_b[0], (size_t)sp.T, "ess");
  if (n_nc > 0) {
    int32_t d_nc = (n_nc < sp.P) ? n_nc : sp.P;
    obad |= check_req_buf(
        &out_b[4], (size_t)sp.S * (size_t)sp.T * (size_t)d_nc, "nowcast_draws"
    );
  }
  if (sp.state_len > 0) {
    obad |= check_opt_len(
        &out_b[5], (size_t)sp.state_len * (size_t)sp.P, "final_state"
    );
  }
  obad |= check_opt_len(&out_b[6], (size_t)sp.S * (size_t)sp.P, "final_lrt");
  int32_t tot_len_pf = sp.n_delay_tail + sp.T;
  int32_t keep_tail_pf =
      (sp.L_delay - 1 < tot_len_pf) ? (sp.L_delay - 1) : tot_len_pf;
  if (keep_tail_pf > 0) {
    obad |= check_opt_len(
        &out_b[7],
        (size_t)sp.S * (size_t)keep_tail_pf * (size_t)sp.P,
        "final_dtail"
    );
  }
  if (obad != 0) {
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 8; ++j) rel_buf(&out_b[j]);
    return NULL;
  }

  pf_work_t w;
  if (alloc_pf_work(&sp, 1, &w) != 0) {
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 8; ++j) rel_buf(&out_b[j]);
    return NULL;
  }
  for (int32_t p = 0; p < sp.P; ++p) {
    w.disp_per_p[p] = disp;
  }

  cr_rng_t rng;
  rng_seed(&rng, seed);

  double ll = cr_pf_eval(
      &rng, &sp, sigma_global, sigma_local, phi, disp, init_sd,
      w.state_cur, w.state_tmp, w.lrt_cur, w.lrt_tmp, w.rt_step, w.y_step,
      w.inf_buf, w.inf_tmp, w.log_w, w.norm_w, w.anc_step, w.anc_mat,
      w.lrt_all, w.ess_vec, 1
  );
  if (!isfinite(ll)) {
    free_pf_work(&w);
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 8; ++j) rel_buf(&out_b[j]);
    PyErr_SetString(
        PyExc_RuntimeError,
        "Particle filter produced non-finite marginal likelihood"
    );
    return NULL;
  }

  trace_pf_slice(
      &sp, 0, sp.P, w.inf_buf, w.lrt_all, w.anc_mat,
      (double *)out_b[1].view.buf,
      (double *)out_b[2].view.buf,
      (double *)out_b[3].view.buf
  );
  double *nc_ptr = out_b[4].active ? (double *)out_b[4].view.buf : NULL;
  int nc_rc = build_nowcast_draws(&rng, &sp, w.disp_per_p, n_nc, w.inf_buf, nc_ptr);
  if (nc_rc != 0) {
    free_pf_work(&w);
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 8; ++j) rel_buf(&out_b[j]);
    PyErr_SetString(PyExc_RuntimeError, "Failed to draw reporting nowcasts");
    return NULL;
  }
  pack_terminal(
      &sp, w.state_cur, w.lrt_cur, w.inf_buf, w.ess_vec,
      out_b[0].active ? (double *)out_b[0].view.buf : NULL,
      out_b[5].active ? (double *)out_b[5].view.buf : NULL,
      out_b[6].active ? (double *)out_b[6].view.buf : NULL,
      out_b[7].active ? (double *)out_b[7].view.buf : NULL
  );

  free_pf_work(&w);
  for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
  for (int j = 0; j < 8; ++j) rel_buf(&out_b[j]);
  return PyFloat_FromDouble(ll);
}

static PyObject *py_smc2_run(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *fn_ptrs, *spec_ints, *smc2_params, *in_bufs, *out_bufs;
  if (!PyArg_ParseTuple(
          args, "OOOOO", &fn_ptrs, &spec_ints, &smc2_params, &in_bufs,
          &out_bufs
      )) {
    return NULL;
  }
  int M, n_rejuv, P_max;
  PyObject *o_th_init, *o_th_lo, *o_th_hi, *o_prop;
  double init_sd, ess_thresh, min_acc;
  if (!PyArg_ParseTuple(
          smc2_params, "iiOOOOddid",
          &M, &n_rejuv, &o_th_init, &o_th_lo, &o_th_hi, &o_prop,
          &init_sd, &ess_thresh, &P_max, &min_acc
      )) {
    return NULL;
  }
  if (M < 1 || n_rejuv < 0) {
    PyErr_SetString(PyExc_ValueError, "M >= 1 and n_rejuv >= 0 required");
    return NULL;
  }
  if (!PyTuple_Check(out_bufs) || PyTuple_Size(out_bufs) != 10) {
    PyErr_SetString(PyExc_ValueError, "out_bufs must have 10 elements");
    return NULL;
  }

  cr_pf_spec_t sp;
  int n_nc = 0;
  uint64_t seed = 0;
  py_buf_t in_b[10];
  py_buf_t th_b[4];
  py_buf_t out_b[10];
  for (int i = 0; i < 4; ++i) th_b[i].active = 0;
  for (int i = 0; i < 10; ++i) out_b[i].active = 0;

  if (parse_pf_common(fn_ptrs, spec_ints, in_bufs, &sp, &n_nc, &seed, in_b) !=
      0) {
    return NULL;
  }
  if (P_max < sp.P) {
    P_max = sp.P;
  }
  sp.ess_thresh = ess_thresh;

  PyObject *th_objs[4] = {o_th_init, o_th_lo, o_th_hi, o_prop};
  for (int i = 0; i < 4; ++i) {
    if (get_opt_buf(th_objs[i], 0, &th_b[i]) != 0) {
      for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
      for (int j = 0; j < i; ++j) rel_buf(&th_b[j]);
      return NULL;
    }
  }
  for (int i = 0; i < 10; ++i) {
    if (get_opt_buf(PyTuple_GET_ITEM(out_bufs, i), 1, &out_b[i]) != 0) {
      for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
      for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
      for (int j = 0; j < i; ++j) rel_buf(&out_b[j]);
      return NULL;
    }
  }
  size_t stp_max = (size_t)sp.S * (size_t)sp.T * (size_t)P_max;
  int s2bad = 0;
  s2bad |= check_req_buf(&th_b[0], 4 * (size_t)M, "th_init");
  s2bad |= check_req_buf(&th_b[1], 4, "th_lo");
  s2bad |= check_req_buf(&th_b[2], 4, "th_hi");
  s2bad |= check_req_buf(&th_b[3], 4, "prop_sd");
  s2bad |= check_req_buf(&out_b[1], stp_max, "rt_draws");
  s2bad |= check_req_buf(&out_b[2], stp_max, "inf_draws");
  s2bad |= check_req_buf(&out_b[3], stp_max, "rep_draws");
  s2bad |= check_req_buf(&out_b[8], 4 * (size_t)M, "theta_out");
  s2bad |= check_req_buf(&out_b[9], (size_t)M, "ll_m_out");
  s2bad |= check_opt_len(&out_b[0], (size_t)sp.T, "ess");
  if (n_nc > 0) {
    int32_t d_nc = (n_nc < P_max) ? n_nc : P_max;
    s2bad |= check_req_buf(
        &out_b[4], (size_t)sp.S * (size_t)sp.T * (size_t)d_nc, "nowcast_draws"
    );
  }
  if (sp.state_len > 0) {
    s2bad |= check_opt_len(
        &out_b[5], (size_t)sp.state_len * (size_t)P_max, "final_state"
    );
  }
  s2bad |= check_opt_len(&out_b[6], (size_t)sp.S * (size_t)P_max, "final_lrt");
  int32_t tot_len_s2 = sp.n_delay_tail + sp.T;
  int32_t keep_tail_s2 =
      (sp.L_delay - 1 < tot_len_s2) ? (sp.L_delay - 1) : tot_len_s2;
  if (keep_tail_s2 > 0) {
    s2bad |= check_opt_len(
        &out_b[7],
        (size_t)sp.S * (size_t)keep_tail_s2 * (size_t)P_max,
        "final_dtail"
    );
  }
  if (s2bad != 0) {
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
    for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
    return NULL;
  }

  int32_t P_cur = sp.P;
  sp.P = P_max;
  pf_work_t w;
  if (alloc_pf_work(&sp, 1, &w) != 0) {
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
    for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
    return NULL;
  }
  sp.P = P_cur;

  const double *th_init = (const double *)th_b[0].view.buf;
  const double *th_lo = (const double *)th_b[1].view.buf;
  const double *th_hi = (const double *)th_b[2].view.buf;
  const double *prop_sd = (const double *)th_b[3].view.buf;
  double *theta = (double *)out_b[8].view.buf;
  double *ll_m = (double *)out_b[9].view.buf;

  size_t st_n_max = (size_t)sp.state_len * (size_t)P_max;
  size_t sp_n_max = (size_t)sp.S * (size_t)P_max;
  size_t ib_stride = (size_t)sp.S * (size_t)(sp.n_delay_tail + sp.T);
  size_t ib_n_max = ib_stride * (size_t)P_max;

  double *theta_tmp = (double *)calloc(4 * (size_t)M, sizeof(double));
  double *ll_tmp = (double *)calloc((size_t)M, sizeof(double));
  double *new_ll = (double *)calloc((size_t)M, sizeof(double));
  double *ex_lw = (double *)calloc((size_t)M, sizeof(double));
  double *ex_w = (double *)calloc((size_t)M, sizeof(double));
  double *w_m = (double *)calloc((size_t)M, sizeof(double));
  int32_t *anc_m = (int32_t *)calloc((size_t)M, sizeof(int32_t));
  double *ess_comp = (double *)calloc(sp.T > 0 ? (size_t)sp.T : 1, sizeof(double));
  double *state_comp = (double *)calloc(st_n_max > 0 ? st_n_max : 1, sizeof(double));
  double *lrt_comp = (double *)calloc(sp_n_max > 0 ? sp_n_max : 1, sizeof(double));
  double *inf_comp = (double *)calloc(ib_n_max > 0 ? ib_n_max : 1, sizeof(double));

  if (!theta_tmp || !ll_tmp || !new_ll || !ex_lw || !ex_w || !w_m || !anc_m ||
      !ess_comp || !state_comp || !lrt_comp || !inf_comp) {
    free(theta_tmp); free(ll_tmp); free(new_ll); free(ex_lw); free(ex_w);
    free(w_m); free(anc_m);
    free(ess_comp); free(state_comp); free(lrt_comp); free(inf_comp);
    free_pf_work(&w);
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
    for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
    return PyErr_NoMemory();
  }

  memcpy(theta, th_init, 4 * (size_t)M * sizeof(double));
  double eff_prop[4];
  for (int j = 0; j < 4; ++j) {
    eff_prop[j] = (th_hi[j] > th_lo[j]) ? prop_sd[j] : 0.0;
  }

  cr_rng_t rng;
  rng_seed(&rng, seed);

  double max_ll = -INFINITY;
  for (int32_t m = 0; m < M; ++m) {
    const double *tm = theta + 4 * m;
    double lp = prior_logpdf(tm, th_lo, th_hi);
    if (!isfinite(lp)) {
      ll_m[m] = -INFINITY;
      continue;
    }
    ll_m[m] = lp + cr_pf_eval(
        &rng, &sp, tm[0], tm[1], tm[2], tm[3], init_sd,
        w.state_cur, w.state_tmp, w.lrt_cur, w.lrt_tmp, w.rt_step, w.y_step,
        w.inf_buf, w.inf_tmp, w.log_w, w.norm_w, w.anc_step, NULL, NULL, NULL,
        0
    );
    if (ll_m[m] > max_ll) {
      max_ll = ll_m[m];
    }
  }
  if (!isfinite(max_ll)) {
    free(theta_tmp); free(ll_tmp); free(new_ll); free(ex_lw); free(ex_w);
    free(w_m); free(anc_m);
    free(ess_comp); free(state_comp); free(lrt_comp); free(inf_comp);
    free_pf_work(&w);
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
    for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
    PyErr_SetString(
        PyExc_RuntimeError,
        "All SMC2 parameter particles produced non-finite likelihood"
    );
    return NULL;
  }

  double sum_w = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    w_m[m] = isfinite(ll_m[m]) ? exp(ll_m[m] - max_ll) : 0.0;
    sum_w += w_m[m];
  }
  double log_ev = max_ll + log(sum_w / (double)M);
  double sum_sq = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    w_m[m] /= sum_w;
    sum_sq += w_m[m] * w_m[m];
  }
  double outer_ess = 1.0 / sum_sq;

  systematic_resample(&rng, M, w_m, anc_m);
  for (int32_t m = 0; m < M; ++m) {
    int32_t a = anc_m[m];
    memcpy(theta_tmp + 4 * m, theta + 4 * a, 4 * sizeof(double));
    ll_tmp[m] = ll_m[a];
  }
  memcpy(theta, theta_tmp, 4 * (size_t)M * sizeof(double));
  memcpy(ll_m, ll_tmp, (size_t)M * sizeof(double));

  int32_t n_acc = 0;
  int32_t n_prop = 0;
  int32_t n_expansions = 0;
  int any_free = 0;
  for (int j = 0; j < 4; ++j) {
    if (eff_prop[j] > 0.0) {
      any_free = 1;
    }
  }
  int32_t sweep_limit = n_rejuv;
  for (int32_t step = 0; step < sweep_limit && any_free; ++step) {
    int32_t step_acc = 0;
    int32_t step_prop = 0;
    for (int32_t m = 0; m < M; ++m) {
      double cand[4];
      for (int j = 0; j < 4; ++j) {
        cand[j] = theta[4 * m + j] +
            ((eff_prop[j] > 0.0) ? eff_prop[j] * rng_norm(&rng) : 0.0);
      }
      ++n_prop;
      ++step_prop;
      double lp = prior_logpdf(cand, th_lo, th_hi);
      if (!isfinite(lp)) {
        continue;
      }
      double cand_ll = lp + cr_pf_eval(
          &rng, &sp, cand[0], cand[1], cand[2], cand[3], init_sd,
          w.state_cur, w.state_tmp, w.lrt_cur, w.lrt_tmp, w.rt_step, w.y_step,
          w.inf_buf, w.inf_tmp, w.log_w, w.norm_w, w.anc_step, NULL, NULL,
          NULL, 0
      );
      if (isfinite(cand_ll) && log(rng_unif(&rng)) < (cand_ll - ll_m[m])) {
        memcpy(theta + 4 * m, cand, 4 * sizeof(double));
        ll_m[m] = cand_ll;
        ++n_acc;
        ++step_acc;
      }
    }
    if (step_prop > 0 && ((double)step_acc / (double)step_prop) < min_acc &&
        sp.P < P_max && n_expansions < 10) {
      int32_t P_next = (sp.P <= P_max / 2) ? (sp.P * 2) : P_max;
      sp.P = P_next;
      double max_ex = -INFINITY;
      for (int32_t m = 0; m < M; ++m) {
        const double *tm = theta + 4 * m;
        double lp = prior_logpdf(tm, th_lo, th_hi);
        if (!isfinite(lp)) {
          new_ll[m] = -INFINITY;
          ex_lw[m] = -INFINITY;
          continue;
        }
        double nll = lp + cr_pf_eval(
            &rng, &sp, tm[0], tm[1], tm[2], tm[3], init_sd,
            w.state_cur, w.state_tmp, w.lrt_cur, w.lrt_tmp, w.rt_step,
            w.y_step, w.inf_buf, w.inf_tmp, w.log_w, w.norm_w, w.anc_step,
            NULL, NULL, NULL, 0
        );
        new_ll[m] = nll;
        double diff =
            (isfinite(nll) && isfinite(ll_m[m])) ? (nll - ll_m[m]) : -INFINITY;
        ex_lw[m] = diff;
        if (diff > max_ex) {
          max_ex = diff;
        }
      }
      if (isfinite(max_ex)) {
        double sum_ex = 0.0;
        for (int32_t m = 0; m < M; ++m) {
          ex_w[m] = isfinite(ex_lw[m]) ? exp(ex_lw[m] - max_ex) : 0.0;
          sum_ex += ex_w[m];
        }
        if (sum_ex > 0.0 && isfinite(sum_ex)) {
          log_ev += max_ex + log(sum_ex / (double)M);
          double ex_sq = 0.0;
          for (int32_t m = 0; m < M; ++m) {
            ex_w[m] /= sum_ex;
            ex_sq += ex_w[m] * ex_w[m];
          }
          outer_ess = 1.0 / ex_sq;
          systematic_resample(&rng, M, ex_w, anc_m);
          for (int32_t m = 0; m < M; ++m) {
            int32_t a = anc_m[m];
            memcpy(theta_tmp + 4 * m, theta + 4 * a, 4 * sizeof(double));
            ll_tmp[m] = new_ll[a];
          }
          memcpy(theta, theta_tmp, 4 * (size_t)M * sizeof(double));
          memcpy(ll_m, ll_tmp, (size_t)M * sizeof(double));
          P_cur = P_next;
          ++n_expansions;
          if (step + 1 == sweep_limit) {
            ++sweep_limit;
          }
        } else {
          sp.P = P_cur;
        }
      } else {
        sp.P = P_cur;
      }
    }
  }

  int32_t K_sub = (M < 16) ? M : 16;
  if (K_sub > sp.P) {
    K_sub = sp.P;
  }
  double ref_ll_sum = 0.0;
  int32_t ref_ll_n = 0;
  for (int32_t g = 0; g < K_sub; ++g) {
    int32_t p_lo = (int32_t)(((int64_t)g * sp.P) / K_sub);
    int32_t p_hi = (int32_t)(((int64_t)(g + 1) * sp.P) / K_sub);
    if (p_lo >= p_hi) {
      continue;
    }
    int32_t m_idx = (int32_t)(((int64_t)g * M) / K_sub);
    const double *tm = theta + 4 * m_idx;
    double sub_ll = cr_pf_eval(
        &rng, &sp, tm[0], tm[1], tm[2], tm[3], init_sd,
        w.state_cur, w.state_tmp, w.lrt_cur, w.lrt_tmp, w.rt_step, w.y_step,
        w.inf_buf, w.inf_tmp, w.log_w, w.norm_w, w.anc_step, w.anc_mat,
        w.lrt_all, w.ess_vec, 1
    );
    if (!isfinite(sub_ll)) {
      sub_ll = cr_pf_eval(
          &rng, &sp, tm[0], tm[1], tm[2], tm[3], init_sd,
          w.state_cur, w.state_tmp, w.lrt_cur, w.lrt_tmp, w.rt_step, w.y_step,
          w.inf_buf, w.inf_tmp, w.log_w, w.norm_w, w.anc_step, w.anc_mat,
          w.lrt_all, w.ess_vec, 1
      );
    }
    if (!isfinite(sub_ll)) {
      free(theta_tmp); free(ll_tmp); free(new_ll); free(ex_lw); free(ex_w);
      free(w_m); free(anc_m);
      free(ess_comp); free(state_comp); free(lrt_comp); free(inf_comp);
      free_pf_work(&w);
      for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
      for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
      for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
      PyErr_SetString(
          PyExc_RuntimeError,
          "SMC2 trajectory reconstruction produced non-finite likelihood"
      );
      return NULL;
    }
    ref_ll_sum += sub_ll;
    ++ref_ll_n;
    int32_t n_slice = p_hi - p_lo;
    if (sp.state_len > 0) {
      memcpy(
          state_comp + (size_t)p_lo * (size_t)sp.state_len,
          w.state_cur + (size_t)p_lo * (size_t)sp.state_len,
          (size_t)n_slice * (size_t)sp.state_len * sizeof(double)
      );
    }
    memcpy(
        lrt_comp + (size_t)p_lo * (size_t)sp.S,
        w.lrt_cur + (size_t)p_lo * (size_t)sp.S,
        (size_t)n_slice * (size_t)sp.S * sizeof(double)
    );
    memcpy(
        inf_comp + (size_t)p_lo * ib_stride,
        w.inf_buf + (size_t)p_lo * ib_stride,
        (size_t)n_slice * ib_stride * sizeof(double)
    );
    for (int32_t p = p_lo; p < p_hi; ++p) {
      w.disp_per_p[p] = tm[3];
    }
    double w_slice = (double)n_slice / (double)sp.P;
    for (int32_t t = 0; t < sp.T; ++t) {
      ess_comp[t] += w_slice * w.ess_vec[t];
    }
    trace_pf_slice(
        &sp, p_lo, p_hi, w.inf_buf, w.lrt_all, w.anc_mat,
        (double *)out_b[1].view.buf,
        (double *)out_b[2].view.buf,
        (double *)out_b[3].view.buf
    );
  }

  double *nc_ptr = out_b[4].active ? (double *)out_b[4].view.buf : NULL;
  int nc_rc = build_nowcast_draws(&rng, &sp, w.disp_per_p, n_nc, inf_comp, nc_ptr);
  if (nc_rc != 0) {
    free(theta_tmp); free(ll_tmp); free(new_ll); free(ex_lw); free(ex_w);
    free(w_m); free(anc_m);
    free(ess_comp); free(state_comp); free(lrt_comp); free(inf_comp);
    free_pf_work(&w);
    for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
    for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
    for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
    PyErr_SetString(PyExc_RuntimeError, "Failed to draw reporting nowcasts");
    return NULL;
  }

  pack_terminal(
      &sp, state_comp, lrt_comp, inf_comp, ess_comp,
      out_b[0].active ? (double *)out_b[0].view.buf : NULL,
      out_b[5].active ? (double *)out_b[5].view.buf : NULL,
      out_b[6].active ? (double *)out_b[6].view.buf : NULL,
      out_b[7].active ? (double *)out_b[7].view.buf : NULL
  );

  double ref_ll = (ref_ll_n > 0) ? (ref_ll_sum / (double)ref_ll_n) : log_ev;
  double acc_rate = (n_prop > 0) ? ((double)n_acc / (double)n_prop) : NAN;

  free(theta_tmp); free(ll_tmp); free(new_ll); free(ex_lw); free(ex_w);
  free(w_m); free(anc_m);
  free(ess_comp); free(state_comp); free(lrt_comp); free(inf_comp);
  free_pf_work(&w);
  for (int j = 0; j < 10; ++j) rel_buf(&in_b[j]);
  for (int j = 0; j < 4; ++j) rel_buf(&th_b[j]);
  for (int j = 0; j < 10; ++j) rel_buf(&out_b[j]);
  return Py_BuildValue(
      "(ddddii)", ref_ll, log_ev, outer_ess, acc_rate, (int)sp.P,
      (int)n_expansions
  );
}

static PyMethodDef SmcMethods[] = {
    {"smc_run", py_smc_run, METH_VARARGS, "Run C sequential Monte Carlo filter"},
    {"smc2_run", py_smc2_run, METH_VARARGS, "Run C SMC2 parameter+state filter"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef smcmodule = {
    PyModuleDef_HEAD_INIT,
    "_smc",
    "Compiled C99 SMC and SMC2 engine for composablerecurrences.",
    -1,
    SmcMethods
};

PyMODINIT_FUNC PyInit__smc(void) {
  return PyModule_Create(&smcmodule);
}
