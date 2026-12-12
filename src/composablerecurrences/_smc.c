#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

#include "composablerecurrences.h"

typedef int32_t (*cr_compose_delays_fn)(
    double *, const double *, const int32_t *, int32_t, int32_t
);
typedef int32_t (*cr_smc_run_fn)(const cr_smc_spec_t *, cr_smc_out_t *);
typedef int32_t (*cr_smc2_run_fn)(const cr_smc2_spec_t *, cr_smc2_out_t *);
typedef int32_t (*cr_recurrence_simple_fn)(
    double *, const double *, int32_t, const double *, const double *,
    const double *, const double *, int32_t, int32_t, int32_t
);
typedef int32_t (*cr_recurrence_depletion_fn)(
    double *, double *, const double *, int32_t, const double *,
    const double *, int32_t, int32_t, double, const double *,
    const double *, const double *, int32_t, int32_t, int32_t
);
typedef int32_t (*cr_convolve_fn)(
    double *, const double *, const cr_kernel_t *, const cr_param_t *,
    const double *, int32_t, int32_t, int32_t, int32_t, int32_t
);
typedef int32_t (*cr_contributions_fn)(
    double *, const double *, int32_t, const cr_kernel_t *,
    const cr_param_t *, const double *, int32_t, int32_t, int32_t,
    int32_t, int32_t
);
typedef int32_t (*cr_step_particles_fn)(
    double *, double *, double *, double *, const cr_kernel_t *,
    const cr_coupling_t *, int32_t, const cr_modifier_t *,
    const cr_param_t *, const cr_param_t *, const double *, int32_t,
    int32_t, const double *, int32_t, int32_t, int32_t, int32_t
);

static struct {
    int ready;
    cr_compose_delays_fn compose_delays;
    cr_smc_run_fn smc_run;
    cr_smc2_run_fn smc2_run;
    cr_recurrence_simple_fn recurrence_simple;
    cr_recurrence_depletion_fn recurrence_depletion;
    cr_convolve_fn convolve;
    cr_contributions_fn contributions;
    cr_step_particles_fn step_particles;
} g_api = {0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};

typedef struct {
    Py_buffer views[32];
    int count;
} buf_pool_t;

static void pool_release(buf_pool_t *pool) {
    for (int i = 0; i < pool->count; ++i) {
        PyBuffer_Release(&pool->views[i]);
    }
    pool->count = 0;
}

static int parse_i32(PyObject *obj, int32_t *out) {
    long long val = PyLong_AsLongLong(obj);
    if (val == -1 && PyErr_Occurred()) {
        return -1;
    }
    if (val < (long long)INT32_MIN || val > (long long)INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Integer out of int32 range");
        return -1;
    }
    *out = (int32_t)val;
    return 0;
}

static int parse_u64(PyObject *obj, uint64_t *out) {
    unsigned long long val = PyLong_AsUnsignedLongLong(obj);
    if (val == (unsigned long long)-1 && PyErr_Occurred()) {
        return -1;
    }
    *out = (uint64_t)val;
    return 0;
}

static int parse_f64(PyObject *obj, double *out) {
    double val = PyFloat_AsDouble(obj);
    if (val == -1.0 && PyErr_Occurred()) {
        return -1;
    }
    *out = val;
    return 0;
}

static int parse_ptr(PyObject *obj, int required, const void **out) {
    void *ptr = PyLong_AsVoidPtr(obj);
    if (ptr == NULL && PyErr_Occurred()) {
        return -1;
    }
    if (required && ptr == NULL) {
        PyErr_SetString(PyExc_ValueError, "Required pointer argument is NULL");
        return -1;
    }
    *out = ptr;
    return 0;
}

static int pool_get_f64(
    buf_pool_t *pool,
    PyObject *obj,
    int writable,
    int required,
    Py_ssize_t min_elems,
    double **out_ptr,
    Py_ssize_t *out_len
) {
    if (obj == Py_None) {
        if (required) {
            PyErr_SetString(PyExc_ValueError, "Required buffer argument is None");
            return -1;
        }
        *out_ptr = NULL;
        if (out_len != NULL) {
            *out_len = 0;
        }
        return 0;
    }
    if (pool->count >= 32) {
        PyErr_SetString(PyExc_RuntimeError, "Buffer pool capacity exceeded");
        return -1;
    }
    int flags = PyBUF_F_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    Py_buffer *v = &pool->views[pool->count];
    if (PyObject_GetBuffer(obj, v, flags) != 0) {
        return -1;
    }
    pool->count += 1;
    if (v->ndim < 1 || v->itemsize != (Py_ssize_t)sizeof(double) ||
        v->format == NULL || v->format[0] != 'd' || v->format[1] != '\0') {
        PyErr_SetString(
            PyExc_TypeError, "Buffer must be Fortran-contiguous float64"
        );
        return -1;
    }
    Py_ssize_t n_elems = v->len / (Py_ssize_t)sizeof(double);
    if (n_elems < min_elems) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer too small: got %zd float64 elements, need %zd",
            n_elems,
            min_elems
        );
        return -1;
    }
    *out_ptr = (double *)v->buf;
    if (out_len != NULL) {
        *out_len = n_elems;
    }
    return 0;
}

static int pool_get_i32(
    buf_pool_t *pool,
    PyObject *obj,
    Py_ssize_t min_elems,
    const int32_t **out_ptr
) {
    if (pool->count >= 32) {
        PyErr_SetString(PyExc_RuntimeError, "Buffer pool capacity exceeded");
        return -1;
    }
    Py_buffer *v = &pool->views[pool->count];
    if (PyObject_GetBuffer(obj, v, PyBUF_F_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        return -1;
    }
    pool->count += 1;
    if (v->ndim < 1 || v->itemsize != 4 || v->format == NULL ||
        (v->format[0] != 'i' && v->format[0] != 'l') ||
        v->format[1] != '\0') {
        PyErr_SetString(
            PyExc_TypeError, "Buffer must be contiguous int32"
        );
        return -1;
    }
    Py_ssize_t n_elems = v->len / 4;
    if (n_elems < min_elems) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer too small: got %zd int32 elements, need %zd",
            n_elems,
            min_elems
        );
        return -1;
    }
    *out_ptr = (const int32_t *)v->buf;
    return 0;
}

static int check_api_ready(void) {
    if (!g_api.ready) {
        PyErr_SetString(
            PyExc_RuntimeError,
            "libcomposablerecurrences API not initialized; call get_lib() first"
        );
        return -1;
    }
    return 0;
}

static int check_cr_status(int32_t st, const char *where) {
    if (st == CR_OK) {
        return 0;
    }
    const char *msg = "unknown status";
    if (st == CR_ERR_NULL_PTR) {
        msg = "unexpected null pointer (CR_ERR_NULL_PTR)";
    } else if (st == CR_ERR_INVALID_DIM) {
        msg = "invalid dimension or time range (CR_ERR_INVALID_DIM)";
    } else if (st == CR_ERR_INVALID_ARG) {
        msg = "invalid argument or option (CR_ERR_INVALID_ARG)";
    } else if (st == CR_ERR_RUNTIME) {
        msg = "runtime evaluation failure (CR_ERR_RUNTIME)";
    }
    PyErr_Format(PyExc_RuntimeError, "%s failed: %s", where, msg);
    return -1;
}

static void *lookup_ptr(PyObject *dict, const char *name) {
    PyObject *val = PyDict_GetItemString(dict, name);
    if (val == NULL) {
        PyErr_Format(PyExc_KeyError, "Missing API pointer for '%s'", name);
        return NULL;
    }
    void *ptr = PyLong_AsVoidPtr(val);
    if (ptr == NULL && !PyErr_Occurred()) {
        PyErr_Format(PyExc_ValueError, "Null API pointer for '%s'", name);
        return NULL;
    }
    return ptr;
}

static PyObject *py_init_api(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (nargs != 1 || !PyDict_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "init_api(ptr_dict) expects one dict");
        return NULL;
    }
    PyObject *d = args[0];
    void *p0 = lookup_ptr(d, "cr_compose_delays");
    void *p1 = p0 ? lookup_ptr(d, "cr_smc_run") : NULL;
    void *p2 = p1 ? lookup_ptr(d, "cr_smc2_run") : NULL;
    void *p3 = p2 ? lookup_ptr(d, "cr_recurrence_simple") : NULL;
    void *p4 = p3 ? lookup_ptr(d, "cr_recurrence_depletion") : NULL;
    void *p5 = p4 ? lookup_ptr(d, "cr_convolve") : NULL;
    void *p6 = p5 ? lookup_ptr(d, "cr_contributions") : NULL;
    void *p7 = p6 ? lookup_ptr(d, "cr_recurrence_step_particles") : NULL;
    if (p7 == NULL) {
        return NULL;
    }
    g_api.compose_delays = (cr_compose_delays_fn)p0;
    g_api.smc_run = (cr_smc_run_fn)p1;
    g_api.smc2_run = (cr_smc2_run_fn)p2;
    g_api.recurrence_simple = (cr_recurrence_simple_fn)p3;
    g_api.recurrence_depletion = (cr_recurrence_depletion_fn)p4;
    g_api.convolve = (cr_convolve_fn)p5;
    g_api.contributions = (cr_contributions_fn)p6;
    g_api.step_particles = (cr_step_particles_fn)p7;
    g_api.ready = 1;
    Py_RETURN_NONE;
}

static PyObject *py_compose_delays(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 5) {
        PyErr_SetString(
            PyExc_TypeError,
            "compose_delays(out, delays, lens, n_delays, n_strata) takes 5 args"
        );
        return NULL;
    }
    int32_t n_delays = 0, n_strata = 0;
    if (parse_i32(args[3], &n_delays) != 0 ||
        parse_i32(args[4], &n_strata) != 0) {
        return NULL;
    }
    if (n_delays < 1 || n_strata < 1) {
        PyErr_SetString(PyExc_ValueError, "n_delays and n_strata must be >= 1");
        return NULL;
    }
    buf_pool_t pool;
    pool.count = 0;
    const int32_t *lens = NULL;
    if (pool_get_i32(&pool, args[2], (Py_ssize_t)n_delays, &lens) != 0) {
        pool_release(&pool);
        return NULL;
    }
    Py_ssize_t tot_in = 0;
    for (int32_t i = 0; i < n_delays; ++i) {
        if (lens[i] < 1) {
            pool_release(&pool);
            PyErr_SetString(PyExc_ValueError, "Each delay length must be >= 1");
            return NULL;
        }
        tot_in += (Py_ssize_t)lens[i];
    }
    Py_ssize_t out_len = tot_in - (Py_ssize_t)n_delays + 1;
    double *out_ptr = NULL;
    double *delays_ptr = NULL;
    if (pool_get_f64(
            &pool, args[0], 1, 1, (Py_ssize_t)n_strata * out_len, &out_ptr, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, args[1], 0, 1, (Py_ssize_t)n_strata * tot_in, &delays_ptr,
            NULL
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.compose_delays(out_ptr, delays_ptr, lens, n_delays, n_strata);
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_compose_delays") != 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_recurrence_simple(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 9) {
        PyErr_SetString(PyExc_TypeError, "recurrence_simple takes 9 arguments");
        return NULL;
    }
    int32_t n_hist = 0, n_strata = 0, n_times = 0;
    if (parse_i32(args[6], &n_hist) != 0 ||
        parse_i32(args[7], &n_strata) != 0 ||
        parse_i32(args[8], &n_times) != 0) {
        return NULL;
    }
    if (n_strata < 1 || n_times < 1 || n_hist < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid recurrence_simple dims");
        return NULL;
    }
    Py_ssize_t st_len = (Py_ssize_t)n_strata * (Py_ssize_t)n_times;
    buf_pool_t pool;
    pool.count = 0;
    double *out = NULL, *gi = NULL, *coup = NULL, *rt = NULL;
    double *add = NULL, *hist = NULL;
    Py_ssize_t n_lags = 0;
    if (pool_get_f64(&pool, args[0], 1, 1, st_len, &out, NULL) != 0 ||
        pool_get_f64(&pool, args[1], 0, 1, 1, &gi, &n_lags) != 0 ||
        pool_get_f64(
            &pool, args[2], 0, 0, (Py_ssize_t)n_strata * n_strata, &coup, NULL
        ) != 0 ||
        pool_get_f64(&pool, args[3], 0, 1, st_len, &rt, NULL) != 0 ||
        pool_get_f64(&pool, args[4], 0, 0, st_len, &add, NULL) != 0 ||
        pool_get_f64(
            &pool, args[5], 0, 0, (Py_ssize_t)n_strata * n_hist, &hist, NULL
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.recurrence_simple(
        out, gi, (int32_t)n_lags, coup, rt, add, hist, n_hist, n_strata, n_times
    );
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_recurrence_simple") != 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_recurrence_depletion(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 14) {
        PyErr_SetString(
            PyExc_TypeError, "recurrence_depletion takes 14 arguments"
        );
        return NULL;
    }
    int32_t pop_ps = 0, draw_form = 0, n_hist = 0, n_strata = 0, n_times = 0;
    double form_param = 0.0;
    if (parse_i32(args[5], &pop_ps) != 0 ||
        parse_i32(args[6], &draw_form) != 0 ||
        parse_f64(args[7], &form_param) != 0 ||
        parse_i32(args[11], &n_hist) != 0 ||
        parse_i32(args[12], &n_strata) != 0 ||
        parse_i32(args[13], &n_times) != 0) {
        return NULL;
    }
    if (n_strata < 1 || n_times < 1 || n_hist < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid recurrence_depletion dims");
        return NULL;
    }
    Py_ssize_t st_len = (Py_ssize_t)n_strata * (Py_ssize_t)n_times;
    buf_pool_t pool;
    pool.count = 0;
    double *out = NULL, *fpool = NULL, *gi = NULL, *coup = NULL, *pop = NULL;
    double *rt = NULL, *add = NULL, *hist = NULL;
    Py_ssize_t n_lags = 0;
    if (pool_get_f64(&pool, args[0], 1, 1, st_len, &out, NULL) != 0 ||
        pool_get_f64(&pool, args[1], 1, 0, n_strata, &fpool, NULL) != 0 ||
        pool_get_f64(&pool, args[2], 0, 1, 1, &gi, &n_lags) != 0 ||
        pool_get_f64(
            &pool, args[3], 0, 0, (Py_ssize_t)n_strata * n_strata, &coup, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, args[4], 0, 1, pop_ps ? n_strata : 1, &pop, NULL
        ) != 0 ||
        pool_get_f64(&pool, args[8], 0, 1, st_len, &rt, NULL) != 0 ||
        pool_get_f64(&pool, args[9], 0, 0, st_len, &add, NULL) != 0 ||
        pool_get_f64(
            &pool, args[10], 0, 0, (Py_ssize_t)n_strata * n_hist, &hist, NULL
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.recurrence_depletion(
        out, fpool, gi, (int32_t)n_lags, coup, pop, pop_ps, draw_form,
        form_param, rt, add, hist, n_hist, n_strata, n_times
    );
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_recurrence_depletion") != 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_convolve_fixed(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 11) {
        PyErr_SetString(PyExc_TypeError, "convolve_fixed takes 11 arguments");
        return NULL;
    }
    int32_t per_stratum = 0, n_hist = 0, start_time = 0, n_strata = 0;
    int32_t n_times = 0, transpose = 0;
    double gain_scalar = 0.0;
    if (parse_i32(args[3], &per_stratum) != 0 ||
        parse_f64(args[4], &gain_scalar) != 0 ||
        parse_i32(args[6], &n_hist) != 0 ||
        parse_i32(args[7], &start_time) != 0 ||
        parse_i32(args[8], &n_strata) != 0 ||
        parse_i32(args[9], &n_times) != 0 ||
        parse_i32(args[10], &transpose) != 0) {
        return NULL;
    }
    if (n_strata < 1 || n_times < 1 || start_time < 1 || n_hist < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid convolve_fixed dimensions");
        return NULL;
    }
    buf_pool_t pool;
    pool.count = 0;
    double *out = NULL, *inp = NULL, *k_data = NULL, *hist = NULL;
    Py_ssize_t k_elems = 0;
    Py_ssize_t in_min = (Py_ssize_t)n_strata * (start_time + n_times - 1);
    if (pool_get_f64(
            &pool, args[0], 1, 1, (Py_ssize_t)n_strata * n_times, &out, NULL
        ) != 0 ||
        pool_get_f64(&pool, args[1], 0, 1, in_min, &inp, NULL) != 0 ||
        pool_get_f64(&pool, args[2], 0, 1, 1, &k_data, &k_elems) != 0 ||
        pool_get_f64(
            &pool, args[5], 0, 0, (Py_ssize_t)n_strata * n_hist, &hist, NULL
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t n_lags = per_stratum ? (int32_t)(k_elems / n_strata) : (int32_t)k_elems;
    cr_kernel_t kd = {CR_KERNEL_FIXED, n_lags, 0, per_stratum ? 1 : 0, k_data};
    cr_param_t gp = {CR_PARAM_SCALAR, 0, gain_scalar, NULL};
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.convolve(
        out, inp, &kd, &gp, hist, n_hist, start_time, n_strata, n_times, transpose
    );
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_convolve") != 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_contributions_fixed(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 12) {
        PyErr_SetString(
            PyExc_TypeError, "contributions_fixed takes 12 arguments"
        );
        return NULL;
    }
    int32_t n_in = 0, per_stratum = 0, n_hist = 0, start_time = 0;
    int32_t stop_time = 0, n_strata = 0, primary_ix = 0;
    double gain_scalar = 0.0;
    if (parse_i32(args[2], &n_in) != 0 ||
        parse_i32(args[4], &per_stratum) != 0 ||
        parse_f64(args[5], &gain_scalar) != 0 ||
        parse_i32(args[7], &n_hist) != 0 ||
        parse_i32(args[8], &start_time) != 0 ||
        parse_i32(args[9], &stop_time) != 0 ||
        parse_i32(args[10], &n_strata) != 0 ||
        parse_i32(args[11], &primary_ix) != 0) {
        return NULL;
    }
    int32_t ncols = primary_ix
        ? ((stop_time < n_in ? stop_time : n_in) - start_time + 1)
        : (stop_time - start_time + 1);
    if (n_strata < 1 || n_in < 1 || start_time < 1 || ncols < 1 || n_hist < 0) {
        PyErr_SetString(
            PyExc_ValueError, "Invalid contributions_fixed dimensions"
        );
        return NULL;
    }
    buf_pool_t pool;
    pool.count = 0;
    double *out = NULL, *inp = NULL, *k_data = NULL, *hist = NULL;
    Py_ssize_t k_elems = 0;
    if (pool_get_f64(&pool, args[3], 0, 1, 1, &k_data, &k_elems) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t n_lags = per_stratum ? (int32_t)(k_elems / n_strata) : (int32_t)k_elems;
    Py_ssize_t out_min = (Py_ssize_t)n_strata * n_lags * ncols;
    if (pool_get_f64(&pool, args[0], 1, 1, out_min, &out, NULL) != 0 ||
        pool_get_f64(
            &pool, args[1], 0, 1, (Py_ssize_t)n_strata * n_in, &inp, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, args[6], 0, 0, (Py_ssize_t)n_strata * n_hist, &hist, NULL
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    cr_kernel_t kd = {CR_KERNEL_FIXED, n_lags, 0, per_stratum ? 1 : 0, k_data};
    cr_param_t gp = {CR_PARAM_SCALAR, 0, gain_scalar, NULL};
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.contributions(
        out, inp, n_in, &kd, &gp, hist, n_hist, start_time, stop_time,
        n_strata, primary_ix
    );
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_contributions") != 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_step_particles(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 20) {
        PyErr_SetString(PyExc_TypeError, "step_particles takes 20 arguments");
        return NULL;
    }
    const void *k_raw = NULL, *c_raw = NULL, *m_raw = NULL;
    const void *g_raw = NULL, *a_raw = NULL;
    int32_t n_mods = 0, n_hist = 0, hist_pp = 0, start_time = 0;
    int32_t n_strata = 0, n_times = 0, n_parts = 0;
    int32_t state_len = 0, trace_rows = 0;
    if (parse_ptr(args[0], 1, &k_raw) != 0 ||
        parse_ptr(args[1], 1, &c_raw) != 0 ||
        parse_ptr(args[2], 0, &m_raw) != 0 ||
        parse_i32(args[3], &n_mods) != 0 ||
        parse_ptr(args[4], 1, &g_raw) != 0 ||
        parse_ptr(args[5], 0, &a_raw) != 0 ||
        parse_i32(args[11], &n_hist) != 0 ||
        parse_i32(args[12], &hist_pp) != 0 ||
        parse_i32(args[14], &start_time) != 0 ||
        parse_i32(args[15], &n_strata) != 0 ||
        parse_i32(args[16], &n_times) != 0 ||
        parse_i32(args[17], &n_parts) != 0 ||
        parse_i32(args[18], &state_len) != 0 ||
        parse_i32(args[19], &trace_rows) != 0) {
        return NULL;
    }
    const cr_kernel_t *k_ptr = (const cr_kernel_t *)k_raw;
    const cr_coupling_t *c_ptr = (const cr_coupling_t *)c_raw;
    const cr_modifier_t *m_ptr = (const cr_modifier_t *)m_raw;
    const cr_param_t *g_ptr = (const cr_param_t *)g_raw;
    const cr_param_t *a_ptr = (const cr_param_t *)a_raw;
    if (n_strata < 1 || n_times < 1 || n_parts < 1 || start_time < 1 ||
        n_hist < 0 || n_mods < 0 || state_len < 0 || trace_rows < 0 ||
        (n_mods > 0 && m_ptr == NULL)) {
        PyErr_SetString(PyExc_ValueError, "Invalid step_particles dimensions");
        return NULL;
    }
    Py_ssize_t stp = (Py_ssize_t)n_strata * n_times * n_parts;
    Py_ssize_t st_min = (Py_ssize_t)state_len * n_parts;
    Py_ssize_t tr_min = (Py_ssize_t)trace_rows * n_times * n_parts;
    Py_ssize_t h_min = hist_pp
        ? (Py_ssize_t)n_strata * n_hist * n_parts
        : (Py_ssize_t)n_strata * n_hist;
    buf_pool_t pool;
    pool.count = 0;
    double *out = NULL, *st_out = NULL, *pr_out = NULL, *tr_out = NULL;
    double *hist = NULL, *st_in = NULL;
    if (pool_get_f64(&pool, args[6], 1, 1, stp, &out, NULL) != 0 ||
        pool_get_f64(&pool, args[7], 1, 0, st_min, &st_out, NULL) != 0 ||
        pool_get_f64(&pool, args[8], 1, 0, stp, &pr_out, NULL) != 0 ||
        pool_get_f64(&pool, args[9], 1, 0, tr_min, &tr_out, NULL) != 0 ||
        pool_get_f64(&pool, args[10], 0, 0, h_min, &hist, NULL) != 0 ||
        pool_get_f64(&pool, args[13], 0, 0, st_min, &st_in, NULL) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.step_particles(
        out, st_out, pr_out, tr_out, k_ptr, c_ptr, n_mods, m_ptr, g_ptr,
        a_ptr, hist, n_hist, hist_pp, st_in, start_time, n_strata, n_times,
        n_parts
    );
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_recurrence_step_particles") != 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static int parse_smc_spec(
    buf_pool_t *pool,
    PyObject *spec_ints,
    PyObject *pf_params,
    PyObject *in_bufs,
    PyObject *out_bufs,
    int32_t p_cap,
    cr_smc_spec_t *spec,
    cr_smc_out_t *out
) {
    if (!PyTuple_Check(spec_ints) || PyTuple_GET_SIZE(spec_ints) != 20 ||
        !PyTuple_Check(pf_params) || PyTuple_GET_SIZE(pf_params) != 5 ||
        !PyTuple_Check(in_bufs) || PyTuple_GET_SIZE(in_bufs) != 14 ||
        !PyTuple_Check(out_bufs) || PyTuple_GET_SIZE(out_bufs) < 8) {
        PyErr_SetString(PyExc_TypeError, "Malformed SMC argument tuples");
        return -1;
    }
    memset(spec, 0, sizeof(*spec));
    memset(out, 0, sizeof(*out));

    const void *gi_raw = NULL, *coup_raw = NULL, *mods_raw = NULL;
    if (parse_ptr(PyTuple_GET_ITEM(spec_ints, 0), 1, &gi_raw) != 0 ||
        parse_ptr(PyTuple_GET_ITEM(spec_ints, 1), 1, &coup_raw) != 0 ||
        parse_ptr(PyTuple_GET_ITEM(spec_ints, 2), 0, &mods_raw) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 3), &spec->n_modifiers) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 4), &spec->state_len) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 5), &spec->n_strata) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 6), &spec->n_times) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 7), &spec->n_particles) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 8), &spec->n_pre_delay) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 9), &spec->n_delay) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 10), &spec->n_trunc) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 11), &spec->start_time) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 12), &spec->n_init_hist) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 13), &spec->n_delay_tail) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 14), &spec->obs_mode) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 15), &spec->ar_order) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 16), &spec->dow_len) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 17), &spec->start_dow) != 0 ||
        parse_i32(PyTuple_GET_ITEM(spec_ints, 18), &spec->n_nowcast) != 0 ||
        parse_u64(PyTuple_GET_ITEM(spec_ints, 19), &spec->seed) != 0 ||
        parse_f64(PyTuple_GET_ITEM(pf_params, 0), &spec->sigma_global) != 0 ||
        parse_f64(PyTuple_GET_ITEM(pf_params, 1), &spec->sigma_local) != 0 ||
        parse_f64(PyTuple_GET_ITEM(pf_params, 2), &spec->dispersion) != 0 ||
        parse_f64(PyTuple_GET_ITEM(pf_params, 3), &spec->init_sd) != 0 ||
        parse_f64(PyTuple_GET_ITEM(pf_params, 4), &spec->ess_thresh) != 0) {
        return -1;
    }
    spec->gi_kernel = (const cr_kernel_t *)gi_raw;
    spec->coupling = (const cr_coupling_t *)coup_raw;
    spec->modifiers = (const cr_modifier_t *)mods_raw;

    int32_t S = spec->n_strata;
    int32_t T = spec->n_times;
    int32_t P = spec->n_particles;
    int32_t cap = p_cap > 0 ? p_cap : P;
    if (S < 1 || T < 1 || P < 1 || cap < P || spec->ar_order < 1 ||
        spec->n_modifiers < 0 || (spec->n_modifiers > 0 && spec->modifiers == NULL) ||
        spec->n_delay < 1 || spec->n_pre_delay < 0 || spec->n_trunc < 0 ||
        spec->n_init_hist < 0 || spec->n_delay_tail < 0 ||
        spec->state_len < 0 || spec->dow_len < 0 || spec->n_nowcast < 0 ||
        spec->start_time < 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid SMC specification dims");
        return -1;
    }
    Py_ssize_t stp = (Py_ssize_t)S * T * cap;
    Py_ssize_t nc_n = spec->n_nowcast < cap ? spec->n_nowcast : cap;

    double *phi = NULL, *obs_c = NULL, *obs_t = NULL, *pre_d = NULL;
    double *del_w = NULL, *tr_w = NULL, *dow_w = NULL, *rho = NULL;
    double *imp = NULL, *ihist = NULL, *init_st = NULL, *ilrt = NULL;
    double *idtail = NULL, *mulr = NULL;

    if (pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 0), 0, 1, spec->ar_order, &phi,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 1), 0, spec->obs_mode == 0,
            (Py_ssize_t)S * T, &obs_c, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 2), 0, spec->obs_mode == 1,
            (Py_ssize_t)S * spec->n_delay * (spec->n_delay_tail + T), &obs_t,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 3), 0, 0,
            (Py_ssize_t)S * spec->n_pre_delay, &pre_d, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 4), 0, 1,
            (Py_ssize_t)S * spec->n_delay, &del_w, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 5), 0, 0, spec->n_trunc, &tr_w,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 6), 0, 0, spec->dow_len, &dow_w,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 7), 0, 1, S, &rho, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 8), 0, 0,
            (Py_ssize_t)S * (spec->start_time + T - 1), &imp, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 9), 0, 0,
            (Py_ssize_t)S * spec->n_init_hist, &ihist, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 10), 0, 0,
            (Py_ssize_t)spec->state_len * P, &init_st, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 11), 0, 0,
            (Py_ssize_t)S * spec->ar_order * P, &ilrt, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 12), 0, 0,
            (Py_ssize_t)S * spec->n_delay_tail * P, &idtail, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(in_bufs, 13), 0, 1, S, &mulr, NULL
        ) != 0) {
        return -1;
    }
    spec->phi = phi;
    spec->obs_cases = obs_c;
    spec->obs_tri = obs_t;
    spec->pre_delay_w = pre_d;
    spec->delay_w = del_w;
    spec->trunc_w = tr_w;
    spec->dow_w = dow_w;
    spec->rho = rho;
    spec->imports = imp;
    spec->init_hist = ihist;
    spec->init_state = init_st;
    spec->init_lrt = ilrt;
    spec->init_dtail = idtail;
    spec->mu_log_r = mulr;

    Py_ssize_t l_eff_m1 =
        (spec->n_pre_delay > 0 ? (Py_ssize_t)spec->n_pre_delay - 1 : 0) +
        (Py_ssize_t)spec->n_delay - 1;
    if (l_eff_m1 < 0) {
        l_eff_m1 = 0;
    }
    Py_ssize_t tail_len = (idtail == NULL && spec->obs_mode == 0 &&
                           spec->n_delay_tail == 0)
        ? ((Py_ssize_t)spec->n_init_hist < l_eff_m1
               ? (Py_ssize_t)spec->n_init_hist
               : l_eff_m1)
        : (Py_ssize_t)spec->n_delay_tail;
    Py_ssize_t tot_len = tail_len + (Py_ssize_t)T;
    Py_ssize_t keep_tail = l_eff_m1 < tot_len ? l_eff_m1 : tot_len;
    if (keep_tail < 0) {
        keep_tail = 0;
    }
    if (pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 0), 1, 0, T, &out->ess, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 1), 1, 1, stp, &out->rt_draws,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 2), 1, 1, stp, &out->inf_draws,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 3), 1, 1, stp, &out->rep_draws,
            NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 4), 1, spec->n_nowcast > 0,
            (Py_ssize_t)S * T * nc_n, &out->nowcast_draws, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 5), 1, 0,
            (Py_ssize_t)spec->state_len * cap, &out->final_state, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 6), 1, 1,
            (Py_ssize_t)S * spec->ar_order * cap, &out->final_log_rt, NULL
        ) != 0 ||
        pool_get_f64(
            pool, PyTuple_GET_ITEM(out_bufs, 7), 1, 0,
            (Py_ssize_t)S * keep_tail * cap, &out->final_delay_tail, NULL
        ) != 0) {
        return -1;
    }
    return 0;
}

static PyObject *py_run_smc(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 4) {
        PyErr_SetString(
            PyExc_TypeError,
            "run_smc(spec_ints, pf_params, in_bufs, out_bufs) takes 4 args"
        );
        return NULL;
    }
    buf_pool_t pool;
    pool.count = 0;
    cr_smc_spec_t spec;
    cr_smc_out_t out;
    if (parse_smc_spec(
            &pool, args[0], args[1], args[2], args[3], 0, &spec, &out
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.smc_run(&spec, &out);
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_smc_run") != 0) {
        return NULL;
    }
    return Py_BuildValue("(di)", out.log_lik, (int)out.keep_tail);
}

static PyObject *py_run_smc2(
    PyObject *self, PyObject *const *args, Py_ssize_t nargs
) {
    (void)self;
    if (check_api_ready() != 0) {
        return NULL;
    }
    if (nargs != 5) {
        PyErr_SetString(
            PyExc_TypeError,
            "run_smc2(spec_ints, pf_params, smc2_params, in_bufs, out_bufs) "
            "takes 5 args"
        );
        return NULL;
    }
    if (!PyTuple_Check(args[2]) || PyTuple_GET_SIZE(args[2]) != 13 ||
        !PyTuple_Check(args[4]) || PyTuple_GET_SIZE(args[4]) != 11) {
        PyErr_SetString(PyExc_TypeError, "Malformed SMC2 argument tuples");
        return NULL;
    }
    cr_smc2_spec_t spec2;
    cr_smc2_out_t out2;
    memset(&spec2, 0, sizeof(spec2));
    memset(&out2, 0, sizeof(out2));

    PyObject *s2 = args[2];
    if (parse_i32(PyTuple_GET_ITEM(s2, 0), &spec2.max_particles) != 0 ||
        parse_i32(PyTuple_GET_ITEM(s2, 1), &spec2.n_param_particles) != 0 ||
        parse_i32(PyTuple_GET_ITEM(s2, 2), &spec2.n_rejuvenate) != 0 ||
        parse_i32(PyTuple_GET_ITEM(s2, 3), &spec2.proposal_mode) != 0 ||
        parse_i32(PyTuple_GET_ITEM(s2, 4), &spec2.estimate_dow) != 0 ||
        parse_f64(PyTuple_GET_ITEM(s2, 5), &spec2.min_accept_rate) != 0 ||
        parse_f64(PyTuple_GET_ITEM(s2, 6), &spec2.proposal_scale) != 0 ||
        parse_f64(PyTuple_GET_ITEM(s2, 7), &spec2.dow_prior_sd) != 0) {
        return NULL;
    }

    buf_pool_t pool;
    pool.count = 0;
    if (parse_smc_spec(
            &pool, args[0], args[1], args[3], args[4], spec2.max_particles,
            &spec2.base, &out2.pf
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    Py_ssize_t d_core = (Py_ssize_t)(3 + spec2.base.ar_order);
    Py_ssize_t M = (Py_ssize_t)spec2.n_param_particles;
    Py_ssize_t dw = (Py_ssize_t)spec2.base.dow_len;
    double *p_lo = NULL, *p_hi = NULL, *p_sd = NULL, *th_in = NULL, *dw_in = NULL;
    if (pool_get_f64(
            &pool, PyTuple_GET_ITEM(s2, 8), 0, 1, d_core, &p_lo, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(s2, 9), 0, 1, d_core, &p_hi, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(s2, 10), 0, 0, d_core, &p_sd, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(s2, 11), 0, 1, d_core * M, &th_in, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(s2, 12), 0, spec2.estimate_dow != 0,
            (dw > 1 ? dw - 1 : 0) * M, &dw_in, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(args[4], 8), 1, 1, d_core * M,
            &out2.theta_draws, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(args[4], 9), 1, 1, M,
            &out2.param_log_liks, NULL
        ) != 0 ||
        pool_get_f64(
            &pool, PyTuple_GET_ITEM(args[4], 10), 1, spec2.estimate_dow != 0,
            dw * M, &out2.dow_draws, NULL
        ) != 0) {
        pool_release(&pool);
        return NULL;
    }
    spec2.prior_lower = p_lo;
    spec2.prior_upper = p_hi;
    spec2.proposal_sd = p_sd;
    spec2.theta_init = th_in;
    spec2.dow_init = dw_in;

    int32_t st;
    Py_BEGIN_ALLOW_THREADS
    st = g_api.smc2_run(&spec2, &out2);
    Py_END_ALLOW_THREADS
    pool_release(&pool);
    if (check_cr_status(st, "cr_smc2_run") != 0) {
        return NULL;
    }
    return Py_BuildValue(
        "(didddii)",
        out2.pf.log_lik,
        (int)out2.pf.keep_tail,
        out2.log_evidence,
        out2.outer_ess,
        out2.accept_rate,
        (int)out2.final_n_particles,
        (int)out2.n_expansions
    );
}

static PyMethodDef SmcMethods[] = {
    {"init_api", (PyCFunction)(void (*)(void))py_init_api, METH_FASTCALL,
     "Register C API function pointers from libcomposablerecurrences."},
    {"compose_delays", (PyCFunction)(void (*)(void))py_compose_delays,
     METH_FASTCALL,
     "Compose multiple discrete delay PMFs in C with GIL released."},
    {"recurrence_simple", (PyCFunction)(void (*)(void))py_recurrence_simple,
     METH_FASTCALL,
     "Run simple linear renewal recurrence with GIL released."},
    {"recurrence_depletion",
     (PyCFunction)(void (*)(void))py_recurrence_depletion, METH_FASTCALL,
     "Run single-pool susceptible depletion recurrence with GIL released."},
    {"convolve_fixed", (PyCFunction)(void (*)(void))py_convolve_fixed,
     METH_FASTCALL,
     "Run fixed-kernel scalar-gain convolution with GIL released."},
    {"contributions_fixed",
     (PyCFunction)(void (*)(void))py_contributions_fixed, METH_FASTCALL,
     "Run fixed-kernel scalar-gain contributions with GIL released."},
    {"step_particles", (PyCFunction)(void (*)(void))py_step_particles,
     METH_FASTCALL,
     "Advance particle batch through recurrence pipeline with GIL released."},
    {"run_smc", (PyCFunction)(void (*)(void))py_run_smc, METH_FASTCALL,
     "Run Negative Binomial SMC particle filter with GIL released."},
    {"run_smc2", (PyCFunction)(void (*)(void))py_run_smc2, METH_FASTCALL,
     "Run adaptive Negative Binomial SMC2 with GIL released."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef smc_module = {
    PyModuleDef_HEAD_INIT,
    "_smc",
    "Thin CPython buffer-protocol bridge to libcomposablerecurrences.",
    -1,
    SmcMethods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit__smc(void) {
    return PyModule_Create(&smc_module);
}
