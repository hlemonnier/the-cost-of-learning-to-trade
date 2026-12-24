// Zero-dependency C++20 event-driven LOB replay and Bayesian HMM kernels.
//
// Uses only the standard CPython C-API buffer protocol (<Python.h>) and the
// C++20 standard library (zero third-party C++ headers; compiles cleanly with
// Apple clang++, GNU g++, and MSVC).

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tclt {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kLn2 = 0.693147180559945309417232121458176568;
constexpr double kPriceEps = 1e-12;
constexpr double kClipEps = 1e-9;

// ---------------------------------------------------------------------------
// RAII CPython buffer view (zero-copy direct access to contiguous NumPy arrays)
// ---------------------------------------------------------------------------

inline char strip_byteorder(const char* fmt) noexcept {
  if (fmt == nullptr || fmt[0] == '\0') {
    return '\0';
  }
  const char c0 = fmt[0];
  if (c0 == '@' || c0 == '=' || c0 == '<' || c0 == '>' || c0 == '!') {
    return fmt[1];
  }
  return c0;
}

template <typename T>
[[nodiscard]] inline bool format_matches(const Py_buffer& buf) noexcept {
  if (buf.itemsize != static_cast<Py_ssize_t>(sizeof(T))) {
    return false;
  }
  const char code = strip_byteorder(buf.format);
  if constexpr (std::is_same_v<T, double>) {
    return code == 'd';
  } else if constexpr (std::is_same_v<T, int64_t>) {
    return code == 'q' || (code == 'l' && sizeof(long) == 8);
  } else if constexpr (std::is_same_v<T, int32_t>) {
    return code == 'i' || (code == 'l' && sizeof(long) == 4);
  } else if constexpr (std::is_same_v<T, int8_t>) {
    return code == 'b' || code == '?';
  } else {
    return false;
  }
}

template <typename T>
class BufferView {
 public:
  BufferView() = default;
  ~BufferView() { release(); }

  BufferView(const BufferView&) = delete;
  BufferView& operator=(const BufferView&) = delete;

  BufferView(BufferView&& other) noexcept
      : buf_(other.buf_), acquired_(other.acquired_) {
    other.acquired_ = false;
  }

  BufferView& operator=(BufferView&& other) noexcept {
    if (this != &other) {
      release();
      buf_ = other.buf_;
      acquired_ = other.acquired_;
      other.acquired_ = false;
    }
    return *this;
  }

  bool acquire_1d(
      PyObject* obj, bool writable, const char* name, int64_t expected_len = -1) {
    release();
    const int flags =
        PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, &buf_, flags) != 0) {
      return false;
    }
    acquired_ = true;
    if (buf_.ndim != 1) {
      PyErr_Format(PyExc_ValueError, "%s must be a 1D contiguous array", name);
      release();
      return false;
    }
    if (!format_matches<T>(buf_)) {
      PyErr_Format(
          PyExc_TypeError,
          "%s has incompatible dtype (format=%s, itemsize=%zd)",
          name,
          buf_.format ? buf_.format : "<null>",
          buf_.itemsize);
      release();
      return false;
    }
    const int64_t n = static_cast<int64_t>(buf_.shape[0]);
    if (expected_len >= 0 && n != expected_len) {
      PyErr_Format(
          PyExc_ValueError,
          "%s length mismatch: expected %lld, got %lld",
          name,
          static_cast<long long>(expected_len),
          static_cast<long long>(n));
      release();
      return false;
    }
    return true;
  }

  bool acquire_2d(
      PyObject* obj,
      bool writable,
      const char* name,
      int64_t expected_rows = -1,
      int64_t expected_cols = -1) {
    release();
    const int flags =
        PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, &buf_, flags) != 0) {
      return false;
    }
    acquired_ = true;
    if (buf_.ndim != 2) {
      PyErr_Format(PyExc_ValueError, "%s must be a 2D contiguous array", name);
      release();
      return false;
    }
    if (!format_matches<T>(buf_)) {
      PyErr_Format(
          PyExc_TypeError,
          "%s has incompatible dtype (format=%s, itemsize=%zd)",
          name,
          buf_.format ? buf_.format : "<null>",
          buf_.itemsize);
      release();
      return false;
    }
    const int64_t rows = static_cast<int64_t>(buf_.shape[0]);
    const int64_t cols = static_cast<int64_t>(buf_.shape[1]);
    if (expected_rows >= 0 && rows != expected_rows) {
      PyErr_Format(
          PyExc_ValueError,
          "%s row count mismatch: expected %lld, got %lld",
          name,
          static_cast<long long>(expected_rows),
          static_cast<long long>(rows));
      release();
      return false;
    }
    if (expected_cols >= 0 && cols != expected_cols) {
      PyErr_Format(
          PyExc_ValueError,
          "%s col count mismatch: expected %lld, got %lld",
          name,
          static_cast<long long>(expected_cols),
          static_cast<long long>(cols));
      release();
      return false;
    }
    return true;
  }

  void release() noexcept {
    if (acquired_) {
      PyBuffer_Release(&buf_);
      acquired_ = false;
    }
  }

  [[nodiscard]] bool valid() const noexcept { return acquired_; }
  [[nodiscard]] const T* cdata() const noexcept {
    return acquired_ ? static_cast<const T*>(buf_.buf) : nullptr;
  }
  [[nodiscard]] T* data() noexcept {
    return acquired_ ? static_cast<T*>(buf_.buf) : nullptr;
  }
  [[nodiscard]] int64_t size() const noexcept {
    return acquired_ ? static_cast<int64_t>(buf_.len / buf_.itemsize) : 0;
  }
  [[nodiscard]] int64_t dim0() const noexcept {
    return (acquired_ && buf_.ndim >= 1) ? static_cast<int64_t>(buf_.shape[0]) : 0;
  }
  [[nodiscard]] int64_t dim1() const noexcept {
    return (acquired_ && buf_.ndim >= 2) ? static_cast<int64_t>(buf_.shape[1]) : 0;
  }

 private:
  Py_buffer buf_{};
  bool acquired_ = false;
};

// ---------------------------------------------------------------------------
// Exact Shewchuk floating-point summation (bit-exact match with math.fsum)
// ---------------------------------------------------------------------------

struct ExactSum {
  std::vector<double> partials;

  void add(double x) {
    std::size_t i = 0;
    for (std::size_t j = 0; j < partials.size(); ++j) {
      double y = partials[j];
      if (std::abs(x) < std::abs(y)) {
        std::swap(x, y);
      }
      const double hi = x + y;
      const double lo = y - (hi - x);
      if (lo != 0.0) {
        partials[i++] = lo;
      }
      x = hi;
    }
    partials.resize(i);
    if (x != 0.0) {
      partials.push_back(x);
    }
  }

  [[nodiscard]] double sum() const noexcept {
    std::size_t n = partials.size();
    if (n == 0) {
      return 0.0;
    }
    double hi = partials[--n];
    while (n > 0) {
      const double x = hi;
      const double y = partials[--n];
      hi = x + y;
      const double lo = y - (hi - x);
      if (lo != 0.0) {
        if (n > 0) {
          const double next = partials[n - 1];
          if ((lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0)) {
            const double yr = lo * 2.0;
            const double x_adj = hi + yr;
            if (yr == x_adj - hi) {
              hi = x_adj;
            }
          }
        }
        break;
      }
    }
    return hi;
  }
};

// ---------------------------------------------------------------------------
// Math & search primitives matching Python reference exactly
// ---------------------------------------------------------------------------

[[nodiscard]] inline double clamp_d(double v, double lo, double hi) noexcept {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

[[nodiscard]] inline double round_price_to_tick(
    double price, double tick_size, int side) noexcept {
  const double scaled = price / tick_size;
  const double ticks =
      (side > 0) ? std::floor(scaled + 1e-9) : std::ceil(scaled - 1e-9);
  const double raw = ((ticks > 1.0) ? ticks : 1.0) * tick_size;
  if (std::abs(raw) >= 4.5e7) {
    return raw;
  }
  return std::nearbyint(raw * 1e8) / 1e8;
}

[[nodiscard]] inline double glft_half_spread_bps(
    double gamma, double sigma_bps, double kappa_per_bps, double tau_eff_s) noexcept {
  const double g = (gamma > 1e-6) ? gamma : 1e-6;
  const double k = (kappa_per_bps > 1e-4) ? kappa_per_bps : 1e-4;
  return (1.0 / g) * std::log1p(g / k) + 0.5 * g * (sigma_bps * sigma_bps) * tau_eff_s;
}

[[nodiscard]] inline int64_t upper_bound_i64(
    const int64_t* arr, int64_t n, int64_t val) noexcept {
  return static_cast<int64_t>(std::upper_bound(arr, arr + n, val) - arr);
}

[[nodiscard]] inline int64_t lower_bound_i64(
    const int64_t* arr, int64_t n, int64_t val) noexcept {
  return static_cast<int64_t>(std::lower_bound(arr, arr + n, val) - arr);
}

[[nodiscard]] inline int64_t advance_upper_bound(
    const int64_t* arr, int64_t n, int64_t cur, int64_t val) noexcept {
  if (cur >= n || arr[cur] > val) {
    return cur;
  }
  int64_t step = 1;
  int64_t hi = cur + 1;
  while (hi < n && arr[hi] <= val) {
    cur = hi;
    step <<= 1;
    hi = cur + step;
  }
  if (hi > n) {
    hi = n;
  }
  return static_cast<int64_t>(std::upper_bound(arr + cur, arr + hi, val) - arr);
}

// ---------------------------------------------------------------------------
// Data views & core replay data structures
// ---------------------------------------------------------------------------

struct TapeView {
  BufferView<int64_t> q_ts;
  BufferView<double> q_bp;
  BufferView<double> q_bq;
  BufferView<double> q_ap;
  BufferView<double> q_aq;
  BufferView<int64_t> t_ts;
  BufferView<double> t_px;
  BufferView<double> t_qty;
  BufferView<int8_t> t_side;
  BufferView<double> l2_bp;
  BufferView<double> l2_bq;
  BufferView<double> l2_ap;
  BufferView<double> l2_aq;
  double tick_size = 0.01;
  int64_t nq = 0;
  int64_t nt = 0;
  int64_t n_l2_levels = 0;
  bool has_l2 = false;
};

struct IndexView {
  BufferView<int64_t> dec_ts;
  BufferView<double> bp;
  BufferView<double> bq;
  BufferView<double> ap;
  BufferView<double> aq;
  BufferView<double> mid;
  BufferView<double> l1_imbal;
  BufferView<double> micro_skew;
  BufferView<double> mid_ret;
  BufferView<double> vol_imbal;
  BufferView<double> sweep_ticks;
  BufferView<double> pub_impact;
  BufferView<double> fwd_min_sell;
  BufferView<double> fwd_max_buy;
  BufferView<int64_t> fwd_tr_s;
  BufferView<int64_t> fwd_tr_e;
  int64_t n_steps = 0;
};

struct ConfigCpp {
  int64_t decision_interval_ms = 1000;
  int64_t latency_ms = 50;
  bool conservative = true;
  double maker_fee_bps = 0.0;
  double taker_fee_bps = 2.5;
  double order_notional_usd = 10000.0;
  int max_inventory_clips = 10;
  std::vector<int64_t> horizons_ms;
  int64_t primary_markout_ms = 5000;
  int64_t feedback_markout_ms = 1000;
  bool gtx_post_only = true;
  double queue_cancel_fraction = 0.0;
  bool record_trace = false;
  bool record_fills = true;
};

struct RestingOrder {
  bool active = false;
  int side = 0;
  double price = 0.0;
  double depth_bps = 0.0;
  double queue_ahead = 0.0;
  bool require_strict_through = false;
  double remaining = 0.0;  // unfilled size in clips
};

struct PendingMarkout {
  int64_t mature_ts = 0;
  int64_t fill_ts = 0;
  int side = 0;
  double depth_bps = 0.0;
  double fill_mid = 0.0;
  bool is_pickoff = false;
};

struct MaturedMarkoutCpp {
  int64_t fill_ts = 0;
  int64_t mature_ts = 0;
  int side = 0;
  double depth_bps = 0.0;
  double markout_bps = 0.0;
  bool is_pickoff = false;
};

struct FeedbackCpp {
  bool submitted_bid = false;
  bool submitted_ask = false;
  double bid_depth_bps = 0.0;
  double ask_depth_bps = 0.0;
  bool filled_bid = false;
  bool filled_ask = false;
  bool bid_pickoff = false;
  bool ask_pickoff = false;
};

struct QuoteActionCpp {
  bool has_bid = false;
  bool has_ask = false;
  double bid_px = 0.0;
  double ask_px = 0.0;
  int bid_clips = 0;
  int ask_clips = 0;
  int taker_clips = 0;
};

struct RawFill {
  int64_t ts_ms = 0;
  int side = 0;
  double qty = 0.0;
  double price = 0.0;
  double mid_at_fill = 0.0;
  double fee_usd = 0.0;
  bool is_maker = false;
  bool is_pickoff = false;
  double depth_bps = 0.0;
  double clips = 0.0;
};

struct ReplayOutput {
  int64_t n_steps = 0;
  double clip_qty = 0.0;
  double capital_usd = 0.0;
  double traded_notional_usd = 0.0;
  double maker_notional_usd = 0.0;
  double maker_fees_usd = 0.0;
  double net_pnl_usd = 0.0;
  double reconciled_pnl_usd = 0.0;
  double reconciliation_error_usd = 0.0;
  double spread_capture_usd = 0.0;
  double markout_pnl_usd = 0.0;
  double residual_inventory_pnl_usd = 0.0;
  double fees_usd = 0.0;
  double liquidation_cost_usd = 0.0;
  double net_pnl_bps_day = 0.0;
  double net_pnl_bps_notional = 0.0;
  double spread_capture_bps_notional = 0.0;
  double markout_bps_notional = 0.0;
  double residual_inventory_bps_notional = 0.0;
  double fees_bps_notional = 0.0;
  double liquidation_bps_notional = 0.0;
  double reconciliation_error_bps_day = 0.0;
  int64_t maker_fills = 0;
  double maker_clips = 0.0;
  int64_t taker_fills = 0;
  int64_t latency_pickoff_fills = 0;
  int64_t submitted_sides = 0;
  double fill_rate = 0.0;
  int64_t gtx_rejects = 0;
  double terminal_inventory_clips = 0.0;
  double mean_abs_inventory_clips = 0.0;
  double max_abs_inventory_clips = 0.0;
  double avg_holding_time_s = 0.0;
  std::vector<double> markout_curve;
  std::array<std::vector<double>, 3> markout_by_depth;
  std::vector<RawFill> fills;
  std::vector<double> fill_markouts;  // row-major (n_fills, n_horizons)
};

// ---------------------------------------------------------------------------
// Reservation-price quote builder (exact match with strategies.py)
// ---------------------------------------------------------------------------

[[nodiscard]] inline QuoteActionCpp build_quotes_from_reservation(
    double snap_bid_px,
    double snap_ask_px,
    double snap_mid_px,
    double tick,
    int q,
    int qmax,
    double res_shift_bps,
    double half_spread_bid_bps,
    double half_spread_ask_bps,
    bool allow_bid,
    bool allow_ask,
    int taker_clips) noexcept {
  QuoteActionCpp act;
  act.taker_clips = taker_clips;

  if (allow_bid && q < qmax) {
    const double raw_b =
        snap_mid_px * (1.0 + (res_shift_bps - half_spread_bid_bps) * 1e-4);
    const double capped_b = std::min(raw_b, snap_ask_px - tick);
    const double bp = round_price_to_tick(capped_b, tick, 1);
    if (bp < snap_ask_px - kPriceEps) {
      act.has_bid = true;
      act.bid_px = bp;
      act.bid_clips = 1;
    }
  }

  if (allow_ask && q > -qmax) {
    const double raw_a =
        snap_mid_px * (1.0 + (res_shift_bps + half_spread_ask_bps) * 1e-4);
    const double floored_a = std::max(raw_a, snap_bid_px + tick);
    const double ap = round_price_to_tick(floored_a, tick, -1);
    if (ap > snap_bid_px + kPriceEps) {
      act.has_ask = true;
      act.ask_px = ap;
      act.ask_clips = 1;
    }
  }

  return act;
}

// ---------------------------------------------------------------------------
// LOB execution helpers (L2 queue lookup + time-ordered trade and quote scan)
// ---------------------------------------------------------------------------

inline std::pair<double, bool> l2_queue_at_price(
    const TapeView& tape, int64_t q_pos, int side, double price) noexcept {
  if (!tape.has_l2 || tape.n_l2_levels <= 0) {
    return {0.0, true};
  }
  const int64_t n_lv = tape.n_l2_levels;
  const int64_t offset = q_pos * n_lv;
  const double* levels_px =
      (side > 0 ? tape.l2_bp.cdata() : tape.l2_ap.cdata()) + offset;
  const double* levels_qty =
      (side > 0 ? tape.l2_bq.cdata() : tape.l2_aq.cdata()) + offset;
  const double tol = 0.25 * tape.tick_size;
  for (int64_t lv = 0; lv < n_lv; ++lv) {
    if (std::abs(levels_px[lv] - price) <= tol) {
      return {levels_qty[lv], false};
    }
  }
  const double deepest_px = levels_px[n_lv - 1];
  if (side > 0 && price > deepest_px + tol) {
    return {0.0, false};
  }
  if (side < 0 && price < deepest_px - tol) {
    return {0.0, false};
  }
  return {0.0, true};
}

// Round a fractional position to whole clips, halves away from zero.
[[nodiscard]] inline int whole_clips(double position) noexcept {
  const int whole = static_cast<int>(std::floor(std::abs(position) + 0.5));
  return position >= 0.0 ? whole : -whole;
}

// Exact match with replay.py::_scan_resting_order, which documents the fill rules.
// Quote arrays are seen from the order's side. Calls emit(fill_ts, clips).
template <typename EmitFn>
inline void scan_resting_order(
    RestingOrder& order,
    int64_t t_lo,
    int64_t t_hi,
    const int64_t* t_ts,
    const double* t_px,
    const double* t_qty,
    const int8_t* t_side,
    int64_t q_lo,
    int64_t q_hi,
    const int64_t* q_ts,
    const double* own_px,
    const double* own_qty,
    const double* opp_px,
    double clip_qty,
    bool conservative,
    EmitFn&& emit) {
  const double side = static_cast<double>(order.side);
  const int8_t opp_side = static_cast<int8_t>(-order.side);
  const double px = order.price;
  int64_t i = t_lo;
  int64_t j = q_lo;
  while (order.remaining > 0.0 && (i < t_hi || j < q_hi)) {
    if (i < t_hi && (j >= q_hi || t_ts[i] <= q_ts[j])) {
      if (t_side[i] != opp_side) {
        ++i;
        continue;
      }
      const double gap = side * (t_px[i] - px);  // negative: traded through the order
      double avail = 0.0;
      if (gap < -kPriceEps) {
        avail = t_qty[i];
      } else if (gap <= kPriceEps && !order.require_strict_through) {
        order.queue_ahead -= t_qty[i];
        if (order.queue_ahead < 0.0) {
          avail = -order.queue_ahead;
          order.queue_ahead = 0.0;
        }
      }
      if (avail > 0.0) {
        double clips = avail / clip_qty;
        if (order.remaining - clips <= kClipEps) {
          clips = order.remaining;
        }
        order.remaining -= clips;
        emit(t_ts[i], clips);
      }
      ++i;
    } else {
      const double cross = side * (opp_px[j] - px);
      if (cross < -kPriceEps || (conservative && cross <= kPriceEps)) {
        const double clips = order.remaining;
        order.remaining = 0.0;
        emit(q_ts[j], clips);
      } else if (conservative) {
        const double gap = side * (own_px[j] - px);
        if (gap < -kPriceEps) {
          order.queue_ahead = 0.0;
          order.require_strict_through = false;
        } else if (gap <= kPriceEps) {
          if (order.require_strict_through) {
            order.queue_ahead = own_qty[j];
            order.require_strict_through = false;
          } else if (own_qty[j] < order.queue_ahead) {
            order.queue_ahead = own_qty[j];
          }
        }
      }
      ++j;
    }
  }
}

// ---------------------------------------------------------------------------
// Core templated event-driven replay loop (zero virtual-call overhead)
// ---------------------------------------------------------------------------

template <typename StepFn>
ReplayOutput run_replay_core(
    const TapeView& tape,
    const IndexView& idx,
    const ConfigCpp& cfg,
    double* trace_inv,
    double* trace_mtm,
    StepFn&& step_fn) {
  const int64_t n_steps = idx.n_steps;
  const int64_t nq = tape.nq;
  const double tick = tape.tick_size;

  const int64_t* q_ts = tape.q_ts.cdata();
  const double* q_bp = tape.q_bp.cdata();
  const double* q_bq = tape.q_bq.cdata();
  const double* q_ap = tape.q_ap.cdata();
  const double* q_aq = tape.q_aq.cdata();
  const int64_t* t_ts = tape.t_ts.cdata();
  const double* t_px = tape.t_px.cdata();
  const double* t_qty = tape.t_qty.cdata();
  const int8_t* t_side = tape.t_side.cdata();

  const int64_t* dec_ts = idx.dec_ts.cdata();
  const double* mid_arr = idx.mid.cdata();
  const int64_t* fwd_tr_s = idx.fwd_tr_s.cdata();
  const int64_t* fwd_tr_e = idx.fwd_tr_e.cdata();

  const double mid_0 = mid_arr[0];
  const double clip_qty = cfg.order_notional_usd / mid_0;
  const double capital_usd =
      cfg.order_notional_usd * static_cast<double>(cfg.max_inventory_clips);

  const double maker_fee_rate = cfg.maker_fee_bps * 1e-4;
  const double taker_fee_rate = cfg.taker_fee_bps * 1e-4;
  const int qmax = cfg.max_inventory_clips;
  const bool conservative = cfg.conservative;
  const double q_keep_frac = 1.0 - cfg.queue_cancel_fraction;
  const bool has_lat = cfg.latency_ms > 0;
  const int64_t fb_mk_ms = cfg.feedback_markout_ms;
  const int64_t end_ts = q_ts[nq - 1];
  const double qmax_d = static_cast<double>(qmax);

  ExactSum cash_fsum;
  double running_cash_usd = 0.0;
  double pos = 0.0;  // signed position in clips
  double maker_clips = 0.0;
  double taker_clips_done = 0.0;
  double traded_notional = 0.0;
  double maker_notional = 0.0;
  double maker_fees = 0.0;
  int64_t maker_fills = 0;
  int64_t taker_fills = 0;
  int64_t pickoff_fills = 0;
  int64_t submitted_sides = 0;
  int64_t gtx_rejects = 0;

  RestingOrder active_bid;
  RestingOrder active_ask;

  // Ordered by maturity and so by fill time. Exact timestamp ties keep booking
  // order: bid before ask.
  std::deque<PendingMarkout> pending_mk;
  std::vector<MaturedMarkoutCpp> matured_buf;
  matured_buf.reserve(8);
  std::vector<RawFill> raw_fills;
  raw_fills.reserve(2048);

  double inv_abs_sum = 0.0;
  double max_abs_inv = 0.0;
  FeedbackCpp prev_fb{};

  int64_t last_fq_pos = 0;

  auto book_fill = [&](int64_t fill_ts,
                       int side,
                       double fill_px,
                       bool is_maker,
                       bool is_pickoff,
                       double depth_bps,
                       double clips) {
    const double qty = clip_qty * clips;
    const double fee_rate = is_maker ? maker_fee_rate : taker_fee_rate;
    const double fee_usd = qty * fill_px * fee_rate;
    const double cf = -(static_cast<double>(side) * qty * fill_px + fee_usd);
    cash_fsum.add(cf);
    running_cash_usd += cf;
    pos += static_cast<double>(side) * clips;
    const double whole = static_cast<double>(whole_clips(pos));
    if (std::abs(pos - whole) <= kClipEps) {
      pos = whole;
    }
    const double not_usd = qty * fill_px;
    traded_notional += not_usd;
    if (is_maker) {
      ++maker_fills;
      maker_clips += clips;
      maker_notional += not_usd;
      maker_fees += fee_usd;
    } else {
      ++taker_fills;
      taker_clips_done += clips;
    }
    if (is_pickoff) {
      ++pickoff_fills;
    }
    int64_t lb = 0;
    if (last_fq_pos < nq && q_ts[last_fq_pos] < fill_ts) {
      int64_t step = 1;
      int64_t lo = last_fq_pos;
      int64_t hi = lo + 1;
      while (hi < nq && q_ts[hi] < fill_ts) {
        lo = hi;
        step <<= 1;
        hi = lo + step;
      }
      if (hi > nq) {
        hi = nq;
      }
      lb = static_cast<int64_t>(std::lower_bound(q_ts + lo, q_ts + hi, fill_ts) - q_ts);
    } else {
      lb = lower_bound_i64(q_ts, nq, fill_ts);
    }
    int64_t fq_pos = lb - 1;
    if (fq_pos < 0) {
      fq_pos = 0;
    } else if (fq_pos >= nq) {
      fq_pos = nq - 1;
    }
    last_fq_pos = fq_pos;
    const double fill_mid = 0.5 * (q_bp[fq_pos] + q_ap[fq_pos]);
    raw_fills.push_back(RawFill{
        fill_ts,
        side,
        qty,
        fill_px,
        fill_mid,
        fee_usd,
        is_maker,
        is_pickoff,
        depth_bps,
        clips,
    });
    if (is_maker) {
      // The bid is checked first, so an ask booked later may have filled earlier.
      const int64_t mature_ts = fill_ts + fb_mk_ms;
      auto slot = pending_mk.end();
      while (slot != pending_mk.begin() && (slot - 1)->mature_ts > mature_ts) {
        --slot;
      }
      pending_mk.insert(slot, PendingMarkout{
          mature_ts,
          fill_ts,
          side,
          depth_bps,
          fill_mid,
          is_pickoff,
      });
    }
  };

  // Run one resting order through a window; return whether it traded.
  auto work_order = [&](RestingOrder& order,
                        int64_t t_lo,
                        int64_t t_hi,
                        int64_t q_lo,
                        int64_t q_hi,
                        bool pickoff) -> bool {
    if (!order.active || order.remaining <= 0.0) {
      return false;
    }
    bool traded = false;
    const bool is_bid = order.side > 0;
    scan_resting_order(
        order, t_lo, t_hi, t_ts, t_px, t_qty, t_side, q_lo, q_hi, q_ts,
        is_bid ? q_bp : q_ap, is_bid ? q_bq : q_aq, is_bid ? q_ap : q_bp,
        clip_qty, conservative, [&](int64_t fts, double clips) {
          book_fill(fts, order.side, order.price, true, pickoff, order.depth_bps, clips);
          traded = true;
        });
    return traded;
  };

  // Monotonic cursors: act_ts[k] and dec_ts[k] are non-decreasing
  int64_t cur_act_q_ub = 0;
  int64_t cur_dec_q_ub = advance_upper_bound(q_ts, nq, 0, dec_ts[0]);
  int64_t cur_mat_q_ub = 0;

  for (int64_t k = 0; k < n_steps; ++k) {
    const int64_t ts_k = dec_ts[k];

    // 1. Deliver ONLY causally matured own-fill markouts (mature_ts <= ts_k)
    matured_buf.clear();
    while (!pending_mk.empty() && pending_mk.front().mature_ts <= ts_k) {
      const PendingMarkout pm = pending_mk.front();
      pending_mk.pop_front();
      if (cur_mat_q_ub == 0 || q_ts[cur_mat_q_ub - 1] <= pm.mature_ts) {
        cur_mat_q_ub = advance_upper_bound(q_ts, nq, cur_mat_q_ub, pm.mature_ts);
      } else {
        cur_mat_q_ub = upper_bound_i64(q_ts, nq, pm.mature_ts);
      }
      int64_t m_pos = cur_mat_q_ub - 1;
      if (m_pos < 0) {
        m_pos = 0;
      } else if (m_pos >= nq) {
        m_pos = nq - 1;
      }
      const double mat_mid = 0.5 * (q_bp[m_pos] + q_ap[m_pos]);
      const double mk_bps =
          static_cast<double>(pm.side) * 1e4 * (mat_mid - pm.fill_mid) / pm.fill_mid;
      matured_buf.push_back(MaturedMarkoutCpp{
          pm.fill_ts,
          pm.mature_ts,
          pm.side,
          pm.depth_bps,
          mk_bps,
          pm.is_pickoff,
      });
    }

    // 2. Inventory & trace accounting
    const double abs_q = std::abs(pos);
    inv_abs_sum += abs_q;
    if (abs_q > max_abs_inv) {
      max_abs_inv = abs_q;
    }
    if (trace_inv != nullptr && trace_mtm != nullptr) {
      trace_inv[k] = pos;
      trace_mtm[k] = running_cash_usd + pos * clip_qty * mid_arr[k];
    }

    // 3. Strategy decision at step k
    const QuoteActionCpp action = step_fn(k, whole_clips(pos), prev_fb, matured_buf);

    // 4. Execution over (dec_ts[k], dec_ts[k+1]]
    const int64_t act_ts_k = std::min(ts_k + cfg.latency_ms, end_ts);
    cur_act_q_ub = advance_upper_bound(q_ts, nq, cur_act_q_ub, act_ts_k);
    int64_t aq_pos = cur_act_q_ub - 1;
    if (aq_pos < 0) {
      aq_pos = 0;
    } else if (aq_pos >= nq) {
      aq_pos = nq - 1;
    }

    const int64_t i_start = fwd_tr_s[k];
    const int64_t i_end = fwd_tr_e[k];
    int64_t i_act = i_start;
    if (has_lat && i_end > i_start) {
      i_act = static_cast<int64_t>(
          std::upper_bound(t_ts + i_start, t_ts + i_end, act_ts_k) - t_ts);
    }

    const int64_t q_start = cur_dec_q_ub;
    const int64_t q_act = aq_pos + 1;
    cur_dec_q_ub = (k + 1 < n_steps)
                       ? advance_upper_bound(q_ts, nq, cur_dec_q_ub, dec_ts[k + 1])
                       : nq;
    const int64_t q_end = cur_dec_q_ub;

    // Phase A: Latency vulnerability window (dec_ts[k], act_ts[k]] on OLD quotes
    bool step_bid_pickoff = false;
    bool step_ask_pickoff = false;
    if (has_lat) {
      step_bid_pickoff = work_order(active_bid, i_start, i_act, q_start, q_act, true);
      step_ask_pickoff = work_order(active_ask, i_start, i_act, q_start, q_act, true);
    }
    bool step_filled_bid = step_bid_pickoff;
    bool step_filled_ask = step_ask_pickoff;

    // Phase B: Activation at act_ts[k]
    const double act_b = q_bp[aq_pos];
    const double act_bq = q_bq[aq_pos];
    const double act_a = q_ap[aq_pos];
    const double act_aq = q_aq[aq_pos];
    const double act_mid = 0.5 * (act_b + act_a);

    if (action.taker_clips != 0) {
      const int tk_side = (action.taker_clips > 0) ? 1 : -1;
      const double after = pos + static_cast<double>(tk_side);
      if (-qmax_d <= after && after <= qmax_d) {
        const double tk_px = (tk_side > 0) ? act_a : act_b;
        book_fill(act_ts_k, tk_side, tk_px, false, false, 0.0, 1.0);
      }
    }

    // Update resting bid: at most one clip, and never past the inventory limit
    const double bid_room = std::min(1.0, qmax_d - pos);
    RestingOrder new_bid;
    bool sub_bid = false;
    double bid_depth_bps = 0.0;
    if (action.bid_clips > 0 && action.has_bid && std::isfinite(action.bid_px) &&
        bid_room > kClipEps) {
      const double p_b = round_price_to_tick(action.bid_px, tick, 1);
      if (cfg.gtx_post_only && p_b >= act_a - kPriceEps) {
        ++gtx_rejects;
      } else {
        sub_bid = true;
        ++submitted_sides;
        bid_depth_bps = std::max(0.0, 1e4 * (act_mid - p_b) / act_mid);
        if (active_bid.active && active_bid.remaining > 0.0 &&
            std::abs(active_bid.price - p_b) <= kPriceEps) {
          new_bid = RestingOrder{
              true,
              1,
              p_b,
              bid_depth_bps,
              active_bid.queue_ahead,
              active_bid.require_strict_through,
              std::min(active_bid.remaining, bid_room),
          };
        } else if (!conservative) {
          new_bid = RestingOrder{true, 1, p_b, bid_depth_bps, 0.0, false, bid_room};
        } else if (p_b > act_b + kPriceEps) {
          new_bid = RestingOrder{true, 1, p_b, bid_depth_bps, 0.0, false, bid_room};
        } else if (std::abs(p_b - act_b) <= kPriceEps) {
          new_bid = RestingOrder{
              true, 1, p_b, bid_depth_bps, act_bq * q_keep_frac, false, bid_room};
        } else {
          const auto [q_ah, req_str] = l2_queue_at_price(tape, aq_pos, 1, p_b);
          new_bid = RestingOrder{
              true, 1, p_b, bid_depth_bps, q_ah * q_keep_frac, req_str, bid_room};
        }
      }
    }
    active_bid = new_bid;

    // Update resting ask: at most one clip, and never past the inventory limit
    const double ask_room = std::min(1.0, qmax_d + pos);
    RestingOrder new_ask;
    bool sub_ask = false;
    double ask_depth_bps = 0.0;
    if (action.ask_clips > 0 && action.has_ask && std::isfinite(action.ask_px) &&
        ask_room > kClipEps) {
      const double p_a = round_price_to_tick(action.ask_px, tick, -1);
      if (cfg.gtx_post_only && p_a <= act_b + kPriceEps) {
        ++gtx_rejects;
      } else {
        sub_ask = true;
        ++submitted_sides;
        ask_depth_bps = std::max(0.0, 1e4 * (p_a - act_mid) / act_mid);
        if (active_ask.active && active_ask.remaining > 0.0 &&
            std::abs(active_ask.price - p_a) <= kPriceEps) {
          new_ask = RestingOrder{
              true,
              -1,
              p_a,
              ask_depth_bps,
              active_ask.queue_ahead,
              active_ask.require_strict_through,
              std::min(active_ask.remaining, ask_room),
          };
        } else if (!conservative) {
          new_ask = RestingOrder{true, -1, p_a, ask_depth_bps, 0.0, false, ask_room};
        } else if (p_a < act_a - kPriceEps) {
          new_ask = RestingOrder{true, -1, p_a, ask_depth_bps, 0.0, false, ask_room};
        } else if (std::abs(p_a - act_a) <= kPriceEps) {
          new_ask = RestingOrder{
              true, -1, p_a, ask_depth_bps, act_aq * q_keep_frac, false, ask_room};
        } else {
          const auto [q_ah, req_str] = l2_queue_at_price(tape, aq_pos, -1, p_a);
          new_ask = RestingOrder{
              true, -1, p_a, ask_depth_bps, q_ah * q_keep_frac, req_str, ask_room};
        }
      }
    }
    active_ask = new_ask;

    // Phase C: Active quoting window (act_ts[k], dec_ts[k+1]]
    if (work_order(active_bid, i_act, i_end, q_act, q_end, false)) {
      step_filled_bid = true;
    }
    if (work_order(active_ask, i_act, i_end, q_act, q_end, false)) {
      step_filled_ask = true;
    }

    prev_fb = FeedbackCpp{
        sub_bid,
        sub_ask,
        bid_depth_bps,
        ask_depth_bps,
        step_filled_bid,
        step_filled_ask,
        step_bid_pickoff,
        step_ask_pickoff,
    };
  }

  // ---- Terminal Liquidation & Exact Waterfall Reconciliation ----
  const double end_b = q_bp[nq - 1];
  const double end_a = q_ap[nq - 1];
  const double end_mid = 0.5 * (end_b + end_a);
  const double q_term_qty = pos * clip_qty;

  double liq_cost_usd = 0.0;
  if (pos > 0.0) {
    const double liq_spread = q_term_qty * (end_mid - end_b);
    const double liq_fee = q_term_qty * end_b * taker_fee_rate;
    liq_cost_usd = liq_spread + liq_fee;
  } else if (pos < 0.0) {
    const double abs_q_qty = std::abs(q_term_qty);
    const double liq_spread = abs_q_qty * (end_a - end_mid);
    const double liq_fee = abs_q_qty * end_a * taker_fee_rate;
    liq_cost_usd = liq_spread + liq_fee;
  }

  const double cash_usd = cash_fsum.sum();
  const double net_pnl_usd = cash_usd + q_term_qty * end_mid - liq_cost_usd;

  ExactSum spread_fsum;
  ExactSum markout_fsum;
  ExactSum resid_fsum;
  ExactSum fee_fsum;

  const std::size_t n_h = cfg.horizons_ms.size();
  std::size_t prim_hi = 0;
  for (std::size_t hi = 0; hi < n_h; ++hi) {
    if (cfg.horizons_ms[hi] == cfg.primary_markout_ms) {
      prim_hi = hi;
      break;
    }
  }

  std::vector<double> mk_sums(n_h, 0.0);
  double mk_wts = 0.0;
  std::array<std::vector<double>, 3> mk_depth_sums = {
      std::vector<double>(n_h, 0.0),
      std::vector<double>(n_h, 0.0),
      std::vector<double>(n_h, 0.0),
  };
  std::array<double, 3> mk_depth_wts{};

  ReplayOutput out;
  if (cfg.record_fills) {
    out.fill_markouts.resize(raw_fills.size() * n_h);
  }

  std::vector<int64_t> cur_h_ub(n_h, 0);
  for (std::size_t fi = 0; fi < raw_fills.size(); ++fi) {
    const RawFill& f = raw_fills[fi];
    const double dq = static_cast<double>(f.side) * f.qty;
    const int bucket = (f.depth_bps < 1.0) ? 0 : ((f.depth_bps < 3.0) ? 1 : 2);
    double m_star = f.mid_at_fill;
    if (f.is_maker) {
      mk_wts += f.clips;
      mk_depth_wts[bucket] += f.clips;
    }

    for (std::size_t hi = 0; hi < n_h; ++hi) {
      const int64_t target_ts = std::min(f.ts_ms + cfg.horizons_ms[hi], end_ts);
      int64_t ub = cur_h_ub[hi];
      if (ub == 0 || q_ts[ub - 1] <= target_ts) {
        ub = advance_upper_bound(q_ts, nq, ub, target_ts);
      } else {
        ub = upper_bound_i64(q_ts, nq, target_ts);
      }
      cur_h_ub[hi] = ub;
      int64_t idx_h = ub - 1;
      if (idx_h < 0) {
        idx_h = 0;
      } else if (idx_h >= nq) {
        idx_h = nq - 1;
      }
      const double m_h = 0.5 * (q_bp[idx_h] + q_ap[idx_h]);
      if (hi == prim_hi) {
        m_star = m_h;
      }
      const double mk_val =
          static_cast<double>(f.side) * 1e4 * (m_h - f.mid_at_fill) / f.mid_at_fill;
      if (cfg.record_fills) {
        out.fill_markouts[fi * n_h + hi] = mk_val;
      }
      if (f.is_maker) {
        mk_sums[hi] += f.clips * mk_val;
        mk_depth_sums[bucket][hi] += f.clips * mk_val;
      }
    }

    spread_fsum.add(dq * (f.mid_at_fill - f.price));
    markout_fsum.add(dq * (m_star - f.mid_at_fill));
    resid_fsum.add(dq * (end_mid - m_star));
    fee_fsum.add(f.fee_usd);
  }

  const double spread_cap_usd = spread_fsum.sum();
  const double markout_usd = markout_fsum.sum();
  const double resid_inv_usd = resid_fsum.sum();
  const double total_fees_usd = fee_fsum.sum();
  const double reconciled_usd =
      spread_cap_usd + markout_usd + resid_inv_usd - total_fees_usd - liq_cost_usd;
  const double recon_err_usd = net_pnl_usd - reconciled_usd;

  const double day_scale = 1e4 / capital_usd;
  const double not_scale = (traded_notional > 0.0) ? (1e4 / traded_notional) : 0.0;
  const double total_clips = maker_clips + taker_clips_done;
  const double mean_abs_inv = inv_abs_sum / static_cast<double>(n_steps);
  const double duration_s =
      static_cast<double>(n_steps) * (static_cast<double>(cfg.decision_interval_ms) / 1000.0);
  const double avg_hold_s =
      (total_clips > 0.0)
          ? ((mean_abs_inv * duration_s) / (0.5 * total_clips))
          : 0.0;

  out.n_steps = n_steps;
  out.clip_qty = clip_qty;
  out.capital_usd = capital_usd;
  out.traded_notional_usd = traded_notional;
  out.maker_notional_usd = maker_notional;
  out.maker_fees_usd = maker_fees;
  out.net_pnl_usd = net_pnl_usd;
  out.reconciled_pnl_usd = reconciled_usd;
  out.reconciliation_error_usd = recon_err_usd;
  out.spread_capture_usd = spread_cap_usd;
  out.markout_pnl_usd = markout_usd;
  out.residual_inventory_pnl_usd = resid_inv_usd;
  out.fees_usd = total_fees_usd;
  out.liquidation_cost_usd = liq_cost_usd;
  out.net_pnl_bps_day = net_pnl_usd * day_scale;
  out.net_pnl_bps_notional = net_pnl_usd * not_scale;
  out.spread_capture_bps_notional = spread_cap_usd * not_scale;
  out.markout_bps_notional = markout_usd * not_scale;
  out.residual_inventory_bps_notional = resid_inv_usd * not_scale;
  out.fees_bps_notional = total_fees_usd * not_scale;
  out.liquidation_bps_notional = liq_cost_usd * not_scale;
  out.reconciliation_error_bps_day = recon_err_usd * day_scale;
  out.maker_fills = maker_fills;
  out.maker_clips = maker_clips;
  out.taker_fills = taker_fills;
  out.latency_pickoff_fills = pickoff_fills;
  out.submitted_sides = submitted_sides;
  out.fill_rate = (submitted_sides > 0)
                      ? (maker_clips / static_cast<double>(submitted_sides))
                      : 0.0;
  out.gtx_rejects = gtx_rejects;
  out.terminal_inventory_clips = pos;
  out.mean_abs_inventory_clips = mean_abs_inv;
  out.max_abs_inventory_clips = max_abs_inv;
  out.avg_holding_time_s = avg_hold_s;

  out.markout_curve.resize(n_h);
  for (std::size_t hi = 0; hi < n_h; ++hi) {
    out.markout_curve[hi] = (mk_wts > 0.0) ? (mk_sums[hi] / mk_wts) : 0.0;
  }
  for (int b = 0; b < 3; ++b) {
    out.markout_by_depth[b].resize(n_h);
    for (std::size_t hi = 0; hi < n_h; ++hi) {
      out.markout_by_depth[b][hi] =
          (mk_depth_wts[b] > 0.0) ? (mk_depth_sums[b][hi] / mk_depth_wts[b]) : 0.0;
    }
  }
  if (cfg.record_fills) {
    out.fills = std::move(raw_fills);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Strategy parameters, calibration, and online 3-state HMM filter (B0..M2 + hooks)
// ---------------------------------------------------------------------------

struct CalibCpp {
  double sigma_bps_per_sqrt_s = 1.0;
  double kappa_per_bps = 0.5;
  double static_adverse_selection_bps = 0.0;
  double alpha_cap_bps = 5.0;
  std::array<double, 4> alpha_x_mean{};
  std::array<double, 4> alpha_x_std{1.0, 1.0, 1.0, 1.0};
  std::array<double, 4> alpha_beta{};

  [[nodiscard]] inline double predict_alpha_bps(
      double l1_imbalance,
      double microprice_skew_bps,
      double ewma_ofi_5s,
      double ewma_ret_3s) const noexcept {
    const double ms = clamp_d(microprice_skew_bps, -5.0, 5.0);
    const double er = clamp_d(ewma_ret_3s, -10.0, 10.0);
    const double pred =
        ((l1_imbalance - alpha_x_mean[0]) / alpha_x_std[0]) * alpha_beta[0] +
        ((ms - alpha_x_mean[1]) / alpha_x_std[1]) * alpha_beta[1] +
        ((ewma_ofi_5s - alpha_x_mean[2]) / alpha_x_std[2]) * alpha_beta[2] +
        ((er - alpha_x_mean[3]) / alpha_x_std[3]) * alpha_beta[3];
    return clamp_d(pred, -alpha_cap_bps, alpha_cap_bps);
  }
};

struct HmmParamsCpp {
  std::array<double, 4> obs_mean{};
  std::array<double, 4> obs_std{1.0, 1.0, 1.0, 1.0};
  std::array<double, 3> pi{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
  std::array<double, 9> trans{};
  std::array<double, 12> emit_mean{};
  std::array<double, 12> emit_iv{};
  std::array<double, 3> emit_ld{};
  std::array<double, 3> r_sig{};
  std::array<double, 3> r_a{};
  std::array<double, 3> r_k{};
  std::array<double, 3> r_as{};
  std::array<double, 3> mk1_m{};
  std::array<double, 3> mk1_iv{};
  std::array<double, 3> mk1_ld{};
  double public_obs_weight = 0.25;
  double private_fill_weight = 0.35;
  double private_markout_weight = 0.60;
};

struct StrategyParamsCpp {
  double gamma = 0.05;
  double tau_eff_s = 10.0;
  double alpha_weight = 1.5;
  double as_weight = 0.75;
  double min_half_spread_bps = 0.25;
  double max_half_spread_bps = 12.0;
  double toxic_gamma_mult = 1.0;
  double toxic_pull_threshold = 0.50;
  double toxic_hard_threshold = 0.72;
  double l1_side_filter = 0.35;
  double private_toxicity_boost = 0.12;
  double private_pickoff_boost = 0.25;
  int probe_gap_steps = 30;
  double emergency_taker_frac = 1.1;
};

struct StrategyFinalState {
  bool valid = false;
  bool is_hmm = false;
  bool initialized = false;
  double ewma_var = 0.0;
  double ewma_ofi = 0.0;
  double ewma_ret = 0.0;
  double ewma_sweep = 0.0;
  double ewma_impact = 0.0;
  std::array<double, 3> belief{};
  std::array<double, 3> log_belief{};
  double private_markout_ewma = 0.0;
  double private_pickoff_ewma = 0.0;
  int steps_since_quote = 0;
};

struct OnlineToxicityFilterCpp {
  const HmmParamsCpp* hp = nullptr;
  double dt_s = 1.0;
  bool use_private_feedback = false;
  double alpha_10s = 0.0;
  double alpha_5s = 0.0;
  double alpha_3s = 0.0;

  double b0 = 0.0;
  double b1 = 0.0;
  double b2 = 0.0;
  double lb0 = 0.0;
  double lb1 = 0.0;
  double lb2 = 0.0;
  bool initialized = false;
  double ewma_var_10s = 0.0;
  double ewma_ofi_5s = 0.0;
  double ewma_ret_3s = 0.0;
  double ewma_sweep_5s = 0.0;
  double ewma_impact_5s = 0.0;
  double private_markout_ewma = 0.0;
  double private_pickoff_ewma = 0.0;
  int steps_since_quote = 0;

  void init(const HmmParamsCpp& params, double dt, bool use_priv) noexcept {
    hp = &params;
    dt_s = dt;
    use_private_feedback = use_priv;
    alpha_10s = 1.0 - std::exp(-kLn2 / (10.0 / dt_s));
    alpha_5s = 1.0 - std::exp(-kLn2 / (5.0 / dt_s));
    alpha_3s = 1.0 - std::exp(-kLn2 / (3.0 / dt_s));
    reset();
  }

  void reset() noexcept {
    b0 = hp->pi[0];
    b1 = hp->pi[1];
    b2 = hp->pi[2];
    lb0 = std::log(clamp_d(b0, 1e-12, 1.0));
    lb1 = std::log(clamp_d(b1, 1e-12, 1.0));
    lb2 = std::log(clamp_d(b2, 1e-12, 1.0));
    initialized = false;
    ewma_var_10s = (hp->r_sig[1] * hp->r_sig[1]) * dt_s;
    ewma_ofi_5s = 0.0;
    ewma_ret_3s = 0.0;
    ewma_sweep_5s = 0.0;
    ewma_impact_5s = 0.0;
    private_markout_ewma = 0.0;
    private_pickoff_ewma = 0.0;
    steps_since_quote = 0;
  }

  void update(
      double ret,
      double vol_imbal,
      double sweep_ticks,
      double pub_impact,
      const FeedbackCpp& fb,
      const std::vector<MaturedMarkoutCpp>& matured) noexcept {
    const double sq = ret * ret;
    if (!initialized) {
      ewma_var_10s = (sq > 1e-4) ? sq : 1e-4;
      ewma_ofi_5s = vol_imbal;
      ewma_ret_3s = ret;
      ewma_sweep_5s = sweep_ticks;
      ewma_impact_5s = pub_impact;
      initialized = true;
    } else {
      ewma_var_10s = alpha_10s * sq + (1.0 - alpha_10s) * ewma_var_10s;
      ewma_ofi_5s = alpha_5s * vol_imbal + (1.0 - alpha_5s) * ewma_ofi_5s;
      ewma_ret_3s = alpha_3s * ret + (1.0 - alpha_3s) * ewma_ret_3s;
      ewma_sweep_5s = alpha_5s * sweep_ticks + (1.0 - alpha_5s) * ewma_sweep_5s;
      ewma_impact_5s = alpha_5s * pub_impact + (1.0 - alpha_5s) * ewma_impact_5s;
    }

    const double sigma_10s =
        std::sqrt(((ewma_var_10s > 1e-6) ? ewma_var_10s : 1e-6) / dt_s);
    const double imp = clamp_d(ewma_impact_5s, -5.0, 15.0);
    const double z0 =
        clamp_d((std::log(sigma_10s + 0.05) - hp->obs_mean[0]) / hp->obs_std[0],
                -6.0,
                6.0);
    const double z1 = clamp_d(
        (std::abs(ewma_ofi_5s) - hp->obs_mean[1]) / hp->obs_std[1], -6.0, 6.0);
    const double z2 = clamp_d(
        (std::log(ewma_sweep_5s + 0.05) - hp->obs_mean[2]) / hp->obs_std[2],
        -6.0,
        6.0);
    const double z3 =
        clamp_d((imp - hp->obs_mean[3]) / hp->obs_std[3], -6.0, 6.0);

    const auto& tr = hp->trans;
    const double pr0 =
        std::max(b0 * tr[0] + b1 * tr[3] + b2 * tr[6], 1e-15);
    const double pr1 =
        std::max(b0 * tr[1] + b1 * tr[4] + b2 * tr[7], 1e-15);
    const double pr2 =
        std::max(b0 * tr[2] + b1 * tr[5] + b2 * tr[8], 1e-15);

    const double w_pub = hp->public_obs_weight;
    const auto& em = hp->emit_mean;
    const auto& iv = hp->emit_iv;
    const auto& ld = hp->emit_ld;

    auto quad = [&](int s) noexcept {
      const int o = s * 4;
      const double d0 = z0 - em[o + 0];
      const double d1 = z1 - em[o + 1];
      const double d2 = z2 - em[o + 2];
      const double d3 = z3 - em[o + 3];
      return ld[s] + (d0 * d0) * iv[o + 0] + (d1 * d1) * iv[o + 1] +
             (d2 * d2) * iv[o + 2] + (d3 * d3) * iv[o + 3];
    };

    double lp0 = std::log(pr0) - 0.5 * w_pub * quad(0);
    double lp1 = std::log(pr1) - 0.5 * w_pub * quad(1);
    double lp2 = std::log(pr2) - 0.5 * w_pub * quad(2);

    if (fb.submitted_bid || fb.submitted_ask) {
      steps_since_quote = 0;
    } else {
      ++steps_since_quote;
    }

    if (use_private_feedback) {
      const double w_fill = hp->private_fill_weight;
      auto apply_side = [&](bool submitted, bool filled, double depth) noexcept {
        if (!submitted) {
          return;
        }
        const double p0 = clamp_d(
            1.0 - std::exp(-hp->r_a[0] * std::exp(-hp->r_k[0] * depth) * dt_s),
            1e-4,
            1.0 - 1e-4);
        const double p1 = clamp_d(
            1.0 - std::exp(-hp->r_a[1] * std::exp(-hp->r_k[1] * depth) * dt_s),
            1e-4,
            1.0 - 1e-4);
        const double p2 = clamp_d(
            1.0 - std::exp(-hp->r_a[2] * std::exp(-hp->r_k[2] * depth) * dt_s),
            1e-4,
            1.0 - 1e-4);
        if (filled) {
          lp0 += w_fill * std::log(p0);
          lp1 += w_fill * std::log(p1);
          lp2 += w_fill * std::log(p2);
        } else {
          lp0 += w_fill * std::log1p(-p0);
          lp1 += w_fill * std::log1p(-p1);
          lp2 += w_fill * std::log1p(-p2);
        }
      };
      apply_side(fb.submitted_bid, fb.filled_bid, fb.bid_depth_bps);
      apply_side(fb.submitted_ask, fb.filled_ask, fb.ask_depth_bps);

      const bool any_pickoff = fb.bid_pickoff || fb.ask_pickoff;
      private_pickoff_ewma =
          0.20 * (any_pickoff ? 1.0 : 0.0) + 0.80 * private_pickoff_ewma;
      if (any_pickoff) {
        lp0 -= 0.45;
        lp1 += 0.05;
        lp2 += 0.40;
      }

      if (!matured.empty()) {
        const double w_mk_base = hp->private_markout_weight;
        for (const auto& mk : matured) {
          const double val = clamp_d(mk.markout_bps, -20.0, 20.0);
          private_markout_ewma = 0.25 * val + 0.75 * private_markout_ewma;
          const double w_mk = w_mk_base * (mk.is_pickoff ? 1.5 : 1.0);
          const double d0 = val - hp->mk1_m[0];
          const double d1 = val - hp->mk1_m[1];
          const double d2 = val - hp->mk1_m[2];
          lp0 -= 0.5 * w_mk * (hp->mk1_ld[0] + (d0 * d0) * hp->mk1_iv[0]);
          lp1 -= 0.5 * w_mk * (hp->mk1_ld[1] + (d1 * d1) * hp->mk1_iv[1]);
          lp2 -= 0.5 * w_mk * (hp->mk1_ld[2] + (d2 * d2) * hp->mk1_iv[2]);
        }
      }
    }

    const double m_lp =
        (lp0 >= lp1 && lp0 >= lp2) ? lp0 : ((lp1 >= lp2) ? lp1 : lp2);
    const double e0 = std::exp(lp0 - m_lp);
    const double e1 = std::exp(lp1 - m_lp);
    const double e2 = std::exp(lp2 - m_lp);
    const double sum_e = e0 + e1 + e2;
    const double inv_s = 1.0 / sum_e;
    b0 = e0 * inv_s;
    b1 = e1 * inv_s;
    b2 = e2 * inv_s;
    const double lse = m_lp + std::log(sum_e);
    lb0 = lp0 - lse;
    lb1 = lp1 - lse;
    lb2 = lp2 - lse;
  }

  [[nodiscard]] inline double sigma_10s_bps() const noexcept {
    return std::sqrt(((ewma_var_10s > 1e-6) ? ewma_var_10s : 1e-6) / dt_s);
  }
  [[nodiscard]] inline double expected_sigma_bps() const noexcept {
    return b0 * hp->r_sig[0] + b1 * hp->r_sig[1] + b2 * hp->r_sig[2];
  }
  [[nodiscard]] inline double expected_adverse_selection_bps() const noexcept {
    return b0 * hp->r_as[0] + b1 * hp->r_as[1] + b2 * hp->r_as[2];
  }
};

// ---------------------------------------------------------------------------
// Python argument parsers & output packers
// ---------------------------------------------------------------------------

bool parse_tape(PyObject* tape_tuple, TapeView& tv) {
  PyObject* o_qts = nullptr;
  PyObject* o_qbp = nullptr;
  PyObject* o_qbq = nullptr;
  PyObject* o_qap = nullptr;
  PyObject* o_qaq = nullptr;
  PyObject* o_tts = nullptr;
  PyObject* o_tpx = nullptr;
  PyObject* o_tqty = nullptr;
  PyObject* o_tside = nullptr;
  double tick_size = 0.0;
  PyObject* o_l2bp = nullptr;
  PyObject* o_l2bq = nullptr;
  PyObject* o_l2ap = nullptr;
  PyObject* o_l2aq = nullptr;
  if (!PyArg_ParseTuple(
          tape_tuple,
          "OOOOOOOOOdOOOO",
          &o_qts,
          &o_qbp,
          &o_qbq,
          &o_qap,
          &o_qaq,
          &o_tts,
          &o_tpx,
          &o_tqty,
          &o_tside,
          &tick_size,
          &o_l2bp,
          &o_l2bq,
          &o_l2ap,
          &o_l2aq)) {
    return false;
  }
  if (!tv.q_ts.acquire_1d(o_qts, false, "quote_ts_ms")) return false;
  tv.nq = tv.q_ts.size();
  if (tv.nq < 2) {
    PyErr_SetString(PyExc_ValueError, "Tape requires at least 2 quotes");
    return false;
  }
  if (!tv.q_bp.acquire_1d(o_qbp, false, "bid_px", tv.nq)) return false;
  if (!tv.q_bq.acquire_1d(o_qbq, false, "bid_qty", tv.nq)) return false;
  if (!tv.q_ap.acquire_1d(o_qap, false, "ask_px", tv.nq)) return false;
  if (!tv.q_aq.acquire_1d(o_qaq, false, "ask_qty", tv.nq)) return false;
  if (!tv.t_ts.acquire_1d(o_tts, false, "trade_ts_ms")) return false;
  tv.nt = tv.t_ts.size();
  if (!tv.t_px.acquire_1d(o_tpx, false, "trade_px", tv.nt)) return false;
  if (!tv.t_qty.acquire_1d(o_tqty, false, "trade_qty", tv.nt)) return false;
  if (!tv.t_side.acquire_1d(o_tside, false, "trade_side", tv.nt)) return false;
  if (!(tick_size > 0.0)) {
    PyErr_SetString(PyExc_ValueError, "tick_size must be > 0");
    return false;
  }
  tv.tick_size = tick_size;

  if (o_l2bp != Py_None && o_l2bq != Py_None && o_l2ap != Py_None &&
      o_l2aq != Py_None) {
    if (!tv.l2_bp.acquire_2d(o_l2bp, false, "l2_bid_px", tv.nq)) return false;
    tv.n_l2_levels = tv.l2_bp.dim1();
    if (!tv.l2_bq.acquire_2d(o_l2bq, false, "l2_bid_qty", tv.nq, tv.n_l2_levels))
      return false;
    if (!tv.l2_ap.acquire_2d(o_l2ap, false, "l2_ask_px", tv.nq, tv.n_l2_levels))
      return false;
    if (!tv.l2_aq.acquire_2d(o_l2aq, false, "l2_ask_qty", tv.nq, tv.n_l2_levels))
      return false;
    tv.has_l2 = tv.n_l2_levels > 0;
  }
  return true;
}

bool parse_index(PyObject* idx_tuple, IndexView& iv) {
  PyObject* o_dects = nullptr;
  PyObject* o_bp = nullptr;
  PyObject* o_bq = nullptr;
  PyObject* o_ap = nullptr;
  PyObject* o_aq = nullptr;
  PyObject* o_mid = nullptr;
  PyObject* o_l1 = nullptr;
  PyObject* o_micro = nullptr;
  PyObject* o_ret = nullptr;
  PyObject* o_vi = nullptr;
  PyObject* o_sw = nullptr;
  PyObject* o_imp = nullptr;
  PyObject* o_fms = nullptr;
  PyObject* o_fmb = nullptr;
  PyObject* o_fts = nullptr;
  PyObject* o_fte = nullptr;
  if (!PyArg_ParseTuple(
          idx_tuple,
          "OOOOOOOOOOOOOOOO",
          &o_dects,
          &o_bp,
          &o_bq,
          &o_ap,
          &o_aq,
          &o_mid,
          &o_l1,
          &o_micro,
          &o_ret,
          &o_vi,
          &o_sw,
          &o_imp,
          &o_fms,
          &o_fmb,
          &o_fts,
          &o_fte)) {
    return false;
  }
  if (!iv.dec_ts.acquire_1d(o_dects, false, "decision_ts")) return false;
  iv.n_steps = iv.dec_ts.size();
  if (iv.n_steps < 2) {
    PyErr_SetString(PyExc_ValueError, "ReplayIndex requires at least 2 steps");
    return false;
  }
  if (!iv.bp.acquire_1d(o_bp, false, "index.bid_px", iv.n_steps)) return false;
  if (!iv.bq.acquire_1d(o_bq, false, "index.bid_qty", iv.n_steps)) return false;
  if (!iv.ap.acquire_1d(o_ap, false, "index.ask_px", iv.n_steps)) return false;
  if (!iv.aq.acquire_1d(o_aq, false, "index.ask_qty", iv.n_steps)) return false;
  if (!iv.mid.acquire_1d(o_mid, false, "index.mid_px", iv.n_steps)) return false;
  if (!iv.l1_imbal.acquire_1d(o_l1, false, "index.l1_imbalance", iv.n_steps))
    return false;
  if (!iv.micro_skew.acquire_1d(
          o_micro, false, "index.microprice_skew_bps", iv.n_steps))
    return false;
  if (!iv.mid_ret.acquire_1d(o_ret, false, "index.mid_ret_bps", iv.n_steps))
    return false;
  if (!iv.vol_imbal.acquire_1d(o_vi, false, "index.vol_imbalance", iv.n_steps))
    return false;
  if (!iv.sweep_ticks.acquire_1d(
          o_sw, false, "index.sweep_intensity_ticks", iv.n_steps))
    return false;
  if (!iv.pub_impact.acquire_1d(
          o_imp, false, "index.public_1s_impact_bps", iv.n_steps))
    return false;
  if (!iv.fwd_min_sell.acquire_1d(
          o_fms, false, "index._fwd_min_sell_px", iv.n_steps))
    return false;
  if (!iv.fwd_max_buy.acquire_1d(
          o_fmb, false, "index._fwd_max_buy_px", iv.n_steps))
    return false;
  if (!iv.fwd_tr_s.acquire_1d(o_fts, false, "index._fwd_tr_start", iv.n_steps))
    return false;
  if (!iv.fwd_tr_e.acquire_1d(o_fte, false, "index._fwd_tr_end", iv.n_steps))
    return false;
  return true;
}

bool parse_config(PyObject* cfg_tuple, ConfigCpp& cfg) {
  long long dec_ms = 0;
  long long lat_ms = 0;
  int cons = 1;
  double mk_fee = 0.0;
  double tk_fee = 0.0;
  double notional = 0.0;
  int qmax = 0;
  PyObject* o_horizons = nullptr;
  long long prim_ms = 0;
  long long fb_ms = 0;
  int gtx = 1;
  double q_cancel = 0.0;
  int rec_trace = 0;
  int rec_fills = 1;
  if (!PyArg_ParseTuple(
          cfg_tuple,
          "LLpdddiOLLpdpp",
          &dec_ms,
          &lat_ms,
          &cons,
          &mk_fee,
          &tk_fee,
          &notional,
          &qmax,
          &o_horizons,
          &prim_ms,
          &fb_ms,
          &gtx,
          &q_cancel,
          &rec_trace,
          &rec_fills)) {
    return false;
  }
  BufferView<int64_t> h_view;
  if (!h_view.acquire_1d(o_horizons, false, "markout_horizons_ms")) return false;
  cfg.decision_interval_ms = static_cast<int64_t>(dec_ms);
  cfg.latency_ms = static_cast<int64_t>(lat_ms);
  cfg.conservative = (cons != 0);
  cfg.maker_fee_bps = mk_fee;
  cfg.taker_fee_bps = tk_fee;
  cfg.order_notional_usd = notional;
  cfg.max_inventory_clips = qmax;
  cfg.horizons_ms.assign(h_view.cdata(), h_view.cdata() + h_view.size());
  cfg.primary_markout_ms = static_cast<int64_t>(prim_ms);
  cfg.feedback_markout_ms = static_cast<int64_t>(fb_ms);
  cfg.gtx_post_only = (gtx != 0);
  cfg.queue_cancel_fraction = q_cancel;
  cfg.record_trace = (rec_trace != 0);
  cfg.record_fills = (rec_fills != 0);
  return true;
}

bool set_dict_double(PyObject* d, const char* k, double v) {
  PyObject* o = PyFloat_FromDouble(v);
  if (o == nullptr) return false;
  const int rc = PyDict_SetItemString(d, k, o);
  Py_DECREF(o);
  return rc == 0;
}

bool set_dict_i64(PyObject* d, const char* k, int64_t v) {
  PyObject* o = PyLong_FromLongLong(static_cast<long long>(v));
  if (o == nullptr) return false;
  const int rc = PyDict_SetItemString(d, k, o);
  Py_DECREF(o);
  return rc == 0;
}

bool set_dict_steal(PyObject* d, const char* k, PyObject* val) {
  if (val == nullptr) return false;
  const int rc = PyDict_SetItemString(d, k, val);
  Py_DECREF(val);
  return rc == 0;
}

PyObject* pack_replay_output(
    const ReplayOutput& out,
    const ConfigCpp& cfg,
    PyObject* fill_record_cls,
    const StrategyFinalState* final_state = nullptr) {
  PyObject* d = PyDict_New();
  if (d == nullptr) return nullptr;

  bool ok = true;
  ok = ok && set_dict_i64(d, "n_steps", out.n_steps);
  ok = ok && set_dict_double(d, "clip_qty", out.clip_qty);
  ok = ok && set_dict_double(d, "capital_usd", out.capital_usd);
  ok = ok && set_dict_double(d, "traded_notional_usd", out.traded_notional_usd);
  ok = ok && set_dict_double(d, "maker_notional_usd", out.maker_notional_usd);
  ok = ok && set_dict_double(d, "maker_fees_usd", out.maker_fees_usd);
  ok = ok && set_dict_double(d, "net_pnl_usd", out.net_pnl_usd);
  ok = ok && set_dict_double(d, "reconciled_pnl_usd", out.reconciled_pnl_usd);
  ok = ok && set_dict_double(d, "reconciliation_error_usd", out.reconciliation_error_usd);
  ok = ok && set_dict_double(d, "spread_capture_usd", out.spread_capture_usd);
  ok = ok && set_dict_double(d, "markout_pnl_usd", out.markout_pnl_usd);
  ok = ok &&
       set_dict_double(d, "residual_inventory_pnl_usd", out.residual_inventory_pnl_usd);
  ok = ok && set_dict_double(d, "fees_usd", out.fees_usd);
  ok = ok && set_dict_double(d, "liquidation_cost_usd", out.liquidation_cost_usd);
  ok = ok && set_dict_double(d, "net_pnl_bps_day", out.net_pnl_bps_day);
  ok = ok && set_dict_double(d, "net_pnl_bps_notional", out.net_pnl_bps_notional);
  ok = ok && set_dict_double(
                 d, "spread_capture_bps_notional", out.spread_capture_bps_notional);
  ok = ok && set_dict_double(d, "markout_bps_notional", out.markout_bps_notional);
  ok = ok && set_dict_double(
                 d,
                 "residual_inventory_bps_notional",
                 out.residual_inventory_bps_notional);
  ok = ok && set_dict_double(d, "fees_bps_notional", out.fees_bps_notional);
  ok = ok &&
       set_dict_double(d, "liquidation_bps_notional", out.liquidation_bps_notional);
  ok = ok && set_dict_double(
                 d, "reconciliation_error_bps_day", out.reconciliation_error_bps_day);
  ok = ok && set_dict_i64(d, "maker_fills", out.maker_fills);
  ok = ok && set_dict_double(d, "maker_clips", out.maker_clips);
  ok = ok && set_dict_i64(d, "taker_fills", out.taker_fills);
  ok = ok && set_dict_i64(d, "latency_pickoff_fills", out.latency_pickoff_fills);
  ok = ok && set_dict_i64(d, "submitted_sides", out.submitted_sides);
  ok = ok && set_dict_double(d, "fill_rate", out.fill_rate);
  ok = ok && set_dict_i64(d, "gtx_rejects", out.gtx_rejects);
  ok = ok && set_dict_double(
                 d, "terminal_inventory_clips", out.terminal_inventory_clips);
  ok = ok && set_dict_double(
                 d, "mean_abs_inventory_clips", out.mean_abs_inventory_clips);
  ok = ok && set_dict_double(
                 d, "max_abs_inventory_clips", out.max_abs_inventory_clips);
  ok = ok && set_dict_double(d, "avg_holding_time_s", out.avg_holding_time_s);

  if (!ok) {
    Py_DECREF(d);
    return nullptr;
  }

  // Pre-build horizon PyLong keys
  const std::size_t n_h = cfg.horizons_ms.size();
  std::vector<PyObject*> h_keys(n_h, nullptr);
  for (std::size_t hi = 0; hi < n_h; ++hi) {
    h_keys[hi] = PyLong_FromLongLong(static_cast<long long>(cfg.horizons_ms[hi]));
    if (h_keys[hi] == nullptr) {
      for (std::size_t j = 0; j < hi; ++j) Py_DECREF(h_keys[j]);
      Py_DECREF(d);
      return nullptr;
    }
  }
  auto cleanup_hkeys = [&]() {
    for (PyObject* k : h_keys) Py_XDECREF(k);
  };

  // markout_curve_bps dict
  PyObject* mk_curve_d = PyDict_New();
  if (mk_curve_d == nullptr) {
    cleanup_hkeys();
    Py_DECREF(d);
    return nullptr;
  }
  for (std::size_t hi = 0; hi < n_h; ++hi) {
    PyObject* v = PyFloat_FromDouble(out.markout_curve[hi]);
    if (v == nullptr || PyDict_SetItem(mk_curve_d, h_keys[hi], v) != 0) {
      Py_XDECREF(v);
      Py_DECREF(mk_curve_d);
      cleanup_hkeys();
      Py_DECREF(d);
      return nullptr;
    }
    Py_DECREF(v);
  }
  if (!set_dict_steal(d, "markout_curve_bps", mk_curve_d)) {
    cleanup_hkeys();
    Py_DECREF(d);
    return nullptr;
  }

  // markout_by_depth_bps dict
  static constexpr const char* kBuckets[3] = {
      "touch_0_1bp", "near_1_3bp", "deep_3bp_plus"};
  PyObject* mk_depth_d = PyDict_New();
  if (mk_depth_d == nullptr) {
    cleanup_hkeys();
    Py_DECREF(d);
    return nullptr;
  }
  for (int b = 0; b < 3; ++b) {
    PyObject* bd = PyDict_New();
    if (bd == nullptr) {
      Py_DECREF(mk_depth_d);
      cleanup_hkeys();
      Py_DECREF(d);
      return nullptr;
    }
    for (std::size_t hi = 0; hi < n_h; ++hi) {
      PyObject* v = PyFloat_FromDouble(out.markout_by_depth[b][hi]);
      if (v == nullptr || PyDict_SetItem(bd, h_keys[hi], v) != 0) {
        Py_XDECREF(v);
        Py_DECREF(bd);
        Py_DECREF(mk_depth_d);
        cleanup_hkeys();
        Py_DECREF(d);
        return nullptr;
      }
      Py_DECREF(v);
    }
    if (!set_dict_steal(mk_depth_d, kBuckets[b], bd)) {
      Py_DECREF(mk_depth_d);
      cleanup_hkeys();
      Py_DECREF(d);
      return nullptr;
    }
  }
  if (!set_dict_steal(d, "markout_by_depth_bps", mk_depth_d)) {
    cleanup_hkeys();
    Py_DECREF(d);
    return nullptr;
  }

  // Build tuple[FillRecord, ...] directly via PyObject_Vectorcall
  PyObject* fills_tuple = nullptr;
  if (cfg.record_fills && fill_record_cls != nullptr && fill_record_cls != Py_None) {
    const Py_ssize_t nf = static_cast<Py_ssize_t>(out.fills.size());
    fills_tuple = PyTuple_New(nf);
    if (fills_tuple == nullptr) {
      cleanup_hkeys();
      Py_DECREF(d);
      return nullptr;
    }
    for (Py_ssize_t fi = 0; fi < nf; ++fi) {
      const RawFill& f = out.fills[static_cast<std::size_t>(fi)];
      PyObject* mk_d = PyDict_New();
      if (mk_d == nullptr) {
        Py_DECREF(fills_tuple);
        cleanup_hkeys();
        Py_DECREF(d);
        return nullptr;
      }
      const std::size_t base = static_cast<std::size_t>(fi) * n_h;
      for (std::size_t hi = 0; hi < n_h; ++hi) {
        PyObject* v = PyFloat_FromDouble(out.fill_markouts[base + hi]);
        if (v == nullptr || PyDict_SetItem(mk_d, h_keys[hi], v) != 0) {
          Py_XDECREF(v);
          Py_DECREF(mk_d);
          Py_DECREF(fills_tuple);
          cleanup_hkeys();
          Py_DECREF(d);
          return nullptr;
        }
        Py_DECREF(v);
      }

      PyObject* args[10] = {
          PyLong_FromLongLong(static_cast<long long>(f.ts_ms)),
          PyLong_FromLong(f.side),
          PyFloat_FromDouble(f.qty),
          PyFloat_FromDouble(f.price),
          PyFloat_FromDouble(f.mid_at_fill),
          PyFloat_FromDouble(f.fee_usd),
          PyBool_FromLong(f.is_maker ? 1 : 0),
          PyBool_FromLong(f.is_pickoff ? 1 : 0),
          PyFloat_FromDouble(f.depth_bps),
          mk_d,
      };
      bool args_ok = true;
      for (int a = 0; a < 10; ++a) {
        if (args[a] == nullptr) {
          args_ok = false;
        }
      }
      PyObject* rec = nullptr;
      if (args_ok) {
        rec = PyObject_Vectorcall(fill_record_cls, args, 10, nullptr);
      }
      for (int a = 0; a < 10; ++a) {
        Py_XDECREF(args[a]);
      }
      if (rec == nullptr) {
        Py_DECREF(fills_tuple);
        cleanup_hkeys();
        Py_DECREF(d);
        return nullptr;
      }
      PyTuple_SET_ITEM(fills_tuple, fi, rec);
    }
  } else {
    fills_tuple = PyTuple_New(0);
    if (fills_tuple == nullptr) {
      cleanup_hkeys();
      Py_DECREF(d);
      return nullptr;
    }
  }
  cleanup_hkeys();

  if (!set_dict_steal(d, "fills", fills_tuple)) {
    Py_DECREF(d);
    return nullptr;
  }

  // Optional strategy final state for syncing Python strategy/filter objects
  if (final_state != nullptr && final_state->valid) {
    PyObject* st = PyDict_New();
    if (st == nullptr) {
      Py_DECREF(d);
      return nullptr;
    }
    bool st_ok = true;
    st_ok = st_ok &&
            set_dict_steal(st, "is_hmm", PyBool_FromLong(final_state->is_hmm ? 1 : 0));
    st_ok = st_ok && set_dict_steal(
                         st,
                         "initialized",
                         PyBool_FromLong(final_state->initialized ? 1 : 0));
    st_ok = st_ok && set_dict_double(st, "ewma_var", final_state->ewma_var);
    st_ok = st_ok && set_dict_double(st, "ewma_ofi", final_state->ewma_ofi);
    st_ok = st_ok && set_dict_double(st, "ewma_ret", final_state->ewma_ret);
    if (final_state->is_hmm) {
      st_ok = st_ok && set_dict_double(st, "ewma_sweep", final_state->ewma_sweep);
      st_ok = st_ok && set_dict_double(st, "ewma_impact", final_state->ewma_impact);
      st_ok = st_ok && set_dict_double(
                           st, "private_markout_ewma", final_state->private_markout_ewma);
      st_ok = st_ok && set_dict_double(
                           st, "private_pickoff_ewma", final_state->private_pickoff_ewma);
      st_ok = st_ok && set_dict_i64(
                           st, "steps_since_quote", final_state->steps_since_quote);
      PyObject* b_tup = Py_BuildValue(
          "(ddd)",
          final_state->belief[0],
          final_state->belief[1],
          final_state->belief[2]);
      PyObject* lb_tup = Py_BuildValue(
          "(ddd)",
          final_state->log_belief[0],
          final_state->log_belief[1],
          final_state->log_belief[2]);
      st_ok = st_ok && set_dict_steal(st, "belief", b_tup);
      st_ok = st_ok && set_dict_steal(st, "log_belief", lb_tup);
    }
    if (!st_ok || !set_dict_steal(d, "final_state", st)) {
      if (!st_ok) Py_DECREF(st);
      Py_DECREF(d);
      return nullptr;
    }
  } else {
    Py_INCREF(Py_None);
    if (!set_dict_steal(d, "final_state", Py_None)) {
      Py_DECREF(d);
      return nullptr;
    }
  }

  return d;
}

// ---------------------------------------------------------------------------
// Python entry point 1: build_replay_index_raw
// ---------------------------------------------------------------------------

static PyObject* py_build_replay_index_raw(PyObject* self, PyObject* args) {
  (void)self;
  PyObject* in_tuple = nullptr;
  PyObject* out_tuple = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &in_tuple, &out_tuple)) {
    return nullptr;
  }

  PyObject* o_qts = nullptr;
  PyObject* o_qbp = nullptr;
  PyObject* o_qbq = nullptr;
  PyObject* o_qap = nullptr;
  PyObject* o_qaq = nullptr;
  PyObject* o_tts = nullptr;
  PyObject* o_tpx = nullptr;
  PyObject* o_tqty = nullptr;
  PyObject* o_tside = nullptr;
  double tick_size = 0.0;
  long long dec_ms_ll = 0;
  if (!PyArg_ParseTuple(
          in_tuple,
          "OOOOOOOOOdL",
          &o_qts,
          &o_qbp,
          &o_qbq,
          &o_qap,
          &o_qaq,
          &o_tts,
          &o_tpx,
          &o_tqty,
          &o_tside,
          &tick_size,
          &dec_ms_ll)) {
    return nullptr;
  }

  BufferView<int64_t> q_ts;
  BufferView<double> q_bp;
  BufferView<double> q_bq;
  BufferView<double> q_ap;
  BufferView<double> q_aq;
  BufferView<int64_t> t_ts;
  BufferView<double> t_px;
  BufferView<double> t_qty;
  BufferView<int8_t> t_side;
  if (!q_ts.acquire_1d(o_qts, false, "quote_ts_ms")) return nullptr;
  const int64_t nq = q_ts.size();
  if (nq < 2) {
    PyErr_SetString(PyExc_ValueError, "DayTape requires at least 2 quotes");
    return nullptr;
  }
  if (!q_bp.acquire_1d(o_qbp, false, "bid_px", nq)) return nullptr;
  if (!q_bq.acquire_1d(o_qbq, false, "bid_qty", nq)) return nullptr;
  if (!q_ap.acquire_1d(o_qap, false, "ask_px", nq)) return nullptr;
  if (!q_aq.acquire_1d(o_qaq, false, "ask_qty", nq)) return nullptr;
  if (!t_ts.acquire_1d(o_tts, false, "trade_ts_ms")) return nullptr;
  const int64_t nt = t_ts.size();
  if (!t_px.acquire_1d(o_tpx, false, "trade_px", nt)) return nullptr;
  if (!t_qty.acquire_1d(o_tqty, false, "trade_qty", nt)) return nullptr;
  if (!t_side.acquire_1d(o_tside, false, "trade_side", nt)) return nullptr;

  PyObject* o_dects = nullptr;
  PyObject* o_qidx = nullptr;
  PyObject* o_trs = nullptr;
  PyObject* o_tre = nullptr;
  PyObject* o_bp = nullptr;
  PyObject* o_bq = nullptr;
  PyObject* o_ap = nullptr;
  PyObject* o_aq = nullptr;
  PyObject* o_mid = nullptr;
  PyObject* o_spx = nullptr;
  PyObject* o_sbps = nullptr;
  PyObject* o_l1 = nullptr;
  PyObject* o_micro = nullptr;
  PyObject* o_ret = nullptr;
  PyObject* o_bv = nullptr;
  PyObject* o_sv = nullptr;
  PyObject* o_tc = nullptr;
  PyObject* o_vi = nullptr;
  PyObject* o_sw = nullptr;
  PyObject* o_imp = nullptr;
  PyObject* o_fms = nullptr;
  PyObject* o_fmb = nullptr;
  PyObject* o_fts = nullptr;
  PyObject* o_fte = nullptr;
  if (!PyArg_ParseTuple(
          out_tuple,
          "OOOOOOOOOOOOOOOOOOOOOOOO",
          &o_dects,
          &o_qidx,
          &o_trs,
          &o_tre,
          &o_bp,
          &o_bq,
          &o_ap,
          &o_aq,
          &o_mid,
          &o_spx,
          &o_sbps,
          &o_l1,
          &o_micro,
          &o_ret,
          &o_bv,
          &o_sv,
          &o_tc,
          &o_vi,
          &o_sw,
          &o_imp,
          &o_fms,
          &o_fmb,
          &o_fts,
          &o_fte)) {
    return nullptr;
  }

  BufferView<int64_t> out_dects;
  BufferView<int64_t> out_qidx;
  BufferView<int64_t> out_trs;
  BufferView<int64_t> out_tre;
  BufferView<double> out_bp;
  BufferView<double> out_bq;
  BufferView<double> out_ap;
  BufferView<double> out_aq;
  BufferView<double> out_mid;
  BufferView<double> out_spx;
  BufferView<double> out_sbps;
  BufferView<double> out_l1;
  BufferView<double> out_micro;
  BufferView<double> out_ret;
  BufferView<double> out_bv;
  BufferView<double> out_sv;
  BufferView<int32_t> out_tc;
  BufferView<double> out_vi;
  BufferView<double> out_sw;
  BufferView<double> out_imp;
  BufferView<double> out_fms;
  BufferView<double> out_fmb;
  BufferView<int64_t> out_fts;
  BufferView<int64_t> out_fte;

  if (!out_dects.acquire_1d(o_dects, true, "out_decision_ts")) return nullptr;
  const int64_t n_steps = out_dects.size();
  if (!out_qidx.acquire_1d(o_qidx, true, "out_q_idx", n_steps)) return nullptr;
  if (!out_trs.acquire_1d(o_trs, true, "out_tr_start", n_steps)) return nullptr;
  if (!out_tre.acquire_1d(o_tre, true, "out_tr_end", n_steps)) return nullptr;
  if (!out_bp.acquire_1d(o_bp, true, "out_bp", n_steps)) return nullptr;
  if (!out_bq.acquire_1d(o_bq, true, "out_bq", n_steps)) return nullptr;
  if (!out_ap.acquire_1d(o_ap, true, "out_ap", n_steps)) return nullptr;
  if (!out_aq.acquire_1d(o_aq, true, "out_aq", n_steps)) return nullptr;
  if (!out_mid.acquire_1d(o_mid, true, "out_mid", n_steps)) return nullptr;
  if (!out_spx.acquire_1d(o_spx, true, "out_spread_px", n_steps)) return nullptr;
  if (!out_sbps.acquire_1d(o_sbps, true, "out_spread_bps", n_steps)) return nullptr;
  if (!out_l1.acquire_1d(o_l1, true, "out_l1_imbal", n_steps)) return nullptr;
  if (!out_micro.acquire_1d(o_micro, true, "out_micro_skew", n_steps)) return nullptr;
  if (!out_ret.acquire_1d(o_ret, true, "out_mid_ret", n_steps)) return nullptr;
  if (!out_bv.acquire_1d(o_bv, true, "out_buy_vol", n_steps)) return nullptr;
  if (!out_sv.acquire_1d(o_sv, true, "out_sell_vol", n_steps)) return nullptr;
  if (!out_tc.acquire_1d(o_tc, true, "out_trade_count", n_steps)) return nullptr;
  if (!out_vi.acquire_1d(o_vi, true, "out_vol_imbal", n_steps)) return nullptr;
  if (!out_sw.acquire_1d(o_sw, true, "out_sweep_ticks", n_steps)) return nullptr;
  if (!out_imp.acquire_1d(o_imp, true, "out_pub_impact", n_steps)) return nullptr;
  if (!out_fms.acquire_1d(o_fms, true, "out_fwd_min_sell", n_steps)) return nullptr;
  if (!out_fmb.acquire_1d(o_fmb, true, "out_fwd_max_buy", n_steps)) return nullptr;
  if (!out_fts.acquire_1d(o_fts, true, "out_fwd_tr_start", n_steps)) return nullptr;
  if (!out_fte.acquire_1d(o_fte, true, "out_fwd_tr_end", n_steps)) return nullptr;

  const int64_t dec_ms = static_cast<int64_t>(dec_ms_ll);

  Py_BEGIN_ALLOW_THREADS;

  const int64_t* qts = q_ts.cdata();
  const double* qbp = q_bp.cdata();
  const double* qbq = q_bq.cdata();
  const double* qap = q_ap.cdata();
  const double* qaq = q_aq.cdata();
  const int64_t* tts = t_ts.cdata();
  const double* tpx = t_px.cdata();
  const double* tqty = t_qty.cdata();
  const int8_t* tside = t_side.cdata();

  int64_t* dec = out_dects.data();
  int64_t* qidx = out_qidx.data();
  int64_t* trs = out_trs.data();
  int64_t* tre = out_tre.data();
  double* bp = out_bp.data();
  double* bq = out_bq.data();
  double* ap = out_ap.data();
  double* aq = out_aq.data();
  double* mid = out_mid.data();
  double* spx = out_spx.data();
  double* sbps = out_sbps.data();
  double* l1 = out_l1.data();
  double* micro = out_micro.data();
  double* mret = out_ret.data();
  double* bv = out_bv.data();
  double* sv = out_sv.data();
  int32_t* tc = out_tc.data();
  double* vi = out_vi.data();
  double* sw = out_sw.data();
  double* imp = out_imp.data();
  double* fms = out_fms.data();
  double* fmb = out_fmb.data();
  int64_t* fts = out_fts.data();
  int64_t* fte = out_fte.data();

  const int64_t t_start = qts[0];
  const int64_t t_end = qts[nq - 1];
  const double inv_tick = 1.0 / tick_size;
  constexpr double kInf = std::numeric_limits<double>::infinity();

  int64_t qi = 0;
  int64_t ti = 0;

  // Running cumulative sums in 4 scalar registers (exact match with Python np.cumsum)
  double cs_buy = 0.0;
  double cs_sell = 0.0;
  double cs_buy_not = 0.0;
  double cs_sell_not = 0.0;

  double prev_buy_v = 0.0;
  double prev_sell_v = 0.0;
  double prev_buy_not = 0.0;
  double prev_sell_not = 0.0;

  for (int64_t k = 0; k < n_steps; ++k) {
    const int64_t ts_k = t_start + k * dec_ms;
    dec[k] = ts_k;

    while (qi + 1 < nq && qts[qi + 1] <= ts_k) {
      ++qi;
    }
    qidx[k] = qi;

    const double bpk = qbp[qi];
    const double bqk = qbq[qi];
    const double apk = qap[qi];
    const double aqk = qaq[qi];
    const double midk = 0.5 * (bpk + apk);
    const double spxk = apk - bpk;
    const double sbpsk = 1e4 * spxk / midk;
    const double denom_q = bqk + aqk;
    const double safe_dq = (denom_q > 0.0) ? denom_q : 1.0;
    const double l1k = (bqk - aqk) / safe_dq;
    const double micro_px = (bpk * aqk + apk * bqk) / safe_dq;
    const double micro_bps = 1e4 * (micro_px - midk) / midk;

    bp[k] = bpk;
    bq[k] = bqk;
    ap[k] = apk;
    aq[k] = aqk;
    mid[k] = midk;
    spx[k] = spxk;
    sbps[k] = sbpsk;
    l1[k] = l1k;
    micro[k] = micro_bps;
    mret[k] = (k > 0) ? (1e4 * (midk - mid[k - 1]) / mid[k - 1]) : 0.0;

    if (k == 0) {
      // Advance through any trades at or before decision_ts[0]
      while (ti < nt && tts[ti] <= ts_k) {
        const int8_t sd = tside[ti];
        const double q = tqty[ti];
        const double p = tpx[ti];
        if (sd == 1) {
          cs_buy += q;
          cs_buy_not += q * p;
        } else if (sd == -1) {
          cs_sell += q;
          cs_sell_not += q * p;
        }
        ++ti;
      }
      trs[0] = ti;
      tre[0] = ti;
      bv[0] = 0.0;
      sv[0] = 0.0;
      tc[0] = 0;
      vi[0] = 0.0;
      sw[0] = 0.0;
      imp[0] = 0.0;
      fts[0] = ti;
    } else {
      const int64_t s_idx = ti;
      const double cs_b0 = cs_buy;
      const double cs_s0 = cs_sell;
      const double cs_bn0 = cs_buy_not;
      const double cs_sn0 = cs_sell_not;
      double max_b = -kInf;
      double min_s = kInf;

      while (ti < nt && tts[ti] <= ts_k) {
        const int8_t sd = tside[ti];
        const double q = tqty[ti];
        const double p = tpx[ti];
        if (sd == 1) {
          cs_buy += q;
          cs_buy_not += q * p;
          if (p > max_b) {
            max_b = p;
          }
        } else if (sd == -1) {
          cs_sell += q;
          cs_sell_not += q * p;
          if (p < min_s) {
            min_s = p;
          }
        }
        ++ti;
      }

      trs[k] = s_idx;
      tre[k] = ti;
      fts[k] = ti;
      fte[k - 1] = ti;
      fms[k - 1] = min_s;
      fmb[k - 1] = max_b;

      const double cur_bv = cs_buy - cs_b0;
      const double cur_sv = cs_sell - cs_s0;
      const double cur_bn = cs_buy_not - cs_bn0;
      const double cur_sn = cs_sell_not - cs_sn0;
      bv[k] = cur_bv;
      sv[k] = cur_sv;
      tc[k] = static_cast<int32_t>(ti - s_idx);
      const double tot_v = cur_bv + cur_sv;
      vi[k] = (tot_v > 0.0) ? ((cur_bv - cur_sv) / tot_v) : 0.0;

      const double buy_sw =
          std::isfinite(max_b) ? std::max(0.0, (max_b - ap[k - 1]) * inv_tick) : 0.0;
      const double sell_sw =
          std::isfinite(min_s) ? std::max(0.0, (bp[k - 1] - min_s) * inv_tick) : 0.0;
      sw[k] = buy_sw + sell_sw;

      if (k >= 2) {
        const double prev_tot = prev_buy_v + prev_sell_v;
        if (prev_tot > 0.0) {
          const double signed_num =
              (prev_buy_v - prev_sell_v) * midk - prev_buy_not + prev_sell_not;
          imp[k] = 1e4 * signed_num / (prev_tot * mid[k - 1]);
        } else {
          imp[k] = 0.0;
        }
      } else {
        imp[k] = 0.0;
      }

      prev_buy_v = cur_bv;
      prev_sell_v = cur_sv;
      prev_buy_not = cur_bn;
      prev_sell_not = cur_sn;
    }
  }

  // Final forward bin (decision_ts[n_steps - 1], t_end]
  if (n_steps > 0) {
    const int64_t last_k = n_steps - 1;
    double max_b = -kInf;
    double min_s = kInf;
    while (ti < nt && tts[ti] <= t_end) {
      const int8_t sd = tside[ti];
      const double p = tpx[ti];
      if (sd == 1 && p > max_b) {
        max_b = p;
      } else if (sd == -1 && p < min_s) {
        min_s = p;
      }
      ++ti;
    }
    fte[last_k] = ti;
    fms[last_k] = min_s;
    fmb[last_k] = max_b;
  }

  Py_END_ALLOW_THREADS;
  Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
// Python entry point 2: replay_strategy_raw (B0..M2 + extensible hooks)
// ---------------------------------------------------------------------------

static PyObject* py_replay_strategy_raw(PyObject* self, PyObject* args) {
  (void)self;
  PyObject* o_tape = nullptr;
  PyObject* o_idx = nullptr;
  PyObject* o_cfg = nullptr;
  PyObject* o_strat = nullptr;
  PyObject* o_hooks = nullptr;
  PyObject* o_out = nullptr;
  if (!PyArg_ParseTuple(
          args, "OOOOOO", &o_tape, &o_idx, &o_cfg, &o_strat, &o_hooks, &o_out)) {
    return nullptr;
  }

  TapeView tape;
  IndexView idx;
  ConfigCpp cfg;
  if (!parse_tape(o_tape, tape)) return nullptr;
  if (!parse_index(o_idx, idx)) return nullptr;
  if (!parse_config(o_cfg, cfg)) return nullptr;

  // Parse strategy spec
  int strat_code = 0;
  double dt_s = 1.0;
  double offset_bps = 0.0;
  PyObject* o_cal_scalars = nullptr;
  PyObject* o_cal_alpha = nullptr;
  PyObject* o_hmm = nullptr;
  PyObject* o_params = nullptr;
  if (!PyArg_ParseTuple(
          o_strat,
          "iddOOOO",
          &strat_code,
          &dt_s,
          &offset_bps,
          &o_cal_scalars,
          &o_cal_alpha,
          &o_hmm,
          &o_params)) {
    return nullptr;
  }
  if (strat_code < 0 || strat_code > 5) {
    PyErr_Format(PyExc_ValueError, "Unknown strategy_code: %d", strat_code);
    return nullptr;
  }

  CalibCpp cal;
  StrategyParamsCpp sp;
  HmmParamsCpp hp;

  if (strat_code >= 1) {
    if (o_cal_scalars == Py_None || o_cal_alpha == Py_None || o_params == Py_None) {
      PyErr_SetString(
          PyExc_ValueError,
          "Calibration and StrategyParams are required for strategy_code >= 1");
      return nullptr;
    }
    if (!PyArg_ParseTuple(
            o_cal_scalars,
            "dddd",
            &cal.sigma_bps_per_sqrt_s,
            &cal.kappa_per_bps,
            &cal.static_adverse_selection_bps,
            &cal.alpha_cap_bps)) {
      return nullptr;
    }
    PyObject* o_xm = nullptr;
    PyObject* o_xs = nullptr;
    PyObject* o_ab = nullptr;
    if (!PyArg_ParseTuple(o_cal_alpha, "OOO", &o_xm, &o_xs, &o_ab)) return nullptr;
    BufferView<double> xm_v;
    BufferView<double> xs_v;
    BufferView<double> ab_v;
    if (!xm_v.acquire_1d(o_xm, false, "alpha_x_mean", 4)) return nullptr;
    if (!xs_v.acquire_1d(o_xs, false, "alpha_x_std", 4)) return nullptr;
    if (!ab_v.acquire_1d(o_ab, false, "alpha_beta", 4)) return nullptr;
    std::memcpy(cal.alpha_x_mean.data(), xm_v.cdata(), 4 * sizeof(double));
    std::memcpy(cal.alpha_x_std.data(), xs_v.cdata(), 4 * sizeof(double));
    std::memcpy(cal.alpha_beta.data(), ab_v.cdata(), 4 * sizeof(double));

    if (!PyArg_ParseTuple(
            o_params,
            "ddddddddddddid",
            &sp.gamma,
            &sp.tau_eff_s,
            &sp.alpha_weight,
            &sp.as_weight,
            &sp.min_half_spread_bps,
            &sp.max_half_spread_bps,
            &sp.toxic_gamma_mult,
            &sp.toxic_pull_threshold,
            &sp.toxic_hard_threshold,
            &sp.l1_side_filter,
            &sp.private_toxicity_boost,
            &sp.private_pickoff_boost,
            &sp.probe_gap_steps,
            &sp.emergency_taker_frac)) {
      return nullptr;
    }
  }

  if (strat_code >= 4) {
    if (o_hmm == Py_None) {
      PyErr_SetString(PyExc_ValueError, "HMM parameters required for M1/M2");
      return nullptr;
    }
    PyObject* o_om = nullptr;
    PyObject* o_os = nullptr;
    PyObject* o_pi = nullptr;
    PyObject* o_tr = nullptr;
    PyObject* o_em = nullptr;
    PyObject* o_ev = nullptr;
    PyObject* o_rs = nullptr;
    PyObject* o_ra = nullptr;
    PyObject* o_rk = nullptr;
    PyObject* o_ras = nullptr;
    PyObject* o_m1m = nullptr;
    PyObject* o_m1s = nullptr;
    if (!PyArg_ParseTuple(
            o_hmm,
            "OOOOOOOOOOOOddd",
            &o_om,
            &o_os,
            &o_pi,
            &o_tr,
            &o_em,
            &o_ev,
            &o_rs,
            &o_ra,
            &o_rk,
            &o_ras,
            &o_m1m,
            &o_m1s,
            &hp.public_obs_weight,
            &hp.private_fill_weight,
            &hp.private_markout_weight)) {
      return nullptr;
    }
    BufferView<double> om_v;
    BufferView<double> os_v;
    BufferView<double> pi_v;
    BufferView<double> tr_v;
    BufferView<double> em_v;
    BufferView<double> ev_v;
    BufferView<double> rs_v;
    BufferView<double> ra_v;
    BufferView<double> rk_v;
    BufferView<double> ras_v;
    BufferView<double> m1m_v;
    BufferView<double> m1s_v;
    if (!om_v.acquire_1d(o_om, false, "hmm.obs_mean", 4)) return nullptr;
    if (!os_v.acquire_1d(o_os, false, "hmm.obs_std", 4)) return nullptr;
    if (!pi_v.acquire_1d(o_pi, false, "hmm.pi", 3)) return nullptr;
    if (!tr_v.acquire_1d(o_tr, false, "hmm.trans_flat", 9)) return nullptr;
    if (!em_v.acquire_1d(o_em, false, "hmm.emit_mean_flat", 12)) return nullptr;
    if (!ev_v.acquire_1d(o_ev, false, "hmm.emit_var_flat", 12)) return nullptr;
    if (!rs_v.acquire_1d(o_rs, false, "hmm.regime_sigma_bps", 3)) return nullptr;
    if (!ra_v.acquire_1d(o_ra, false, "hmm.regime_A_per_s", 3)) return nullptr;
    if (!rk_v.acquire_1d(o_rk, false, "hmm.regime_kappa_per_bps", 3)) return nullptr;
    if (!ras_v.acquire_1d(o_ras, false, "hmm.regime_adverse_selection_bps", 3))
      return nullptr;
    if (!m1m_v.acquire_1d(o_m1m, false, "hmm.regime_private_mk1s_mean_bps", 3))
      return nullptr;
    if (!m1s_v.acquire_1d(o_m1s, false, "hmm.regime_private_mk1s_std_bps", 3))
      return nullptr;

    std::memcpy(hp.obs_mean.data(), om_v.cdata(), 4 * sizeof(double));
    std::memcpy(hp.obs_std.data(), os_v.cdata(), 4 * sizeof(double));
    std::memcpy(hp.pi.data(), pi_v.cdata(), 3 * sizeof(double));
    std::memcpy(hp.trans.data(), tr_v.cdata(), 9 * sizeof(double));
    std::memcpy(hp.emit_mean.data(), em_v.cdata(), 12 * sizeof(double));
    std::memcpy(hp.r_sig.data(), rs_v.cdata(), 3 * sizeof(double));
    std::memcpy(hp.r_a.data(), ra_v.cdata(), 3 * sizeof(double));
    std::memcpy(hp.r_k.data(), rk_v.cdata(), 3 * sizeof(double));
    std::memcpy(hp.r_as.data(), ras_v.cdata(), 3 * sizeof(double));
    std::memcpy(hp.mk1_m.data(), m1m_v.cdata(), 3 * sizeof(double));

    const double* ev_ptr = ev_v.cdata();
    for (int s = 0; s < 3; ++s) {
      double ld = 0.0;
      for (int d = 0; d < 4; ++d) {
        const double v = ev_ptr[s * 4 + d];
        hp.emit_iv[s * 4 + d] = 1.0 / v;
        ld += std::log(kTwoPi * v);
      }
      hp.emit_ld[s] = ld;
      const double ms = m1s_v.cdata()[s];
      const double ms2 = ms * ms;
      hp.mk1_iv[s] = 1.0 / ms2;
      hp.mk1_ld[s] = std::log(kTwoPi * ms2);
    }
  }

  // Parse extensible alpha / skew hooks
  PyObject* o_extra_alpha = nullptr;
  double extra_alpha_weight = 1.0;
  PyObject* o_dir_signal = nullptr;
  double asym_toxic_skew = 0.0;
  int one_sided_pull_i = 0;
  if (!PyArg_ParseTuple(
          o_hooks,
          "OdOdp",
          &o_extra_alpha,
          &extra_alpha_weight,
          &o_dir_signal,
          &asym_toxic_skew,
          &one_sided_pull_i)) {
    return nullptr;
  }
  BufferView<double> extra_alpha_v;
  BufferView<double> dir_signal_v;
  if (o_extra_alpha != Py_None) {
    if (!extra_alpha_v.acquire_1d(
            o_extra_alpha, false, "extra_alpha_bps", idx.n_steps))
      return nullptr;
  }
  if (o_dir_signal != Py_None) {
    if (!dir_signal_v.acquire_1d(o_dir_signal, false, "dir_signal", idx.n_steps))
      return nullptr;
  }
  const double* extra_alpha_ptr = extra_alpha_v.cdata();
  const double* dir_signal_ptr = dir_signal_v.cdata();
  const bool one_sided_toxic_pull = (one_sided_pull_i != 0);

  // Parse optional output buffers
  PyObject* o_tinv = nullptr;
  PyObject* o_tmtm = nullptr;
  PyObject* o_beliefs = nullptr;
  PyObject* o_frec_cls = nullptr;
  if (!PyArg_ParseTuple(o_out, "OOOO", &o_tinv, &o_tmtm, &o_beliefs, &o_frec_cls)) {
    return nullptr;
  }
  BufferView<double> trace_inv_v;
  BufferView<double> trace_mtm_v;
  BufferView<double> beliefs_v;
  if (o_tinv != Py_None && o_tmtm != Py_None) {
    if (!trace_inv_v.acquire_1d(o_tinv, true, "trace_inv", idx.n_steps))
      return nullptr;
    if (!trace_mtm_v.acquire_1d(o_tmtm, true, "trace_mtm", idx.n_steps))
      return nullptr;
  }
  if (o_beliefs != Py_None) {
    if (!beliefs_v.acquire_2d(o_beliefs, true, "beliefs", idx.n_steps, 3))
      return nullptr;
  }

  ReplayOutput out;
  StrategyFinalState final_state;

  const double* bp = idx.bp.cdata();
  const double* ap = idx.ap.cdata();
  const double* mid = idx.mid.cdata();
  const double* l1 = idx.l1_imbal.cdata();
  const double* micro = idx.micro_skew.cdata();
  const double* mret = idx.mid_ret.cdata();
  const double* vi = idx.vol_imbal.cdata();
  const double* sw = idx.sweep_ticks.cdata();
  const double* imp = idx.pub_impact.cdata();
  const double tick = tape.tick_size;
  const int qmax = cfg.max_inventory_clips;
  double* beliefs_ptr = beliefs_v.data();

  std::string cpp_err;
  Py_BEGIN_ALLOW_THREADS;
  try {

  if (strat_code == 0) {
    // B0_StaticTouch
    out = run_replay_core(
        tape,
        idx,
        cfg,
        trace_inv_v.data(),
        trace_mtm_v.data(),
        [&](int64_t k,
            int q,
            const FeedbackCpp&,
            const std::vector<MaturedMarkoutCpp>&) noexcept -> QuoteActionCpp {
          QuoteActionCpp act;
          if (q < qmax) {
            act.has_bid = true;
            act.bid_px =
                round_price_to_tick(bp[k] * (1.0 - offset_bps * 1e-4), tick, 1);
            act.bid_clips = 1;
          }
          if (q > -qmax) {
            act.has_ask = true;
            act.ask_px =
                round_price_to_tick(ap[k] * (1.0 + offset_bps * 1e-4), tick, -1);
            act.ask_clips = 1;
          }
          return act;
        });
  } else if (strat_code == 1) {
    // B1_AvellanedaStoikov
    const double hs = clamp_d(
        glft_half_spread_bps(
            sp.gamma, cal.sigma_bps_per_sqrt_s, cal.kappa_per_bps, sp.tau_eff_s),
        sp.min_half_spread_bps,
        sp.max_half_spread_bps);
    const double skew_per_clip =
        sp.gamma * (cal.sigma_bps_per_sqrt_s * cal.sigma_bps_per_sqrt_s) * sp.tau_eff_s;
    out = run_replay_core(
        tape,
        idx,
        cfg,
        trace_inv_v.data(),
        trace_mtm_v.data(),
        [&](int64_t k,
            int q,
            const FeedbackCpp&,
            const std::vector<MaturedMarkoutCpp>&) noexcept -> QuoteActionCpp {
          double res_shift = -static_cast<double>(q) * skew_per_clip;
          if (extra_alpha_ptr != nullptr) {
            res_shift += extra_alpha_weight * extra_alpha_ptr[k];
          }
          return build_quotes_from_reservation(
              bp[k], ap[k], mid[k], tick, q, qmax, res_shift, hs, hs, true, true, 0);
        });
  } else if (strat_code == 2) {
    // B2_StaticCarteaJaimungal
    const double a5 = 1.0 - std::exp(-kLn2 / (5.0 / dt_s));
    const double a3 = 1.0 - std::exp(-kLn2 / (3.0 / dt_s));
    const double base_hs = glft_half_spread_bps(
        sp.gamma, cal.sigma_bps_per_sqrt_s, cal.kappa_per_bps, sp.tau_eff_s);
    const double hs = clamp_d(
        base_hs + sp.as_weight * cal.static_adverse_selection_bps,
        sp.min_half_spread_bps,
        sp.max_half_spread_bps);
    const double skew_per_clip =
        sp.gamma * (cal.sigma_bps_per_sqrt_s * cal.sigma_bps_per_sqrt_s) * sp.tau_eff_s;
    double ewma_ofi = 0.0;
    double ewma_ret = 0.0;
    bool initialized = false;

    out = run_replay_core(
        tape,
        idx,
        cfg,
        trace_inv_v.data(),
        trace_mtm_v.data(),
        [&](int64_t k,
            int q,
            const FeedbackCpp&,
            const std::vector<MaturedMarkoutCpp>&) noexcept -> QuoteActionCpp {
          if (!initialized) {
            ewma_ofi = vi[k];
            ewma_ret = mret[k];
            initialized = true;
          } else {
            ewma_ofi = a5 * vi[k] + (1.0 - a5) * ewma_ofi;
            ewma_ret = a3 * mret[k] + (1.0 - a3) * ewma_ret;
          }
          const double alpha_bps =
              cal.predict_alpha_bps(l1[k], micro[k], ewma_ofi, ewma_ret);
          double res_shift =
              sp.alpha_weight * alpha_bps - static_cast<double>(q) * skew_per_clip;
          if (extra_alpha_ptr != nullptr) {
            res_shift += extra_alpha_weight * extra_alpha_ptr[k];
          }
          return build_quotes_from_reservation(
              bp[k], ap[k], mid[k], tick, q, qmax, res_shift, hs, hs, true, true, 0);
        });
    final_state.valid = true;
    final_state.is_hmm = false;
    final_state.initialized = initialized;
    final_state.ewma_ofi = ewma_ofi;
    final_state.ewma_ret = ewma_ret;
  } else if (strat_code == 3) {
    // B3_AdaptiveEWMA_CJ
    const double a10 = 1.0 - std::exp(-kLn2 / (10.0 / dt_s));
    const double a5 = 1.0 - std::exp(-kLn2 / (5.0 / dt_s));
    const double a3 = 1.0 - std::exp(-kLn2 / (3.0 / dt_s));
    const double sig_g = cal.sigma_bps_per_sqrt_s;
    const double sig_g2_dt = (sig_g * sig_g) * dt_s;
    const double safe_sig_g = (sig_g > 1e-3) ? sig_g : 1e-3;
    double ewma_var = sig_g2_dt;
    double ewma_ofi = 0.0;
    double ewma_ret = 0.0;
    bool initialized = false;

    out = run_replay_core(
        tape,
        idx,
        cfg,
        trace_inv_v.data(),
        trace_mtm_v.data(),
        [&](int64_t k,
            int q,
            const FeedbackCpp&,
            const std::vector<MaturedMarkoutCpp>&) noexcept -> QuoteActionCpp {
          const double rk = mret[k];
          const double sq = rk * rk;
          if (!initialized) {
            ewma_var = (sq > sig_g2_dt) ? sq : sig_g2_dt;
            ewma_ofi = vi[k];
            ewma_ret = rk;
            initialized = true;
          } else {
            ewma_var = a10 * sq + (1.0 - a10) * ewma_var;
            ewma_ofi = a5 * vi[k] + (1.0 - a5) * ewma_ofi;
            ewma_ret = a3 * rk + (1.0 - a3) * ewma_ret;
          }
          const double sigma_raw =
              std::sqrt(((ewma_var > 1e-6) ? ewma_var : 1e-6) / dt_s);
          const double sigma_t = clamp_d(sigma_raw, 0.25 * sig_g, 4.0 * sig_g);
          const double vol_ratio = sigma_t / safe_sig_g;
          const double kappa_t =
              clamp_d(cal.kappa_per_bps / vol_ratio, 0.08, 3.0);
          const double as_t = cal.static_adverse_selection_bps * vol_ratio;
          const double base_hs =
              glft_half_spread_bps(sp.gamma, sigma_t, kappa_t, sp.tau_eff_s);
          const double hs = clamp_d(
              base_hs + sp.as_weight * as_t,
              sp.min_half_spread_bps,
              sp.max_half_spread_bps);
          const double alpha_bps =
              cal.predict_alpha_bps(l1[k], micro[k], ewma_ofi, ewma_ret);
          double res_shift =
              sp.alpha_weight * alpha_bps -
              static_cast<double>(q) * sp.gamma * (sigma_t * sigma_t) * sp.tau_eff_s;
          if (extra_alpha_ptr != nullptr) {
            res_shift += extra_alpha_weight * extra_alpha_ptr[k];
          }
          return build_quotes_from_reservation(
              bp[k], ap[k], mid[k], tick, q, qmax, res_shift, hs, hs, true, true, 0);
        });
    final_state.valid = true;
    final_state.is_hmm = false;
    final_state.initialized = initialized;
    final_state.ewma_var = ewma_var;
    final_state.ewma_ofi = ewma_ofi;
    final_state.ewma_ret = ewma_ret;
  } else {
    // M1_PublicHMM_CJ (4) and M2_ExecFeedbackHMM_CJ (5) + extensible hooks
    const bool use_priv = (strat_code == 5);
    OnlineToxicityFilterCpp flt;
    flt.init(hp, dt_s, use_priv);

    const double sig_g = cal.sigma_bps_per_sqrt_s;
    const double safe_sig_g = (sig_g > 1e-3) ? sig_g : 1e-3;
    const int emerg_thresh =
        static_cast<int>(std::ceil(sp.emergency_taker_frac * static_cast<double>(qmax)));

    out = run_replay_core(
        tape,
        idx,
        cfg,
        trace_inv_v.data(),
        trace_mtm_v.data(),
        [&](int64_t k,
            int q,
            const FeedbackCpp& fb,
            const std::vector<MaturedMarkoutCpp>& matured) noexcept -> QuoteActionCpp {
          flt.update(mret[k], vi[k], sw[k], imp[k], fb, matured);
          if (beliefs_ptr != nullptr) {
            beliefs_ptr[k * 3 + 0] = flt.b0;
            beliefs_ptr[k * 3 + 1] = flt.b1;
            beliefs_ptr[k * 3 + 2] = flt.b2;
          }

          const double p_toxic = flt.b2;
          const double sigma_hmm = flt.expected_sigma_bps();
          const double sigma_loc =
              clamp_d(flt.sigma_10s_bps(), 0.25 * sig_g, 4.0 * sig_g);
          const double sigma_t = (sigma_hmm > sigma_loc) ? sigma_hmm : sigma_loc;
          const double vol_ratio = sigma_t / safe_sig_g;
          const double kappa_t =
              clamp_d(cal.kappa_per_bps / vol_ratio, 0.08, 3.0);
          const double exp_as = flt.expected_adverse_selection_bps();
          const double scaled_as = cal.static_adverse_selection_bps * vol_ratio;
          const double as_t = (exp_as > scaled_as) ? exp_as : scaled_as;

          double p_toxic_eff = p_toxic;
          if (use_priv) {
            const double realized_as = std::max(0.0, -flt.private_markout_ewma);
            const double excess_as = std::max(0.0, realized_as - as_t);
            p_toxic_eff = std::min(
                1.0,
                p_toxic + sp.private_toxicity_boost * excess_as +
                    sp.private_pickoff_boost * flt.private_pickoff_ewma);
          }

          const double gamma_t =
              sp.gamma * (1.0 + 0.35 * sp.toxic_gamma_mult * p_toxic_eff);
          const double base_hs =
              glft_half_spread_bps(gamma_t, sigma_t, kappa_t, sp.tau_eff_s);
          const double hs_base = clamp_d(
              base_hs + sp.as_weight * as_t,
              sp.min_half_spread_bps,
              sp.max_half_spread_bps);

          const double alpha_bps = cal.predict_alpha_bps(
              l1[k], micro[k], flt.ewma_ofi_5s, flt.ewma_ret_3s);
          const double pred_dir =
              (dir_signal_ptr != nullptr)
                  ? clamp_d(dir_signal_ptr[k], -1.0, 1.0)
                  : clamp_d(0.75 * l1[k] + 0.25 * vi[k], -1.0, 1.0);

          double hs_bid = hs_base;
          double hs_ask = hs_base;
          if (asym_toxic_skew > 0.0 && pred_dir != 0.0) {
            const double pressure = p_toxic_eff * std::abs(pred_dir);
            const double wide = clamp_d(
                hs_base * (1.0 + asym_toxic_skew * pressure),
                sp.min_half_spread_bps,
                sp.max_half_spread_bps);
            const double safe_mult = std::max(0.5, 1.0 - 0.5 * asym_toxic_skew * pressure);
            const double tight = clamp_d(
                hs_base * safe_mult,
                sp.min_half_spread_bps,
                sp.max_half_spread_bps);
            if (pred_dir > 0.0) {
              hs_ask = wide;
              hs_bid = tight;
            } else {
              hs_bid = wide;
              hs_ask = tight;
            }
          }

          double res_shift =
              sp.alpha_weight * alpha_bps -
              static_cast<double>(q) * gamma_t * (sigma_t * sigma_t) * sp.tau_eff_s;
          if (extra_alpha_ptr != nullptr) {
            res_shift += extra_alpha_weight * extra_alpha_ptr[k];
          }

          bool allow_bid = true;
          bool allow_ask = true;
          if (p_toxic_eff >= sp.toxic_hard_threshold) {
            if (one_sided_toxic_pull && std::abs(pred_dir) > sp.l1_side_filter) {
              if (pred_dir > 0.0) {
                allow_ask = (q > 0);
                allow_bid = true;
              } else {
                allow_bid = (q < 0);
                allow_ask = true;
              }
            } else {
              allow_bid = (q < 0);
              allow_ask = (q > 0);
            }
          } else if (p_toxic_eff >= sp.toxic_pull_threshold) {
            if (pred_dir > sp.l1_side_filter && q <= 0) {
              allow_ask = false;
            } else if (pred_dir < -sp.l1_side_filter && q >= 0) {
              allow_bid = false;
            }
          }

          if (use_priv && !allow_bid && !allow_ask &&
              flt.steps_since_quote >= sp.probe_gap_steps && p_toxic_eff < 0.88) {
            if (pred_dir >= 0.0) {
              allow_bid = true;
            } else {
              allow_ask = true;
            }
          }

          int taker_clips = 0;
          const int abs_q = (q >= 0) ? q : -q;
          if (abs_q >= emerg_thresh) {
            taker_clips = (q > 0) ? -1 : 1;
          }

          return build_quotes_from_reservation(
              bp[k],
              ap[k],
              mid[k],
              tick,
              q,
              qmax,
              res_shift,
              hs_bid,
              hs_ask,
              allow_bid,
              allow_ask,
              taker_clips);
        });

    final_state.valid = true;
    final_state.is_hmm = true;
    final_state.initialized = flt.initialized;
    final_state.ewma_var = flt.ewma_var_10s;
    final_state.ewma_ofi = flt.ewma_ofi_5s;
    final_state.ewma_ret = flt.ewma_ret_3s;
    final_state.ewma_sweep = flt.ewma_sweep_5s;
    final_state.ewma_impact = flt.ewma_impact_5s;
    final_state.belief = {flt.b0, flt.b1, flt.b2};
    final_state.log_belief = {flt.lb0, flt.lb1, flt.lb2};
    final_state.private_markout_ewma = flt.private_markout_ewma;
    final_state.private_pickoff_ewma = flt.private_pickoff_ewma;
    final_state.steps_since_quote = flt.steps_since_quote;
  }

  } catch (const std::exception& exc) {
    cpp_err = exc.what();
  } catch (...) {
    cpp_err = "Unknown C++ exception in replay_strategy_raw";
  }
  Py_END_ALLOW_THREADS;

  if (!cpp_err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, cpp_err.c_str());
    return nullptr;
  }

  return pack_replay_output(out, cfg, o_frec_cls, &final_state);
}

// ---------------------------------------------------------------------------
// Python entry point 3: replay_precomputed_quotes_raw
// ---------------------------------------------------------------------------

static PyObject* py_replay_precomputed_quotes_raw(PyObject* self, PyObject* args) {
  (void)self;
  PyObject* o_tape = nullptr;
  PyObject* o_idx = nullptr;
  PyObject* o_cfg = nullptr;
  PyObject* o_quotes = nullptr;
  PyObject* o_out = nullptr;
  if (!PyArg_ParseTuple(args, "OOOOO", &o_tape, &o_idx, &o_cfg, &o_quotes, &o_out)) {
    return nullptr;
  }

  TapeView tape;
  IndexView idx;
  ConfigCpp cfg;
  if (!parse_tape(o_tape, tape)) return nullptr;
  if (!parse_index(o_idx, idx)) return nullptr;
  if (!parse_config(o_cfg, cfg)) return nullptr;

  PyObject* o_bpx = nullptr;
  PyObject* o_apx = nullptr;
  PyObject* o_qb = nullptr;
  PyObject* o_qa = nullptr;
  PyObject* o_cancel = nullptr;
  PyObject* o_taker = nullptr;
  if (!PyArg_ParseTuple(
          o_quotes, "OOOOOO", &o_bpx, &o_apx, &o_qb, &o_qa, &o_cancel, &o_taker)) {
    return nullptr;
  }

  BufferView<double> bpx_v;
  BufferView<double> apx_v;
  BufferView<int8_t> qb_v;
  BufferView<int8_t> qa_v;
  BufferView<int8_t> cancel_v;
  BufferView<int32_t> taker_v;
  if (!bpx_v.acquire_1d(o_bpx, false, "bid_px", idx.n_steps)) return nullptr;
  if (!apx_v.acquire_1d(o_apx, false, "ask_px", idx.n_steps)) return nullptr;
  if (o_qb != Py_None && !qb_v.acquire_1d(o_qb, false, "quote_bid", idx.n_steps))
    return nullptr;
  if (o_qa != Py_None && !qa_v.acquire_1d(o_qa, false, "quote_ask", idx.n_steps))
    return nullptr;
  if (o_cancel != Py_None &&
      !cancel_v.acquire_1d(o_cancel, false, "cancel_flag", idx.n_steps))
    return nullptr;
  if (o_taker != Py_None &&
      !taker_v.acquire_1d(o_taker, false, "taker_clips", idx.n_steps))
    return nullptr;

  PyObject* o_tinv = nullptr;
  PyObject* o_tmtm = nullptr;
  PyObject* o_frec_cls = nullptr;
  if (!PyArg_ParseTuple(o_out, "OOO", &o_tinv, &o_tmtm, &o_frec_cls)) {
    return nullptr;
  }
  BufferView<double> trace_inv_v;
  BufferView<double> trace_mtm_v;
  if (o_tinv != Py_None && o_tmtm != Py_None) {
    if (!trace_inv_v.acquire_1d(o_tinv, true, "trace_inv", idx.n_steps))
      return nullptr;
    if (!trace_mtm_v.acquire_1d(o_tmtm, true, "trace_mtm", idx.n_steps))
      return nullptr;
  }

  const double* bpx = bpx_v.cdata();
  const double* apx = apx_v.cdata();
  const int8_t* qb = qb_v.cdata();
  const int8_t* qa = qa_v.cdata();
  const int8_t* cancel = cancel_v.cdata();
  const int32_t* taker = taker_v.cdata();

  ReplayOutput out;
  std::string cpp_err;

  Py_BEGIN_ALLOW_THREADS;
  try {

  out = run_replay_core(
      tape,
      idx,
      cfg,
      trace_inv_v.data(),
      trace_mtm_v.data(),
      [&](int64_t k,
          int,
          const FeedbackCpp&,
          const std::vector<MaturedMarkoutCpp>&) noexcept -> QuoteActionCpp {
        QuoteActionCpp act;
        if (taker != nullptr) {
          act.taker_clips = static_cast<int>(taker[k]);
        }
        if (cancel != nullptr && cancel[k] != 0) {
          return act;
        }
        const double b = bpx[k];
        if ((qb == nullptr || qb[k] != 0) && std::isfinite(b)) {
          act.has_bid = true;
          act.bid_px = b;
          act.bid_clips = 1;
        }
        const double a = apx[k];
        if ((qa == nullptr || qa[k] != 0) && std::isfinite(a)) {
          act.has_ask = true;
          act.ask_px = a;
          act.ask_clips = 1;
        }
        return act;
      });

  } catch (const std::exception& exc) {
    cpp_err = exc.what();
  } catch (...) {
    cpp_err = "Unknown C++ exception in replay_precomputed_quotes_raw";
  }
  Py_END_ALLOW_THREADS;

  if (!cpp_err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, cpp_err.c_str());
    return nullptr;
  }

  return pack_replay_output(out, cfg, o_frec_cls);
}

// ---------------------------------------------------------------------------
// Python entry point 4: replay_reservation_schedule_raw
// ---------------------------------------------------------------------------

static PyObject* py_replay_reservation_schedule_raw(PyObject* self, PyObject* args) {
  (void)self;
  PyObject* o_tape = nullptr;
  PyObject* o_idx = nullptr;
  PyObject* o_cfg = nullptr;
  PyObject* o_sched = nullptr;
  PyObject* o_out = nullptr;
  if (!PyArg_ParseTuple(args, "OOOOO", &o_tape, &o_idx, &o_cfg, &o_sched, &o_out)) {
    return nullptr;
  }

  TapeView tape;
  IndexView idx;
  ConfigCpp cfg;
  if (!parse_tape(o_tape, tape)) return nullptr;
  if (!parse_index(o_idx, idx)) return nullptr;
  if (!parse_config(o_cfg, cfg)) return nullptr;

  PyObject* o_base_res = nullptr;
  PyObject* o_inv_skew = nullptr;
  PyObject* o_hs_bid = nullptr;
  PyObject* o_hs_ask = nullptr;
  PyObject* o_ab_mode = nullptr;
  PyObject* o_aa_mode = nullptr;
  double emergency_taker_frac = 1.1;
  if (!PyArg_ParseTuple(
          o_sched,
          "OOOOOOd",
          &o_base_res,
          &o_inv_skew,
          &o_hs_bid,
          &o_hs_ask,
          &o_ab_mode,
          &o_aa_mode,
          &emergency_taker_frac)) {
    return nullptr;
  }

  BufferView<double> base_res_v;
  BufferView<double> inv_skew_v;
  BufferView<double> hs_bid_v;
  BufferView<double> hs_ask_v;
  BufferView<int8_t> ab_mode_v;
  BufferView<int8_t> aa_mode_v;
  if (!base_res_v.acquire_1d(o_base_res, false, "base_res_shift_bps", idx.n_steps))
    return nullptr;
  if (!inv_skew_v.acquire_1d(
          o_inv_skew, false, "inv_skew_bps_per_clip", idx.n_steps))
    return nullptr;
  if (!hs_bid_v.acquire_1d(o_hs_bid, false, "half_spread_bid_bps", idx.n_steps))
    return nullptr;
  if (!hs_ask_v.acquire_1d(o_hs_ask, false, "half_spread_ask_bps", idx.n_steps))
    return nullptr;
  if (o_ab_mode != Py_None &&
      !ab_mode_v.acquire_1d(o_ab_mode, false, "allow_bid_mode", idx.n_steps))
    return nullptr;
  if (o_aa_mode != Py_None &&
      !aa_mode_v.acquire_1d(o_aa_mode, false, "allow_ask_mode", idx.n_steps))
    return nullptr;

  PyObject* o_tinv = nullptr;
  PyObject* o_tmtm = nullptr;
  PyObject* o_frec_cls = nullptr;
  if (!PyArg_ParseTuple(o_out, "OOO", &o_tinv, &o_tmtm, &o_frec_cls)) {
    return nullptr;
  }
  BufferView<double> trace_inv_v;
  BufferView<double> trace_mtm_v;
  if (o_tinv != Py_None && o_tmtm != Py_None) {
    if (!trace_inv_v.acquire_1d(o_tinv, true, "trace_inv", idx.n_steps))
      return nullptr;
    if (!trace_mtm_v.acquire_1d(o_tmtm, true, "trace_mtm", idx.n_steps))
      return nullptr;
  }

  const double* bp = idx.bp.cdata();
  const double* ap = idx.ap.cdata();
  const double* mid = idx.mid.cdata();
  const double* base_res = base_res_v.cdata();
  const double* inv_skew = inv_skew_v.cdata();
  const double* hs_bid = hs_bid_v.cdata();
  const double* hs_ask = hs_ask_v.cdata();
  const int8_t* ab_mode = ab_mode_v.cdata();
  const int8_t* aa_mode = aa_mode_v.cdata();
  const double tick = tape.tick_size;
  const int qmax = cfg.max_inventory_clips;
  const int emerg_thresh =
      static_cast<int>(std::ceil(emergency_taker_frac * static_cast<double>(qmax)));

  ReplayOutput out;
  std::string cpp_err;

  Py_BEGIN_ALLOW_THREADS;
  try {

  out = run_replay_core(
      tape,
      idx,
      cfg,
      trace_inv_v.data(),
      trace_mtm_v.data(),
      [&](int64_t k,
          int q,
          const FeedbackCpp&,
          const std::vector<MaturedMarkoutCpp>&) noexcept -> QuoteActionCpp {
        const double res_shift =
            base_res[k] - static_cast<double>(q) * inv_skew[k];
        bool allow_bid = true;
        if (ab_mode != nullptr) {
          const int8_t m = ab_mode[k];
          allow_bid = (m == 1) || (m == 2 && q < 0);
        }
        bool allow_ask = true;
        if (aa_mode != nullptr) {
          const int8_t m = aa_mode[k];
          allow_ask = (m == 1) || (m == 2 && q > 0);
        }
        int taker_clips = 0;
        const int abs_q = (q >= 0) ? q : -q;
        if (abs_q >= emerg_thresh) {
          taker_clips = (q > 0) ? -1 : 1;
        }
        return build_quotes_from_reservation(
            bp[k],
            ap[k],
            mid[k],
            tick,
            q,
            qmax,
            res_shift,
            hs_bid[k],
            hs_ask[k],
            allow_bid,
            allow_ask,
            taker_clips);
      });

  } catch (const std::exception& exc) {
    cpp_err = exc.what();
  } catch (...) {
    cpp_err = "Unknown C++ exception in replay_reservation_schedule_raw";
  }
  Py_END_ALLOW_THREADS;

  if (!cpp_err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, cpp_err.c_str());
    return nullptr;
  }

  return pack_replay_output(out, cfg, o_frec_cls);
}

static PyMethodDef kModuleMethods[] = {
    {
        "build_replay_index_raw",
        py_build_replay_index_raw,
        METH_VARARGS,
        "Single-pass C++20 causal replay index builder.",
    },
    {
        "replay_strategy_raw",
        py_replay_strategy_raw,
        METH_VARARGS,
        "C++20 event-driven LOB replay + online HMM kernel for B0..M2 and hooks.",
    },
    {
        "replay_precomputed_quotes_raw",
        py_replay_precomputed_quotes_raw,
        METH_VARARGS,
        "C++20 event-driven LOB replay kernel for arbitrary precomputed quotes.",
    },
    {
        "replay_reservation_schedule_raw",
        py_replay_reservation_schedule_raw,
        METH_VARARGS,
        "C++20 event-driven LOB replay kernel for dynamic reservation schedules.",
    },
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_fast_replay",
    "Zero-dependency C++20 LOB replay and Bayesian HMM accelerator.",
    -1,
    kModuleMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace tclt

PyMODINIT_FUNC PyInit__fast_replay(void) {
  return PyModule_Create(&tclt::kModuleDef);
}
