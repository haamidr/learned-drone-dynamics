// Box-constrained iLQR over a learned quadrotor dynamics model, in C++ (Eigen), for Python
// (pybind11). The same algorithm as src/ilqr.py, which is its reference and its test oracle:
//
//   - the model predicts the plan: physics prior (one Euler step) plus an MLP residual, with a
//     context vector inferred from the last K observed steps by an encoder MLP;
//   - the backward pass linearises with the physics prior's derivatives and solves the
//     thrust-bounded QP of each step;
//   - the forward pass rolls the model out under the new gains for every line-search step size
//     and keeps the cheapest plan.
//
// One implementation for two systems (template parameter Sys):
//   Planar: the 2D quadrotor, 6 states, 2 thrusts; closed-form derivatives and QP.
//   Quad3D: the 3D quadrotor, 12 states, 4 thrusts; derivatives by automatic differentiation
//           (Eigen AutoDiff) of the same templated physics step, QP by projected Newton.
//
// Network arithmetic is float (as the ONNX path, and so Eigen vectorises tanh); states,
// derivatives and the backward pass are double.

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Eigen/Dense>
#include <unsupported/Eigen/AutoDiff>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

using VecF = Eigen::VectorXf;
using MatF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowsD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr double R_COST = 0.1;
const std::array<double, 5> STEP_SIZES = {1.0, 0.5, 0.25, 0.1, 0.0};

// ---------------------------------------------------------------------------------------------
// Systems

// The 2D quadrotor: state [px, pz, vx, vz, phi, omega], thrusts [left, right]
struct Planar {
    static constexpr int NX = 6, NU = 2, NPOS = 2;
    struct Params {
        double mass, inertia, arm, dt, g;
    };
    static constexpr std::array<double, NX> Q = {5.0, 5.0, 0.1, 0.1, 0.1, 0.1};
    using VecX = Eigen::Matrix<double, NX, 1>;
    using VecU = Eigen::Matrix<double, NU, 1>;
    using MatXX = Eigen::Matrix<double, NX, NX>;
    using MatXU = Eigen::Matrix<double, NX, NU>;
    using MatUU = Eigen::Matrix<double, NU, NU>;

    // src.model.physics_step: one explicit Euler step of the nominal drone
    template <class T>
    static Eigen::Matrix<T, NX, 1> step(const Params& p, const Eigen::Matrix<T, NX, 1>& x,
                                        const Eigen::Matrix<T, NU, 1>& u) {
        using std::cos;
        using std::sin;
        const T total = u(0) + u(1), s = sin(x(4)), c = cos(x(4));
        Eigen::Matrix<T, NX, 1> rate;
        rate << x(2), x(3), -total * s / p.mass, total * c / p.mass - p.g, x(5), (u(1) - u(0)) * p.arm / p.inertia;
        return x + p.dt * rate;
    }

    // src.ilqr.prior_jacobians, one step, closed form
    static void jacobian(const Params& p, const VecX& x, const VecU& u, MatXX& A, MatXU& B) {
        const double dt = p.dt, m = p.mass, total = u(0) + u(1), s = std::sin(x(4)), c = std::cos(x(4));
        A.setIdentity();
        A(0, 2) = A(1, 3) = A(4, 5) = dt;
        A(2, 4) = -dt * total * c / m;
        A(3, 4) = -dt * total * s / m;
        B.setZero();
        B.row(2).setConstant(-dt * s / m);
        B.row(3).setConstant(dt * c / m);
        B(5, 0) = -dt * p.arm / p.inertia;
        B(5, 1) = dt * p.arm / p.inertia;
    }

    // src.ilqr.box_qp: min 0.5 d'Hd + g'd, lo <= d <= hi, two variables, closed form
    static VecU box_qp(const MatUU& H, const VecU& g, const VecU& lo, const VecU& hi,
                       std::array<bool, NU>& free) {
        const double det = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
        VecU d(H(1, 1) * -g(0) + H(0, 1) * g(1), H(1, 0) * g(0) - H(0, 0) * g(1));
        d /= det;
        if (d(0) >= lo(0) && d(0) <= hi(0) && d(1) >= lo(1) && d(1) <= hi(1)) {
            free = {true, true};
            return d;
        }
        // the optimum is on an edge (one variable at a bound) or a corner
        double best = std::numeric_limits<double>::infinity();
        VecU best_d = VecU::Zero();
        for (int i = 0; i < 2; ++i) {
            const int j = 1 - i;
            for (double bound : {lo(i), hi(i)}) {
                VecU e;
                e(i) = bound;
                e(j) = std::clamp(-(g(j) + H(j, i) * bound) / H(j, j), lo(j), hi(j));
                const double val = 0.5 * e.dot(H * e) + g.dot(e);
                if (val < best) {
                    best = val;
                    best_d = e;
                    free = {false, false};
                    free[j] = lo(j) < e(j) && e(j) < hi(j);
                }
            }
        }
        return best_d;
    }

    static Params params(const py::dict& d) {
        auto get = [&](const char* k) { return d[k].cast<double>(); };
        return Params{get("mass"), get("inertia"), get("arm"), get("dt"), get("g")};
    }
};

// The 3D quadrotor: state [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r], 4 rotor thrusts
struct Quad3D {
    static constexpr int NX = 12, NU = 4, NPOS = 3;
    struct Params {
        double mass, ixx, iyy, izz, arm, gamma, dt, g;
    };
    static constexpr std::array<double, NX> Q = {5.0, 5.0, 5.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
    using VecX = Eigen::Matrix<double, NX, 1>;
    using VecU = Eigen::Matrix<double, NU, 1>;
    using MatXX = Eigen::Matrix<double, NX, NX>;
    using MatXU = Eigen::Matrix<double, NX, NU>;
    using MatUU = Eigen::Matrix<double, NU, NU>;

    // src.model.physics_step_3d: one explicit Euler step of the rigid body, R = Rz Ry Rx
    template <class T>
    static Eigen::Matrix<T, NX, 1> step(const Params& p, const Eigen::Matrix<T, NX, 1>& x,
                                        const Eigen::Matrix<T, NU, 1>& u) {
        using std::cos;
        using std::sin;
        const T cf = cos(x(6)), sf = sin(x(6)), ct = cos(x(7)), st = sin(x(7)), cp = cos(x(8)), sp = sin(x(8));
        const T wp = x(9), wq = x(10), wr = x(11);
        const T a_t = (u(0) + u(1) + u(2) + u(3)) / p.mass;
        const T mx = p.arm * (u(0) + u(1) - u(2) - u(3));
        const T my = p.arm * (-u(0) + u(1) + u(2) - u(3));
        const T mz = p.gamma * (-u(0) + u(1) - u(2) + u(3));
        Eigen::Matrix<T, NX, 1> rate;
        rate << x(3), x(4), x(5),
            a_t * (cp * st * cf + sp * sf), a_t * (sp * st * cf - cp * sf), a_t * ct * cf - p.g,
            wp + (sf * wq + cf * wr) * st / ct, cf * wq - sf * wr, (sf * wq + cf * wr) / ct,
            (mx - (p.izz - p.iyy) * wq * wr) / p.ixx, (my - (p.ixx - p.izz) * wp * wr) / p.iyy,
            (mz - (p.iyy - p.ixx) * wp * wq) / p.izz;
        return x + p.dt * rate;
    }

    // derivatives of step by forward-mode automatic differentiation (exact, no hand derivation)
    static void jacobian(const Params& p, const VecX& x, const VecU& u, MatXX& A, MatXU& B) {
        using AD = Eigen::AutoDiffScalar<Eigen::Matrix<double, NX + NU, 1>>;
        Eigen::Matrix<AD, NX, 1> xa;
        Eigen::Matrix<AD, NU, 1> ua;
        for (int i = 0; i < NX; ++i) xa(i) = AD(x(i), NX + NU, i);
        for (int i = 0; i < NU; ++i) ua(i) = AD(u(i), NX + NU, NX + i);
        const Eigen::Matrix<AD, NX, 1> y = step<AD>(p, xa, ua);
        for (int i = 0; i < NX; ++i) {
            A.row(i) = y(i).derivatives().template head<NX>().transpose();
            B.row(i) = y(i).derivatives().template tail<NU>().transpose();
        }
    }

    // src.ilqr.box_qp_newton: projected Newton from d = 0 clipped into the box
    static VecU box_qp(const MatUU& H, const VecU& g, const VecU& lo, const VecU& hi,
                       std::array<bool, NU>& free) {
        auto f = [&](const VecU& v) { return 0.5 * v.dot(H * v) + g.dot(v); };
        auto clamped_mask = [&](const VecU& v, const VecU& grad) {
            std::array<bool, NU> c{};
            for (int i = 0; i < NU; ++i) c[i] = (v(i) <= lo(i) && grad(i) > 0) || (v(i) >= hi(i) && grad(i) < 0);
            return c;
        };
        VecU x = VecU::Zero().cwiseMax(lo).cwiseMin(hi);
        for (int it = 0; it < 50; ++it) {
            const VecU grad = g + H * x;
            const std::array<bool, NU> clamped = clamped_mask(x, grad);
            std::vector<int> idx;
            for (int i = 0; i < NU; ++i)
                if (!clamped[i]) idx.push_back(i);
            if (idx.empty()) break;
            const int nf = static_cast<int>(idx.size());
            Eigen::MatrixXd Hf(nf, nf);
            Eigen::VectorXd gf(nf);
            for (int a = 0; a < nf; ++a) {
                gf(a) = grad(idx[a]);
                for (int b = 0; b < nf; ++b) Hf(a, b) = H(idx[a], idx[b]);
            }
            const Eigen::VectorXd sf = -Hf.partialPivLu().solve(gf);
            VecU step = VecU::Zero();
            for (int a = 0; a < nf; ++a) step(idx[a]) = sf(a);
            if (step.cwiseAbs().maxCoeff() < 1e-12) break;
            const double val = f(x);
            double alpha = 1.0;
            VecU xn;
            while (true) {  // projected Armijo line search
                xn = (x + alpha * step).cwiseMax(lo).cwiseMin(hi);
                if (f(xn) - val <= 0.1 * grad.dot(xn - x) || alpha < 1e-6) break;
                alpha *= 0.5;
            }
            const bool done = std::abs(val - f(xn)) <= 1e-14 * (1 + std::abs(val));
            x = xn;
            if (done) break;
        }
        const std::array<bool, NU> clamped = clamped_mask(x, g + H * x);
        for (int i = 0; i < NU; ++i) free[i] = !clamped[i];
        return x;
    }

    static Params params(const py::dict& d) {
        auto get = [&](const char* k) { return d[k].cast<double>(); };
        return Params{get("mass"), get("ixx"), get("iyy"), get("izz"), get("arm"), get("gamma"), get("dt"), get("g")};
    }
};

// ---------------------------------------------------------------------------------------------
// The learned model

// A tanh MLP: Linear (tanh Linear)*; weights row-major (out, in), as torch.nn.Linear
struct MLP {
    std::vector<MatF> W;
    std::vector<VecF> b;

    VecF hidden_from(VecF h, size_t first) const {
        for (size_t i = first; i < W.size(); ++i) {
            h = W[i] * h + b[i];
            if (i + 1 < W.size()) h = h.array().tanh().matrix();
        }
        return h;
    }
    VecF operator()(const VecF& x) const {
        if (W.empty()) throw std::runtime_error("empty MLP");
        VecF h = W[0] * x + b[0];
        if (W.size() > 1) h = h.array().tanh().matrix();
        return hidden_from(h, 1);
    }
};

// The physics prior alone, or src.model.DynamicsMLP/HistoryDynamics with physics_prior
// (next = physics step + residual) or without (next = x + delta).
template <class Sys>
struct Dynamics {
    static constexpr int NX = Sys::NX, NU = Sys::NU, NS = Sys::NX - Sys::NPOS, NIN = NS + Sys::NU;
    using VecX = typename Sys::VecX;
    using VecU = typename Sys::VecU;

    typename Sys::Params phys{};
    bool has_net = false, physics_prior = true;
    MLP net;
    VecF in_mean, in_std;    // network input normalizer: [non-position state, thrusts, context]
    VecX res_mean, res_std;  // residual (physics_prior) or delta (otherwise) denormalizer
    int context_dim = 0;
    // history encoder (HistoryDynamics)
    int history_len = 0;
    bool residual_history = false;
    MLP encoder;
    VecF hist_mean, hist_std, default_context;

    VecX physics(const VecX& x, const VecU& u) const { return Sys::template step<double>(phys, x, u); }

    // first layer of the network with the context folded into its bias: the context is the
    // same over a whole plan, so its part of the first matrix product is done once
    struct Folded {
        MatF W0;  // (hidden, NIN)
        VecF b0;
    };
    Folded fold(const VecF& ctx) const {
        Folded f;
        if (!has_net) return f;
        if (ctx.size() != context_dim) throw std::invalid_argument("context has the wrong size");
        f.W0 = net.W[0].leftCols(NIN);
        f.b0 = net.b[0];
        if (context_dim) {
            const VecF nc = (ctx - in_mean.tail(context_dim)).cwiseQuotient(in_std.tail(context_dim));
            f.b0 += net.W[0].rightCols(context_dim) * nc;
        }
        return f;
    }

    VecX step(const VecX& x, const VecU& u, const Folded& f) const {
        if (!has_net) return physics(x, u);
        VecF in(NIN);
        for (int i = 0; i < NS; ++i) in(i) = static_cast<float>(x(Sys::NPOS + i));
        for (int i = 0; i < NU; ++i) in(NS + i) = static_cast<float>(u(i));
        in = (in - in_mean.head(NIN)).cwiseQuotient(in_std.head(NIN));
        VecF h = f.W0 * in + f.b0;
        if (net.W.size() > 1) h = h.array().tanh().matrix();
        const VecX out = net.hidden_from(h, 1).template cast<double>();
        const VecX delta = out.cwiseProduct(res_std) + res_mean;
        return physics_prior ? VecX(physics(x, u) + delta) : VecX(x + delta);
    }

    // HistoryDynamics.make_context: hist_states (K+1, NX), hist_thrusts (K, NU) -> (context_dim).
    // Per-step features as src.model.history_features: [state, thrusts, change of state]
    VecF context(const RowsD& hs, const RowsD& ha) const {
        if (!history_len) return VecF(0);
        if (hs.rows() != history_len + 1 || ha.rows() != history_len || hs.cols() != NX || ha.cols() != NU)
            throw std::invalid_argument("history must be (K+1, nx) states and (K, nu) thrusts");
        constexpr int NF = 2 * NS + NU;
        VecF feats(history_len * NF);
        for (int k = 0; k < history_len; ++k) {
            const VecX x = hs.row(k).transpose(), nx = hs.row(k + 1).transpose();
            const VecU u = ha.row(k).transpose();
            const VecX base = residual_history ? physics(x, u) : x;
            for (int i = 0; i < NS; ++i) {
                feats(NF * k + i) = static_cast<float>(x(Sys::NPOS + i));
                feats(NF * k + NS + NU + i) = static_cast<float>(nx(Sys::NPOS + i) - base(Sys::NPOS + i));
            }
            for (int i = 0; i < NU; ++i) feats(NF * k + NS + i) = static_cast<float>(u(i));
            feats.segment(NF * k, NF) = (feats.segment(NF * k, NF) - hist_mean).cwiseQuotient(hist_std);
        }
        return encoder(feats);
    }

    VecX predict(const VecX& x, const VecU& u, const VecF& ctx) const { return step(x, u, fold(ctx)); }
};

// ---------------------------------------------------------------------------------------------
// The planner

template <class Sys>
struct Planner {
    static constexpr int NX = Sys::NX, NU = Sys::NU;
    using VecX = typename Sys::VecX;
    using VecU = typename Sys::VecU;
    using MatXX = typename Sys::MatXX;
    using MatXU = typename Sys::MatXU;
    using MatUU = typename Sys::MatUU;
    using MatUX = Eigen::Matrix<double, NU, NX>;

    Dynamics<Sys> model;
    typename Sys::Params prior;  // linearisation: the nominal physics prior
    int H, iters;
    double hover;
    VecU lo, hi;

    // iLQR from the warm start U (H, nu) towards ref (H, nx) (reference for x_1..x_H)
    RowsD plan(const VecX& x0, const RowsD& U_init, const RowsD& ref, const VecF& ctx) const {
        if (U_init.rows() != H || U_init.cols() != NU || ref.rows() != H || ref.cols() != NX)
            throw std::invalid_argument("U must be (H, nu) and ref (H, nx)");
        const typename Dynamics<Sys>::Folded f = model.fold(ctx);
        std::vector<VecX> X(H + 1), Xn(H + 1), r(H);
        std::vector<VecU> U(H), Un(H), d(H);
        std::vector<MatUX> K(H);
        for (int k = 0; k < H; ++k) {
            U[k] = U_init.row(k).transpose();
            r[k] = ref.row(k).transpose();
        }
        // rollout of the warm start (thrusts clipped, as in the forward pass)
        X[0] = x0;
        for (int k = 0; k < H; ++k) X[k + 1] = model.step(X[k], U[k].cwiseMax(lo).cwiseMin(hi), f);

        const VecX q = Eigen::Map<const VecX>(Sys::Q.data());
        const MatXX Qxx_cost = (2 * q).asDiagonal();
        const MatUU Ruu = 2 * R_COST * MatUU::Identity();
        MatXX A;
        MatXU B;
        for (int it = 0; it < iters; ++it) {
            // backward pass
            VecX Vx = 2 * q.cwiseProduct(X[H] - r[H - 1]);
            MatXX Vxx = Qxx_cost;
            for (int k = H - 1; k >= 0; --k) {
                Sys::jacobian(prior, X[k], U[k], A, B);
                const MatXX Vxx_a = Vxx * A;
                const MatXU Vxx_b = Vxx * B;
                const VecX Qx = A.transpose() * Vx;
                const VecU Qu = 2 * R_COST * (U[k].array() - hover).matrix() + B.transpose() * Vx;
                const MatXX Qxx = A.transpose() * Vxx_a;
                const MatUX Qux = B.transpose() * Vxx_a;
                const MatUU Quu = Ruu + B.transpose() * Vxx_b;
                std::array<bool, NU> free{};
                d[k] = Sys::box_qp(Quu, Qu, lo - U[k], hi - U[k], free);
                // feedback only on thrusts not held at a bound: K_free = -Quu_ff^-1 Qux_f
                K[k].setZero();
                std::vector<int> idx;
                for (int i = 0; i < NU; ++i)
                    if (free[i]) idx.push_back(i);
                if (!idx.empty()) {
                    const int nf = static_cast<int>(idx.size());
                    Eigen::MatrixXd Hf(nf, nf), Qf(nf, NX);
                    for (int a = 0; a < nf; ++a) {
                        Qf.row(a) = Qux.row(idx[a]);
                        for (int b = 0; b < nf; ++b) Hf(a, b) = Quu(idx[a], idx[b]);
                    }
                    const Eigen::MatrixXd Kf = -Hf.ldlt().solve(Qf);
                    for (int a = 0; a < nf; ++a) K[k].row(idx[a]) = Kf.row(a);
                }
                const MatXU KQuu = K[k].transpose() * Quu;
                Vx = Qx + KQuu * d[k] + K[k].transpose() * Qu + Qux.transpose() * d[k];
                Vxx = Qxx + KQuu * K[k] + K[k].transpose() * Qux + Qux.transpose() * K[k];
                if (k > 0) {
                    Vx += 2 * q.cwiseProduct(X[k] - r[k - 1]);
                    Vxx += Qxx_cost;
                }
                Vxx = 0.5 * (Vxx + Vxx.transpose()).eval();
            }
            // forward pass: every step size, keep the cheapest (NaN counts as 1e30, ties: first)
            double best = std::numeric_limits<double>::infinity();
            std::vector<VecX> Xbest(H + 1);
            std::vector<VecU> Ubest(H);
            for (double alpha : STEP_SIZES) {
                double cost = 0;
                Xn[0] = x0;
                for (int k = 0; k < H; ++k) {
                    Un[k] = (U[k] + alpha * d[k] + K[k] * (Xn[k] - X[k])).cwiseMax(lo).cwiseMin(hi);
                    Xn[k + 1] = model.step(Xn[k], Un[k], f);
                    cost += q.dot((Xn[k + 1] - r[k]).cwiseAbs2()) + R_COST * (Un[k].array() - hover).square().sum();
                }
                if (std::isnan(cost)) cost = 1e30;
                if (cost < best) {
                    best = cost;
                    Xbest = Xn;
                    Ubest = Un;
                }
            }
            X = Xbest;
            U = Ubest;
        }
        RowsD out(H, NU);
        for (int k = 0; k < H; ++k) out.row(k) = U[k].transpose();
        return out;
    }
};

// ---------------------------------------------------------------------------------------------
// Python bindings: Physics/Dynamics/Planner/physics (planar, the names of the first version) and
// Physics3D/Dynamics3D/Planner3D/physics3d

template <class Sys>
void bind_system(py::module_& m, const std::string& cls, const std::string& fn) {
    using Dyn = Dynamics<Sys>;
    using Pl = Planner<Sys>;
    using VecX = typename Sys::VecX;
    using VecU = typename Sys::VecU;
    constexpr int NIN = Dyn::NIN;

    py::class_<typename Sys::Params>(m, ("Physics" + cls).c_str());
    m.def(("physics" + fn).c_str(), &Sys::params, "Physics constants from a dict (src.model.PHYSICS / PHYSICS_3D keys)");

    py::class_<Dyn>(m, ("Dynamics" + cls).c_str())
        .def(py::init([](const typename Sys::Params& phys) {
                 Dyn d;
                 d.phys = phys;
                 return d;
             }),
             py::arg("physics"), "The physics prior alone")
        .def(py::init([](const typename Sys::Params& phys, const MLP& net, const VecF& in_mean, const VecF& in_std,
                         const VecX& res_mean, const VecX& res_std, bool physics_prior, int context_dim) {
                 if (in_mean.size() != NIN + context_dim || in_std.size() != NIN + context_dim ||
                     net.W[0].cols() != NIN + context_dim || net.W.back().rows() != Sys::NX)
                     throw std::invalid_argument("network or normalizer shapes do not match");
                 Dyn d;
                 d.phys = phys;
                 d.has_net = true;
                 d.net = net;
                 d.in_mean = in_mean;
                 d.in_std = in_std;
                 d.res_mean = res_mean;
                 d.res_std = res_std;
                 d.physics_prior = physics_prior;
                 d.context_dim = context_dim;
                 return d;
             }),
             py::arg("physics"), py::arg("net"), py::arg("in_mean"), py::arg("in_std"), py::arg("res_mean"),
             py::arg("res_std"), py::arg("physics_prior"), py::arg("context_dim"),
             "A network model: physics step + residual (physics_prior) or x + delta")
        .def("set_history",
             [](Dyn& d, int history_len, bool residual_history, const MLP& encoder, const VecF& hist_mean,
                const VecF& hist_std, const VecF& default_context) {
                 constexpr int NF = 2 * Dyn::NS + Sys::NU;
                 if (hist_mean.size() != NF || hist_std.size() != NF ||
                     encoder.W[0].cols() != NF * history_len || encoder.W.back().rows() != d.context_dim ||
                     default_context.size() != d.context_dim)
                     throw std::invalid_argument("encoder shapes do not match");
                 d.history_len = history_len;
                 d.residual_history = residual_history;
                 d.encoder = encoder;
                 d.hist_mean = hist_mean;
                 d.hist_std = hist_std;
                 d.default_context = default_context;
             },
             py::arg("history_len"), py::arg("residual_history"), py::arg("encoder"), py::arg("hist_mean"),
             py::arg("hist_std"), py::arg("default_context"), "The history encoder (HistoryDynamics)")
        .def_readonly("context_dim", &Dyn::context_dim)
        .def_readonly("history_len", &Dyn::history_len)
        .def_readonly("default_context", &Dyn::default_context)
        .def("predict", &Dyn::predict, py::arg("x"), py::arg("u"), py::arg("context"), "Next state of one step")
        .def("context", &Dyn::context, py::arg("hist_states"), py::arg("hist_thrusts"),
             "Context from the last K steps: states (K+1, nx), thrusts (K, nu)");

    py::class_<Pl>(m, ("Planner" + cls).c_str())
        .def(py::init([](const Dyn& model, const typename Sys::Params& prior, int H, int iters, double hover,
                         const VecU& lo, const VecU& hi) {
                 if (H < 1 || iters < 0) throw std::invalid_argument("need H >= 1 and iters >= 0");
                 return Pl{model, prior, H, iters, hover, lo, hi};
             }),
             py::arg("model"), py::arg("prior"), py::arg("horizon"), py::arg("iters"), py::arg("hover"),
             py::arg("lo"), py::arg("hi"))
        .def("plan", &Pl::plan, py::arg("x0"), py::arg("U"), py::arg("ref"), py::arg("context"),
             "iLQR from the warm start U (H, nu) towards ref (H, nx); returns the new plan (H, nu)");

    // the pieces, for tests against src/ilqr.py and src/model.py
    const std::string sfx = fn.empty() ? "" : "_" + fn;
    m.def(("box_qp" + sfx).c_str(), [](const typename Sys::MatUU& H, const VecU& g, const VecU& lo, const VecU& hi) {
        std::array<bool, Sys::NU> free{};
        const VecU d = Sys::box_qp(H, g, lo, hi, free);
        return py::make_tuple(d, free);
    });
    m.def(("prior_jacobian" + sfx).c_str(), [](const typename Sys::Params& p, const VecX& x, const VecU& u) {
        typename Sys::MatXX A;
        typename Sys::MatXU B;
        Sys::jacobian(p, x, u, A, B);
        return py::make_tuple(A, B);
    });
    m.def(("physics_step" + sfx).c_str(), [](const typename Sys::Params& p, const VecX& x, const VecU& u) {
        return VecX(Sys::template step<double>(p, x, u));
    });
}

PYBIND11_MODULE(_ilqr, m) {
    m.doc() = "Box-constrained iLQR over a learned quadrotor dynamics model, 2D and 3D (C++ port of src/ilqr.py)";
    py::class_<MLP>(m, "MLP")
        .def(py::init([](const std::vector<MatF>& W, const std::vector<VecF>& b) {
                 if (W.size() != b.size() || W.empty()) throw std::invalid_argument("W and b must match");
                 for (size_t i = 0; i < W.size(); ++i) {
                     if (W[i].rows() != b[i].size() || (i && W[i].cols() != W[i - 1].rows()))
                         throw std::invalid_argument("layer shapes do not chain");
                 }
                 return MLP{W, b};
             }),
             py::arg("W"), py::arg("b"))
        .def("__call__", &MLP::operator());
    bind_system<Planar>(m, "", "");        // Physics, Dynamics, Planner, physics(), box_qp, ...
    bind_system<Quad3D>(m, "3D", "3d");    // Physics3D, Dynamics3D, Planner3D, physics3d(), box_qp_3d, ...
}
