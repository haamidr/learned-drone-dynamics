// Box-constrained iLQR over a learned quadrotor dynamics model, in C++ (Eigen), for Python
// (pybind11). The same algorithm as src/ilqr.py, which is its reference and its test oracle:
//
//   - the model predicts the plan: physics prior (one Euler step) plus an MLP residual, with a
//     context vector inferred from the last K observed steps by an encoder MLP;
//   - the backward pass linearises with the physics prior's derivatives (closed form) and
//     solves the two-thrust box QP per step in closed form;
//   - the forward pass rolls the model out under the new gains for every line-search step size
//     and keeps the cheapest plan.
//
// Network arithmetic is float (as the ONNX path, and so Eigen vectorises tanh); states,
// derivatives and the backward pass are double.

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec2 = Eigen::Vector2d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat62 = Eigen::Matrix<double, 6, 2>;
using Mat26 = Eigen::Matrix<double, 2, 6>;
using Mat2 = Eigen::Matrix2d;
using VecF = Eigen::VectorXf;
using MatF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowsD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr int N_POS = 2;  // px, pz: not network inputs (the model is translation-invariant)
const std::array<double, 6> Q_COST = {5.0, 5.0, 0.1, 0.1, 0.1, 0.1};
constexpr double R_COST = 0.1;
const std::array<double, 5> STEP_SIZES = {1.0, 0.5, 0.25, 0.1, 0.0};

struct Physics {
    double mass, inertia, arm, dt, g;
};

// src.model.physics_step: one explicit Euler step of the nominal drone
Vec6 physics_step(const Physics& p, const Vec6& x, const Vec2& u) {
    const double total = u(0) + u(1), s = std::sin(x(4)), c = std::cos(x(4));
    Vec6 rate;
    rate << x(2), x(3), -total * s / p.mass, total * c / p.mass - p.g, x(5),
        (u(1) - u(0)) * p.arm / p.inertia;
    return x + p.dt * rate;
}

// src.ilqr.prior_jacobians, one step: A = d x_next / d x, B = d x_next / d u
void prior_jacobian(const Physics& p, const Vec6& x, const Vec2& u, Mat6& A, Mat62& B) {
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

// src.ilqr.box_qp: min 0.5 d'Hd + g'd, lo <= d <= hi, two variables, closed form.
// Returns d; free[i] is true for variables not held at a bound.
Vec2 box_qp(const Mat2& H, const Vec2& g, const Vec2& lo, const Vec2& hi, std::array<bool, 2>& free) {
    const double det = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
    Vec2 d(H(1, 1) * -g(0) + H(0, 1) * g(1), H(1, 0) * g(0) - H(0, 0) * g(1));
    d /= det;
    if (d(0) >= lo(0) && d(0) <= hi(0) && d(1) >= lo(1) && d(1) <= hi(1)) {
        free = {true, true};
        return d;
    }
    // the optimum is on an edge (one variable at a bound) or a corner
    double best = std::numeric_limits<double>::infinity();
    Vec2 best_d = Vec2::Zero();
    for (int i = 0; i < 2; ++i) {
        const int j = 1 - i;
        for (double bound : {lo(i), hi(i)}) {
            Vec2 e;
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

// The model: physics prior alone, or src.model.DynamicsMLP/HistoryDynamics with physics_prior
// (next = physics_step + residual) or without (next = x + delta).
struct Dynamics {
    Physics phys{};
    bool has_net = false, physics_prior = true;
    MLP net;
    VecF in_mean, in_std;          // network input normalizer: [vx, vz, phi, omega, u, context]
    Vec6 res_mean, res_std;        // residual (physics_prior) or delta (otherwise) denormalizer
    int context_dim = 0;
    // history encoder (HistoryDynamics)
    int history_len = 0;
    bool residual_history = false;
    MLP encoder;
    VecF hist_mean, hist_std, default_context;

    // first layer of the network with the context folded into its bias: the context is the
    // same over a whole plan, so its part of the first matrix product is done once
    struct Folded {
        MatF W0;  // (hidden, 6): columns for [vx, vz, phi, omega, u0, u1]
        VecF b0;
    };
    Folded fold(const VecF& ctx) const {
        Folded f;
        if (!has_net) return f;
        if (ctx.size() != context_dim) throw std::invalid_argument("context has the wrong size");
        f.W0 = net.W[0].leftCols(6);
        f.b0 = net.b[0];
        if (context_dim) {
            const VecF nc = (ctx - in_mean.tail(context_dim)).cwiseQuotient(in_std.tail(context_dim));
            f.b0 += net.W[0].rightCols(context_dim) * nc;
        }
        return f;
    }

    Vec6 step(const Vec6& x, const Vec2& u, const Folded& f) const {
        if (!has_net) return physics_step(phys, x, u);
        VecF in(6);
        for (int i = 0; i < 4; ++i) in(i) = static_cast<float>(x(N_POS + i));
        in(4) = static_cast<float>(u(0));
        in(5) = static_cast<float>(u(1));
        in = (in - in_mean.head(6)).cwiseQuotient(in_std.head(6));
        VecF h = f.W0 * in + f.b0;
        if (net.W.size() > 1) h = h.array().tanh().matrix();
        const Vec6 out = net.hidden_from(h, 1).cast<double>();
        const Vec6 delta = out.cwiseProduct(res_std) + res_mean;
        return physics_prior ? Vec6(physics_step(phys, x, u) + delta) : Vec6(x + delta);
    }

    // HistoryDynamics.make_context: hist_states (K+1, 6), hist_thrusts (K, 2) -> (context_dim)
    VecF context(const RowsD& hs, const RowsD& ha) const {
        if (!history_len) return VecF(0);
        if (hs.rows() != history_len + 1 || ha.rows() != history_len || hs.cols() != 6 || ha.cols() != 2)
            throw std::invalid_argument("history must be (K+1, 6) states and (K, 2) thrusts");
        VecF feats(history_len * 10);
        for (int k = 0; k < history_len; ++k) {
            const Vec6 x = hs.row(k).transpose(), nx = hs.row(k + 1).transpose();
            const Vec2 u = ha.row(k).transpose();
            const Vec6 base = residual_history ? physics_step(phys, x, u) : x;
            for (int i = 0; i < 4; ++i) {
                feats(10 * k + i) = static_cast<float>(x(N_POS + i));
                feats(10 * k + 6 + i) = static_cast<float>(nx(N_POS + i) - base(N_POS + i));
            }
            feats(10 * k + 4) = static_cast<float>(u(0));
            feats(10 * k + 5) = static_cast<float>(u(1));
            feats.segment(10 * k, 10) =
                (feats.segment(10 * k, 10) - hist_mean).cwiseQuotient(hist_std);
        }
        return encoder(feats);
    }

    Vec6 predict(const Vec6& x, const Vec2& u, const VecF& ctx) const { return step(x, u, fold(ctx)); }
};

struct Planner {
    Dynamics model;
    Physics prior;  // linearisation: the nominal physics prior
    int H, iters;
    double hover;
    Vec2 lo, hi;

    // iLQR from the warm start U (H, 2) towards ref (H, 6) (reference for x_1..x_H)
    RowsD plan(const Vec6& x0, const RowsD& U_init, const RowsD& ref, const VecF& ctx) const {
        if (U_init.rows() != H || U_init.cols() != 2 || ref.rows() != H || ref.cols() != 6)
            throw std::invalid_argument("U must be (H, 2) and ref (H, 6)");
        const Dynamics::Folded f = model.fold(ctx);
        std::vector<Vec6> X(H + 1), Xn(H + 1), r(H);
        std::vector<Vec2> U(H), Un(H), d(H);
        std::vector<Mat26> K(H);
        for (int k = 0; k < H; ++k) {
            U[k] = U_init.row(k).transpose();
            r[k] = ref.row(k).transpose();
        }
        // rollout of the warm start (thrusts clipped, as in the forward pass)
        X[0] = x0;
        for (int k = 0; k < H; ++k) X[k + 1] = model.step(X[k], U[k].cwiseMax(lo).cwiseMin(hi), f);

        const Vec6 q = Eigen::Map<const Vec6>(Q_COST.data());
        const Mat6 Qxx_cost = (2 * q).asDiagonal();
        const Mat2 Ruu = 2 * R_COST * Mat2::Identity();
        Mat6 A;
        Mat62 B;
        for (int it = 0; it < iters; ++it) {
            // backward pass
            Vec6 Vx = 2 * q.cwiseProduct(X[H] - r[H - 1]);
            Mat6 Vxx = Qxx_cost;
            for (int k = H - 1; k >= 0; --k) {
                prior_jacobian(prior, X[k], U[k], A, B);
                const Mat6 Vxx_a = Vxx * A;
                const Mat62 Vxx_b = Vxx * B;
                const Vec6 Qx = A.transpose() * Vx;
                const Vec2 Qu = 2 * R_COST * (U[k].array() - hover).matrix() + B.transpose() * Vx;
                const Mat6 Qxx = A.transpose() * Vxx_a;
                const Mat26 Qux = B.transpose() * Vxx_a;
                const Mat2 Quu = Ruu + B.transpose() * Vxx_b;
                std::array<bool, 2> free{};
                d[k] = box_qp(Quu, Qu, lo - U[k], hi - U[k], free);
                K[k].setZero();
                if (free[0] && free[1]) {
                    K[k] = -Quu.ldlt().solve(Qux);
                } else if (free[0] || free[1]) {
                    const int i = free[0] ? 0 : 1;
                    K[k].row(i) = -Qux.row(i) / Quu(i, i);
                }
                const Eigen::Matrix<double, 6, 2> KQuu = K[k].transpose() * Quu;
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
            std::vector<Vec6> Xbest(H + 1);
            std::vector<Vec2> Ubest(H);
            for (double alpha : STEP_SIZES) {
                double cost = 0;
                Xn[0] = x0;
                for (int k = 0; k < H; ++k) {
                    Un[k] = (U[k] + alpha * d[k] + K[k] * (Xn[k] - X[k])).cwiseMax(lo).cwiseMin(hi);
                    Xn[k + 1] = model.step(Xn[k], Un[k], f);
                    cost += q.dot((Xn[k + 1] - r[k]).cwiseAbs2()) +
                            R_COST * (Un[k].array() - hover).square().sum();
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
        RowsD out(H, 2);
        for (int k = 0; k < H; ++k) out.row(k) = U[k].transpose();
        return out;
    }
};

Physics physics_from_dict(const py::dict& p) {
    auto get = [&](const char* k) { return p[k].cast<double>(); };
    return Physics{get("mass"), get("inertia"), get("arm"), get("dt"), get("g")};
}

PYBIND11_MODULE(_ilqr, m) {
    m.doc() = "Box-constrained iLQR over a learned quadrotor dynamics model (C++ port of src/ilqr.py)";

    py::class_<Physics>(m, "Physics")
        .def_readonly("mass", &Physics::mass)
        .def_readonly("inertia", &Physics::inertia)
        .def_readonly("arm", &Physics::arm)
        .def_readonly("dt", &Physics::dt)
        .def_readonly("g", &Physics::g);
    m.def("physics", &physics_from_dict, "Physics constants from a dict (src.model.PHYSICS keys)");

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

    py::class_<Dynamics>(m, "Dynamics")
        .def(py::init([](const Physics& phys) {
                 Dynamics d;
                 d.phys = phys;
                 return d;
             }),
             py::arg("physics"), "The physics prior alone")
        .def(py::init([](const Physics& phys, const MLP& net, const VecF& in_mean, const VecF& in_std,
                         const Vec6& res_mean, const Vec6& res_std, bool physics_prior, int context_dim) {
                 if (in_mean.size() != 6 + context_dim || in_std.size() != 6 + context_dim ||
                     net.W[0].cols() != 6 + context_dim || net.W.back().rows() != 6)
                     throw std::invalid_argument("network or normalizer shapes do not match");
                 Dynamics d;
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
             py::arg("physics"), py::arg("net"), py::arg("in_mean"), py::arg("in_std"),
             py::arg("res_mean"), py::arg("res_std"), py::arg("physics_prior"), py::arg("context_dim"),
             "A network model: physics_step + residual (physics_prior) or x + delta")
        .def("set_history",
             [](Dynamics& d, int history_len, bool residual_history, const MLP& encoder,
                const VecF& hist_mean, const VecF& hist_std, const VecF& default_context) {
                 if (hist_mean.size() != 10 || hist_std.size() != 10 ||
                     encoder.W[0].cols() != 10 * history_len || encoder.W.back().rows() != d.context_dim ||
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
        .def_readonly("context_dim", &Dynamics::context_dim)
        .def_readonly("history_len", &Dynamics::history_len)
        .def_readonly("default_context", &Dynamics::default_context)
        .def("predict", &Dynamics::predict, py::arg("x"), py::arg("u"), py::arg("context"),
             "Next state of one step")
        .def("context", &Dynamics::context, py::arg("hist_states"), py::arg("hist_thrusts"),
             "Context from the last K steps: states (K+1, 6), thrusts (K, 2)");

    py::class_<Planner>(m, "Planner")
        .def(py::init([](const Dynamics& model, const Physics& prior, int H, int iters, double hover,
                         const Vec2& lo, const Vec2& hi) {
                 if (H < 1 || iters < 0) throw std::invalid_argument("need H >= 1 and iters >= 0");
                 return Planner{model, prior, H, iters, hover, lo, hi};
             }),
             py::arg("model"), py::arg("prior"), py::arg("horizon"), py::arg("iters"), py::arg("hover"),
             py::arg("lo"), py::arg("hi"))
        .def("plan", &Planner::plan, py::arg("x0"), py::arg("U"), py::arg("ref"), py::arg("context"),
             "iLQR from the warm start U (H, 2) towards ref (H, 6); returns the new plan (H, 2)");

    // the closed-form pieces, for tests against src/ilqr.py
    m.def("box_qp", [](const Mat2& H, const Vec2& g, const Vec2& lo, const Vec2& hi) {
        std::array<bool, 2> free{};
        const Vec2 d = box_qp(H, g, lo, hi, free);
        return py::make_tuple(d, free);
    });
    m.def("prior_jacobian", [](const Physics& p, const Vec6& x, const Vec2& u) {
        Mat6 A;
        Mat62 B;
        prior_jacobian(p, x, u, A, B);
        return py::make_tuple(A, B);
    });
}
