// Unit tests of the planner core (ilqr.hpp) on its own: no Python, no trained model. The
// comparison with the Python reference (src/ilqr.py) is in tests/test_ilqr_cpp.py; these check
// the C++ against mathematics instead (finite differences, optimality conditions, fixed points)
// and close the loop on the physics model.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>

#include "ilqr.hpp"

namespace {

// Crazyflie constants, as src.model.PHYSICS and PHYSICS_3D
const Planar::Params PLANAR{0.027, 1.4e-5, 0.028, 0.02, 9.8};
const Quad3D::Params QUAD3D{0.027, 1.4e-5, 1.4e-5, 2.17e-5, 0.0397 / std::sqrt(2.0), 7.94e-12 / 3.16e-10, 0.02, 9.8};

template <class Sys>
typename Sys::Params params();
template <>
Planar::Params params<Planar>() { return PLANAR; }
template <>
Quad3D::Params params<Quad3D>() { return QUAD3D; }

template <class Sys>
double hover_thrust() {
    const auto p = params<Sys>();
    return p.mass * p.g / Sys::NU;
}

// a state near hover: small attitude and rates, so the 3D Euler angles stay far from gimbal lock
template <class Sys>
typename Sys::VecX random_state(std::mt19937& rng) {
    std::uniform_real_distribution<double> pos(-0.5, 0.5), small(-0.3, 0.3);
    typename Sys::VecX x;
    for (int i = 0; i < Sys::NX; ++i) x(i) = i < Sys::NPOS ? pos(rng) : small(rng);
    return x;
}

template <class Sys>
typename Sys::VecU random_thrusts(std::mt19937& rng) {
    std::uniform_real_distribution<double> scale(0.5, 1.5);
    typename Sys::VecU u;
    for (int i = 0; i < Sys::NU; ++i) u(i) = scale(rng) * hover_thrust<Sys>();
    return u;
}

// central differences of Sys::step
template <class Sys>
void finite_difference_jacobian(const typename Sys::Params& p, const typename Sys::VecX& x,
                                const typename Sys::VecU& u, typename Sys::MatXX& A, typename Sys::MatXU& B) {
    const double eps = 1e-6;
    for (int j = 0; j < Sys::NX; ++j) {
        typename Sys::VecX xp = x, xm = x;
        xp(j) += eps;
        xm(j) -= eps;
        A.col(j) = (Sys::template step<double>(p, xp, u) - Sys::template step<double>(p, xm, u)) / (2 * eps);
    }
    for (int j = 0; j < Sys::NU; ++j) {
        typename Sys::VecU up = u, um = u;
        up(j) += eps;
        um(j) -= eps;
        B.col(j) = (Sys::template step<double>(p, x, up) - Sys::template step<double>(p, x, um)) / (2 * eps);
    }
}

template <class M1, class M2>
void expect_close(const M1& a, const M2& b, double rel, const char* what) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    for (int i = 0; i < a.rows(); ++i)
        for (int j = 0; j < a.cols(); ++j)
            EXPECT_NEAR(a(i, j), b(i, j), rel * (1 + std::abs(b(i, j)))) << what << " (" << i << ", " << j << ")";
}

// a random symmetric positive definite matrix, conditioned as a Quu of the planner
template <int N>
Eigen::Matrix<double, N, N> random_spd(std::mt19937& rng) {
    std::normal_distribution<double> n(0, 1);
    Eigen::Matrix<double, N, N> M;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) M(i, j) = n(rng);
    return M * M.transpose() + 0.1 * Eigen::Matrix<double, N, N>::Identity();
}

// KKT conditions of min 0.5 d'Hd + g'd over lo <= d <= hi, which (H positive definite) hold at
// the minimum and only there: feasible, zero gradient on free variables, gradient pointing out
// of the box on the ones at a bound. Also checks the free flags against the solution.
template <class Sys>
void expect_box_qp_optimal(const typename Sys::MatUU& H, const typename Sys::VecU& g, const typename Sys::VecU& lo,
                           const typename Sys::VecU& hi) {
    std::array<bool, Sys::NU> free{};
    const typename Sys::VecU d = Sys::box_qp(H, g, lo, hi, free);
    const typename Sys::VecU grad = H * d + g;
    const double tol = 1e-7 * (1 + g.cwiseAbs().maxCoeff());
    for (int i = 0; i < Sys::NU; ++i) {
        EXPECT_GE(d(i), lo(i) - 1e-12) << "below the box, variable " << i;
        EXPECT_LE(d(i), hi(i) + 1e-12) << "above the box, variable " << i;
        const bool at_lo = d(i) <= lo(i) + 1e-12, at_hi = d(i) >= hi(i) - 1e-12;
        if (free[i]) {
            EXPECT_NEAR(grad(i), 0, tol) << "free variable " << i << " is not stationary";
        } else {
            EXPECT_TRUE(at_lo || at_hi) << "variable " << i << " flagged as bound but inside the box";
            if (at_lo) {
                EXPECT_GE(grad(i), -tol) << "descent into the box at lo, variable " << i;
            }
            if (at_hi) {
                EXPECT_LE(grad(i), tol) << "descent into the box at hi, variable " << i;
            }
        }
    }
}

template <class Sys>
double plan_cost(const Planner<Sys>& pl, const typename Sys::VecX& x0, const RowsD& U, const RowsD& ref) {
    // the planner's objective (src.ilqr.plan), rolled out on its own model
    const auto f = pl.model.fold(VecF(0));
    typename Sys::VecX x = x0;
    double cost = 0;
    for (int k = 0; k < pl.H; ++k) {
        const typename Sys::VecU u = U.row(k).transpose();
        x = pl.model.step(x, u, f);
        for (int i = 0; i < Sys::NX; ++i) cost += Sys::Q[i] * std::pow(x(i) - ref(k, i), 2);
        cost += R_COST * (u.array() - pl.hover).square().sum();
    }
    return cost;
}

template <class Sys>
Planner<Sys> physics_planner(int H, int iters) {
    Dynamics<Sys> model;
    model.phys = params<Sys>();
    const double h = hover_thrust<Sys>();
    return Planner<Sys>{model, params<Sys>(), H, iters, h, Sys::VecU::Constant(0.2 * h), Sys::VecU::Constant(2.5 * h)};
}

// ---------------------------------------------------------------------------------------------
// Typed over both systems

template <class Sys>
class SystemTest : public ::testing::Test {};
using Systems = ::testing::Types<Planar, Quad3D>;
class SystemNames {
public:
    template <class T>
    static std::string GetName(int) { return std::is_same_v<T, Planar> ? "Planar" : "Quad3D"; }
};
TYPED_TEST_SUITE(SystemTest, Systems, SystemNames);

TYPED_TEST(SystemTest, HoverIsAnEquilibrium) {
    using Sys = TypeParam;
    typename Sys::VecX x = Sys::VecX::Zero();
    x.template head<Sys::NPOS>().setConstant(0.7);  // anywhere: position does not enter the dynamics
    const typename Sys::VecU u = Sys::VecU::Constant(hover_thrust<Sys>());
    expect_close(Sys::template step<double>(params<Sys>(), x, u), x, 1e-12, "next state");
}

TYPED_TEST(SystemTest, JacobianMatchesFiniteDifferences) {
    using Sys = TypeParam;
    std::mt19937 rng(0);
    for (int trial = 0; trial < 20; ++trial) {
        const auto x = random_state<Sys>(rng);
        const auto u = random_thrusts<Sys>(rng);
        typename Sys::MatXX A, Afd;
        typename Sys::MatXU B, Bfd;
        Sys::jacobian(params<Sys>(), x, u, A, B);
        finite_difference_jacobian<Sys>(params<Sys>(), x, u, Afd, Bfd);
        expect_close(A, Afd, 1e-6, "A");
        expect_close(B, Bfd, 1e-6, "B");
    }
}

TYPED_TEST(SystemTest, BoxQpInteriorIsTheNewtonStep) {
    using Sys = TypeParam;
    std::mt19937 rng(1);
    const auto H = random_spd<Sys::NU>(rng);
    std::normal_distribution<double> n(0, 1);
    typename Sys::VecU g;
    for (int i = 0; i < Sys::NU; ++i) g(i) = n(rng);
    const typename Sys::VecU newton = -H.ldlt().solve(g);
    const typename Sys::VecU wide = Sys::VecU::Constant(1e3 * (1 + newton.cwiseAbs().maxCoeff()));
    std::array<bool, Sys::NU> free{};
    const typename Sys::VecU d = Sys::box_qp(H, g, -wide, wide, free);
    expect_close(d, newton, 1e-9, "d");
    for (int i = 0; i < Sys::NU; ++i) EXPECT_TRUE(free[i]) << i;
}

TYPED_TEST(SystemTest, BoxQpSatisfiesKktConditions) {
    using Sys = TypeParam;
    std::mt19937 rng(2);
    std::normal_distribution<double> n(0, 1);
    std::uniform_real_distribution<double> width(0.01, 1.0);
    for (int trial = 0; trial < 500; ++trial) {
        const auto H = random_spd<Sys::NU>(rng);
        typename Sys::VecU g, lo, hi;
        for (int i = 0; i < Sys::NU; ++i) {
            g(i) = 3 * n(rng);
            lo(i) = -width(rng);  // the planner's boxes contain 0 (the current thrust is feasible)
            hi(i) = width(rng);
        }
        SCOPED_TRACE("trial " + std::to_string(trial));
        expect_box_qp_optimal<Sys>(H, g, lo, hi);
    }
}

TYPED_TEST(SystemTest, PlannerKeepsHover) {
    using Sys = TypeParam;
    const int H = 20;
    const auto pl = physics_planner<Sys>(H, 3);
    const typename Sys::VecX x0 = Sys::VecX::Zero();
    const RowsD U = RowsD::Constant(H, Sys::NU, pl.hover);
    const RowsD ref = RowsD::Zero(H, Sys::NX);
    expect_close(pl.plan(x0, U, ref, VecF(0)), U, 1e-9, "plan");
}

// iLQR is a descent method: the line search includes step size 0 (the current plan), so no
// iteration may raise the cost, and from away from the target the first ones must lower it
TYPED_TEST(SystemTest, PlannerCostNeverIncreasesWithinBounds) {
    using Sys = TypeParam;
    const int H = 20;
    std::mt19937 rng(3);
    for (int trial = 0; trial < 5; ++trial) {
        typename Sys::VecX x0 = Sys::VecX::Zero();
        x0.template head<Sys::NPOS>() = random_state<Sys>(rng).template head<Sys::NPOS>();
        const RowsD U0 = RowsD::Constant(H, Sys::NU, hover_thrust<Sys>());
        const RowsD ref = RowsD::Zero(H, Sys::NX);
        double prev = plan_cost(physics_planner<Sys>(H, 0), x0, U0, ref);
        const double warm = prev;
        for (int iters = 1; iters <= 5; ++iters) {
            const auto pl = physics_planner<Sys>(H, iters);
            const RowsD U = pl.plan(x0, U0, ref, VecF(0));
            const double cost = plan_cost(pl, x0, U, ref);
            EXPECT_LE(cost, prev + 1e-12) << "trial " << trial << ", " << iters << " iterations";
            prev = cost;
            for (int k = 0; k < H; ++k)
                for (int i = 0; i < Sys::NU; ++i) {
                    EXPECT_GE(U(k, i), pl.lo(i));
                    EXPECT_LE(U(k, i), pl.hi(i));
                }
        }
        EXPECT_LT(prev, warm - 1e-3) << "trial " << trial << ": no progress";
    }
}

// receding horizon on the physics model, as the benchmark's control loop, from 0.3 m away on
// every axis. With the tracking cost (light velocity and attitude weights, 0.4 s horizon) the
// regulation is lightly damped, a slow swing around the target (period ~8 s), so this checks
// stability, not speed: never farther than the start, and within 15% of it after 10 s
TYPED_TEST(SystemTest, ClosedLoopConverges) {
    using Sys = TypeParam;
    const int H = 20, steps = 500;
    const auto pl = physics_planner<Sys>(H, 2);
    typename Sys::VecX x = Sys::VecX::Zero();
    for (int i = 0; i < Sys::NPOS; ++i) x(i) = i % 2 ? -0.3 : 0.3;
    const double start = x.template head<Sys::NPOS>().norm();
    RowsD U = RowsD::Constant(H, Sys::NU, pl.hover);
    const RowsD ref = RowsD::Zero(H, Sys::NX);
    for (int t = 0; t < steps; ++t) {
        U = pl.plan(x, U, ref, VecF(0));
        x = Sys::template step<double>(params<Sys>(), x, U.row(0).transpose());
        ASSERT_TRUE(x.allFinite()) << "step " << t;
        ASSERT_LT(x.template head<Sys::NPOS>().norm(), start + 0.01) << "step " << t;
        U.topRows(H - 1) = U.bottomRows(H - 1).eval();  // shift the warm start by one step
    }
    EXPECT_LT(x.template head<Sys::NPOS>().norm(), 0.15 * start) << x.transpose();
}

TYPED_TEST(SystemTest, PlannerRejectsWrongShapes) {
    using Sys = TypeParam;
    const auto pl = physics_planner<Sys>(10, 1);
    const typename Sys::VecX x0 = Sys::VecX::Zero();
    EXPECT_THROW(pl.plan(x0, RowsD::Zero(9, Sys::NU), RowsD::Zero(10, Sys::NX), VecF(0)), std::invalid_argument);
    EXPECT_THROW(pl.plan(x0, RowsD::Zero(10, Sys::NU), RowsD::Zero(10, Sys::NX + 1), VecF(0)), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// Systems, one by one

TEST(Planar, AnalyticJacobianMatchesAutoDiff) {
    // the planar Jacobian is derived by hand; the same AutoDiff as Quad3D must agree exactly
    using AD = Eigen::AutoDiffScalar<Eigen::Matrix<double, 8, 1>>;
    std::mt19937 rng(4);
    for (int trial = 0; trial < 20; ++trial) {
        const auto x = random_state<Planar>(rng);
        const auto u = random_thrusts<Planar>(rng);
        Eigen::Matrix<AD, 6, 1> xa;
        Eigen::Matrix<AD, 2, 1> ua;
        for (int i = 0; i < 6; ++i) xa(i) = AD(x(i), 8, i);
        for (int i = 0; i < 2; ++i) ua(i) = AD(u(i), 8, 6 + i);
        const auto y = Planar::step<AD>(PLANAR, xa, ua);
        Planar::MatXX A;
        Planar::MatXU B;
        Planar::jacobian(PLANAR, x, u, A, B);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) EXPECT_NEAR(A(i, j), y(i).derivatives()(j), 1e-12);
            for (int j = 0; j < 2; ++j) EXPECT_NEAR(B(i, j), y(i).derivatives()(6 + j), 1e-12);
        }
    }
}

TEST(Planar, BoxQpCornerCase) {
    // unconstrained optimum (1, 1) outside the box [-0.1, 0.1]^2 along both axes: the corner
    Planar::MatUU H = Planar::MatUU::Identity();
    const Planar::VecU g(-1, -1), lo(-0.1, -0.1), hi(0.1, 0.1);
    std::array<bool, 2> free{};
    const Planar::VecU d = Planar::box_qp(H, g, lo, hi, free);
    EXPECT_DOUBLE_EQ(d(0), 0.1);
    EXPECT_DOUBLE_EQ(d(1), 0.1);
    EXPECT_FALSE(free[0]);
    EXPECT_FALSE(free[1]);
}

TEST(Planar, DifferentialThrustRolls) {
    // more thrust on the right rotor: positive roll acceleration, and no vertical change at hover total
    const double h = hover_thrust<Planar>();
    const auto y = Planar::step<double>(PLANAR, Planar::VecX::Zero(), Planar::VecU(h - 0.01, h + 0.01));
    EXPECT_GT(y(5), 0);
    EXPECT_NEAR(y(3), 0, 1e-12);
}

TEST(Quad3D, RotorMixing) {
    // rotors 0, 1 vs 2, 3 roll (p); 1, 2 vs 0, 3 pitch (q); 1, 3 vs 0, 2 yaw (r)
    const double h = hover_thrust<Quad3D>(), e = 0.005;
    auto rates = [&](const Quad3D::VecU& u) {
        return Quad3D::step<double>(QUAD3D, Quad3D::VecX::Zero(), u).tail<3>().eval();
    };
    const Eigen::Vector3d roll = rates(Quad3D::VecU(h + e, h + e, h - e, h - e));
    const Eigen::Vector3d pitch = rates(Quad3D::VecU(h - e, h + e, h + e, h - e));
    const Eigen::Vector3d yaw = rates(Quad3D::VecU(h - e, h + e, h - e, h + e));
    EXPECT_GT(roll(0), 0);
    EXPECT_NEAR(roll(1), 0, 1e-12);
    EXPECT_NEAR(roll(2), 0, 1e-12);
    EXPECT_GT(pitch(1), 0);
    EXPECT_NEAR(pitch(0), 0, 1e-12);
    EXPECT_NEAR(pitch(2), 0, 1e-12);
    EXPECT_GT(yaw(2), 0);
    EXPECT_NEAR(yaw(0), 0, 1e-12);
    EXPECT_NEAR(yaw(1), 0, 1e-12);
}

TEST(Quad3D, BoxQpAllAtBounds) {
    // gradient pushing every variable out of the box on alternating sides
    const Quad3D::MatUU H = Quad3D::MatUU::Identity();
    const Quad3D::VecU g(-5, 5, -5, 5), lo = Quad3D::VecU::Constant(-0.2), hi = Quad3D::VecU::Constant(0.3);
    std::array<bool, 4> free{};
    const Quad3D::VecU d = Quad3D::box_qp(H, g, lo, hi, free);
    expect_close(d, Quad3D::VecU(0.3, -0.2, 0.3, -0.2), 1e-12, "d");
    for (bool f : free) EXPECT_FALSE(f);
}

// ---------------------------------------------------------------------------------------------
// The learned model

MatF random_matrix(int rows, int cols, std::mt19937& rng) {
    std::normal_distribution<float> n(0, 1);
    MatF M(rows, cols);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) M(i, j) = n(rng) / std::sqrt(static_cast<float>(cols));
    return M;
}

VecF random_vector(int n, std::mt19937& rng, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> u(lo, hi);
    VecF v(n);
    for (int i = 0; i < n; ++i) v(i) = u(rng);
    return v;
}

MLP random_mlp(const std::vector<int>& sizes, std::mt19937& rng) {
    MLP m;
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        m.W.push_back(random_matrix(sizes[i + 1], sizes[i], rng));
        m.b.push_back(random_vector(sizes[i + 1], rng));
    }
    return m;
}

TEST(MLP, HandComputedForwardPass) {
    MLP m;
    MatF W0(2, 2), W1(1, 2);
    W0 << 1, 0, 0, 2;
    W1 << 1, -1;
    m.W = {W0, W1};
    m.b = {VecF::Constant(2, 0.5f), VecF::Constant(1, 0.25f)};
    const VecF y = m(Eigen::Vector2f(0.3f, -0.1f));
    ASSERT_EQ(y.size(), 1);
    EXPECT_NEAR(y(0), std::tanh(0.8f) - std::tanh(0.3f) + 0.25f, 1e-6f);
}

TEST(MLP, EmptyThrows) { EXPECT_THROW(MLP{}(VecF::Zero(2)), std::runtime_error); }

// A planar network model with a 3-dimensional context
Dynamics<Planar> random_model(std::mt19937& rng, bool physics_prior, int context_dim = 3) {
    Dynamics<Planar> d;
    d.phys = PLANAR;
    d.has_net = true;
    d.physics_prior = physics_prior;
    d.context_dim = context_dim;
    const int nin = Dynamics<Planar>::NIN + context_dim;
    d.net = random_mlp({nin, 16, 16, Planar::NX}, rng);
    d.in_mean = random_vector(nin, rng);
    d.in_std = random_vector(nin, rng, 0.5f, 1.5f);
    d.res_mean = random_vector(Planar::NX, rng).cast<double>() * 0.01;
    d.res_std = random_vector(Planar::NX, rng, 0.5f, 1.5f).cast<double>() * 0.01;
    return d;
}

TEST(Dynamics, WithoutNetworkIsThePhysicsStep) {
    Dynamics<Planar> d;
    d.phys = PLANAR;
    std::mt19937 rng(5);
    const auto x = random_state<Planar>(rng);
    const auto u = random_thrusts<Planar>(rng);
    expect_close(d.predict(x, u, VecF(0)), Planar::step<double>(PLANAR, x, u), 0, "next state");
}

TEST(Dynamics, FoldedContextMatchesTheFullNetwork) {
    // the planner folds the context into the first layer's bias; it must equal evaluating the
    // network on the whole input [non-position state, thrusts, context]
    std::mt19937 rng(6);
    for (bool prior : {true, false}) {
        const auto d = random_model(rng, prior);
        for (int trial = 0; trial < 10; ++trial) {
            const auto x = random_state<Planar>(rng);
            const auto u = random_thrusts<Planar>(rng);
            const VecF ctx = random_vector(d.context_dim, rng, -1, 1);
            VecF in(Dynamics<Planar>::NIN + d.context_dim);
            in << x.tail<4>().cast<float>(), u.cast<float>(), ctx;
            const Planar::VecX delta =
                d.net((in - d.in_mean).cwiseQuotient(d.in_std)).cast<double>().cwiseProduct(d.res_std) + d.res_mean;
            const Planar::VecX expected = (prior ? Planar::step<double>(PLANAR, x, u) : x) + delta;
            expect_close(d.predict(x, u, ctx), expected, 1e-6, prior ? "physics prior" : "delta model");
        }
    }
}

TEST(Dynamics, ContextFeaturesLayout) {
    // identity encoder: the context is the normalised feature vector itself, per step
    // [non-position state, thrusts, change of state]; with residual_history and a history that
    // follows the physics exactly, the change-of-state part is the physics residual: zero
    std::mt19937 rng(7);
    constexpr int K = 3, NS = Dynamics<Planar>::NS, NF = 2 * NS + Planar::NU;
    Dynamics<Planar> d = random_model(rng, true, NF * K);
    d.history_len = K;
    d.residual_history = true;
    d.encoder.W = {MatF::Identity(NF * K, NF * K)};
    d.encoder.b = {VecF::Zero(NF * K)};
    d.hist_mean = random_vector(NF, rng);
    d.hist_std = random_vector(NF, rng, 0.5f, 1.5f);
    RowsD hs(K + 1, Planar::NX), ha(K, Planar::NU);
    Planar::VecX x = random_state<Planar>(rng);
    hs.row(0) = x.transpose();
    for (int k = 0; k < K; ++k) {
        const auto u = random_thrusts<Planar>(rng);
        ha.row(k) = u.transpose();
        x = Planar::step<double>(PLANAR, x, u);
        hs.row(k + 1) = x.transpose();
    }
    const VecF ctx = d.context(hs, ha);
    ASSERT_EQ(ctx.size(), NF * K);
    for (int k = 0; k < K; ++k) {
        VecF raw(NF);
        raw << hs.row(k).tail(NS).transpose().cast<float>(), ha.row(k).transpose().cast<float>(), VecF::Zero(NS);
        const VecF expected = (raw - d.hist_mean).cwiseQuotient(d.hist_std);
        expect_close(ctx.segment(NF * k, NF), expected, 1e-5, "features");
    }
}

TEST(Dynamics, ShapeChecks) {
    std::mt19937 rng(8);
    auto d = random_model(rng, true);
    EXPECT_THROW(d.fold(VecF::Zero(d.context_dim + 1)), std::invalid_argument);
    d.history_len = 3;
    EXPECT_THROW(d.context(RowsD::Zero(3, Planar::NX), RowsD::Zero(3, Planar::NU)), std::invalid_argument);
    EXPECT_THROW(d.context(RowsD::Zero(4, Planar::NX + 1), RowsD::Zero(3, Planar::NU)), std::invalid_argument);
}

}  // namespace
