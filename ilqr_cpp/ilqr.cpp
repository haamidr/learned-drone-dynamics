// Python bindings (pybind11) of the iLQR planner in ilqr.hpp, as the module ilqr_cpp._ilqr.

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ilqr.hpp"

namespace py = pybind11;

// physics constants from a dict with the keys of src.model.PHYSICS / PHYSICS_3D
template <class Sys>
typename Sys::Params params_from_dict(const py::dict& d);

template <>
Planar::Params params_from_dict<Planar>(const py::dict& d) {
    auto get = [&](const char* k) { return d[k].cast<double>(); };
    return Planar::Params{get("mass"), get("inertia"), get("arm"), get("dt"), get("g")};
}

template <>
Quad3D::Params params_from_dict<Quad3D>(const py::dict& d) {
    auto get = [&](const char* k) { return d[k].cast<double>(); };
    return Quad3D::Params{get("mass"), get("ixx"), get("iyy"), get("izz"), get("arm"), get("gamma"), get("dt"), get("g")};
}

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
    m.def(("physics" + fn).c_str(), &params_from_dict<Sys>, "Physics constants from a dict (src.model.PHYSICS / PHYSICS_3D keys)");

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
