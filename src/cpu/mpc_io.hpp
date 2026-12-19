// Shared ROS I/O for both CPU algorithms. No distance computation or pruning here.
#pragma once

#include <cmath>
#include <vector>
#include <pybind11/numpy.h>

namespace mpc_io {
namespace py = pybind11;

// One contiguous endpoint batch per detection. Validate every closing edge and
// normalize winding without changing the order of the detected polygons.
template<class T, int Flags, class Add>
void for_each_polygon(const py::array_t<T, Flags>& starts, const py::array_t<T, Flags>& ends, Add add) {
    if (starts.ndim() != 3 || starts.shape(0) < 1 || starts.shape(1) < 3 || starts.shape(2) != 2 ||
        ends.ndim() != 3 || starts.shape(0) != ends.shape(0) || starts.shape(1) != ends.shape(1) ||
        ends.shape(2) != 2 || !(starts.flags() & py::array::c_style) || !(ends.flags() & py::array::c_style))
        throw py::value_error("Expected matching contiguous (K,E,2) endpoint arrays, K > 0, E >= 3");
    const py::ssize_t n = starts.shape(1);
    std::vector<T> reversed(2*n);
    for (py::ssize_t k = 0; k < starts.shape(0); ++k) {
        const T* a = starts.data(k);
        const T* b = ends.data(k);
        double xy = 0., yx = 0.;
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto j = i+1 == n ? 0 : i+1;
            if (!std::isfinite(a[2*i]) || !std::isfinite(a[2*i+1]) ||
                !std::isfinite(b[2*i]) || !std::isfinite(b[2*i+1]))
                throw py::value_error("Expected finite obstacle vertices");
            if (b[2*i] != a[2*j] || b[2*i+1] != a[2*j+1])
                throw py::value_error("CPU distances require closed, ordered obstacle edges");
            // Translate before taking the signed area of a thin laser cap.
            xy += (double(a[2*i])-a[0]) * (double(a[2*j+1])-a[1]);
            yx += (double(a[2*i+1])-a[1]) * (double(a[2*j])-a[0]);
        }
        if (xy < yx) {
            for (py::ssize_t i = 0; i < n; ++i) {
                reversed[2*i] = a[2*(n-1-i)];
                reversed[2*i+1] = a[2*(n-1-i)+1];
            }
            a = reversed.data();
        }
        add(a, static_cast<size_t>(n));
    }
}

using Poses = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Both algorithms query in model precision. As in the standalone reference,
// Muli packs the original FP64 nominal and PSDF packs the evaluated pose.
template<class T, bool KeepNominal, class Evaluate>
py::array_t<double> query_params(const Poses& poses, Evaluate evaluate) {
    if (poses.ndim() != 2 || poses.shape(1) != 3)
        throw py::value_error("Expected (B,3) poses");
    py::array_t<double> params({poses.shape(0), py::ssize_t(7)});
    const double* in = poses.data();
    double* out = params.mutable_data();
    for (py::ssize_t i = 0; i < poses.shape(0); ++i, in += 3, out += 7) {
        T q[3];
        for (int j = 0; j < 3; ++j) {
            q[j] = static_cast<T>(in[j]);
            if (!std::isfinite(q[j])) throw py::value_error("pose values must be finite in model precision");
            out[j] = KeepNominal ? in[j] : double(q[j]);
        }
        T result[4];
        evaluate(q[0], q[1], q[2], result);
        for (int j = 0; j < 4; ++j) {
            if (!std::isfinite(result[j])) throw py::value_error("model phi and gradient outputs must be finite");
            out[3+j] = result[j];
        }
    }
    return params;
}
}  // namespace mpc_io
