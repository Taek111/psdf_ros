// Single-threaded polygonal signed distance and analytic pose gradient.
// Equation numbers refer to Section II of the PSDF manuscript.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <vector>
#include "mpc_io.hpp"

namespace py = pybind11;
namespace {

template<class T> using Array = py::array_t<T, py::array::c_style>;
template<class T> constexpr T inf = std::numeric_limits<T>::infinity();

template<class T> struct Vec {
    T x, y;
    Vec operator-(Vec b) const { return {x-b.x, y-b.y}; }
    Vec operator+(Vec b) const { return {x+b.x, y+b.y}; }
    Vec operator*(T s) const { return {x*s, y*s}; }
    bool operator==(const Vec&) const = default;
};
template<class T> T dot(Vec<T> a, Vec<T> b) { return a.x*b.x + a.y*b.y; }
template<class T> T cross(Vec<T> a, Vec<T> b) { return a.x*b.y - a.y*b.x; }

template<class T> struct Edge {
    Vec<T> a, n;  // Robot inward or obstacle outward unit normal.
    T length;
};
template<class T> using Polygon = std::vector<Edge<T>>;

template<class T>
Polygon<T> polygon(const T* data, size_t size, bool robot) {
    if (size < 3) throw py::value_error("Expected at least three vertices per polygon");
    Polygon<T> result;
    result.reserve(size);
    for (size_t i=0; i<size; ++i) {
        const T* p = data + 2*i;
        const T* q = data + 2*((i+1)%size);
        Vec<T> e{q[0]-p[0], q[1]-p[1]};
        T len = std::hypot(e.x, e.y);
        if (!(len > 0 && std::isfinite(len)))
            throw py::value_error("Expected finite vertices and positive-length edges");
        T divisor = robot ? len : -len;
        result.push_back({{p[0],p[1]}, {-e.y/divisor,e.x/divisor}, len});
    }
    // The oriented SAT reduction requires a convex CCW boundary, including
    // the closing edge. Check its supporting half-planes once at scene setup.
    bool area = false;
    for (size_t i=0; i<size; ++i) {
        Vec<T> e = result[(i+1)%size].a - result[i].a;
        for (auto& v : result) {
            Vec<T> u = v.a - result[i].a;
            double z = double(e.x)*u.y - double(e.y)*u.x;
            if (z < 0) throw py::value_error("Expected a convex CCW polygon");
            area |= z > 0;
        }
    }
    if (!area) throw py::value_error("Degenerate polygon");
    return result;
}

template<class T> struct Interval {
    T lo = inf<T>, hi = -inf<T>;
    void include(T a) { lo = std::min(lo,a); hi = std::max(hi,a); }
    T midpoint() const { return T(.5)*lo + T(.5)*hi; }
};

template<class T> struct Gradient {
    Vec<T> xy{};
    T yaw{};
    void add(Gradient g) { xy = xy + g.xy; yaw += g.yaw; }
    Gradient mean(size_t count) const {
        T w = T(1)/T(count);
        return {xy*w, yaw*w};
    }
};

// Eqs. (7)-(11). Each vertex pair contributes its endpoint distance once.
// Only strictly interior projections need a second candidate. For a continuum
// of closest points, average the two extreme moments, as in PSDFTorch.
template<class T> struct Nearest {
    T sq = inf<T>;
    Vec<T> sum{};
    Interval<T> moment;
    size_t count = 0;

    void offer(T d2, Vec<T> residual, Vec<T> witness) {
        T yaw = cross(witness, residual);
        if (d2 < sq) {
            sq = d2;
            sum = residual;
            moment = {yaw,yaw};
            count = 1;
        } else if (d2 == sq) {
            sum = sum + residual;
            moment.include(yaw);
            ++count;
        }
    }
    void interior(const Edge<T>& edge, Vec<T> delta, T height, Vec<T> vertex) {
        T d2 = height*height;
        if (d2 <= sq) {
            T t = cross(edge.n, delta);
            if (t > 0 && t < edge.length) offer(d2, edge.n*height, vertex);
        }
    }
    Gradient<T> gradient(T d) const {
        return {sum*(T(1)/T(count)/d), moment.midpoint()/d};
    }
};

// A generating edge contributes its two endpoints even when roundoff
// makes their projections differ. Otherwise take the opposite support face.
template<class T>
Interval<T> support(const Polygon<T>& poly, std::span<const T> gaps, T best,
                    Vec<T> n, bool robot) {
    Interval<T> face;
    for (size_t i=0; i<poly.size(); ++i) {
        if (gaps[i] == best && poly[i].n == n) {
            face.include(cross(poly[i].a,n));
            face.include(cross(poly[(i+1)%poly.size()].a,n));
        }
    }
    if (face.lo <= face.hi) return face;
    T low = inf<T>;
    for (auto& edge : poly) {
        T value = robot ? dot(edge.a,n) : -dot(edge.a,n);
        if (value < low) { low = value; face = {}; }
        if (value == low) face.include(cross(edge.a,n));
    }
    return face;
}

template<class T>
Gradient<T> contact(const Polygon<T>& r, const Polygon<T>& o, std::span<const T> gaps, T best) {
    auto normal = [&](size_t i) { return i<r.size() ? r[i].n : o[i-r.size()].n; };
    Gradient<T> sum;
    size_t count = 0;
    for (size_t i=0; i<gaps.size(); ++i) {
        if (gaps[i] != best) continue;
        Vec<T> n = normal(i);
        // Each distinct active oriented normal has one vote.
        bool duplicate = false;
        for (size_t j=0; j<i; ++j)
            if (gaps[j] == best && normal(j) == n) { duplicate = true; break; }
        if (duplicate) continue;
        auto a = support(r,gaps.first(r.size()),best,n,true);
        auto b = support(o,gaps.subspan(r.size()),best,n,false);
        Interval<T> common{std::max(a.lo,b.lo), std::min(a.hi,b.hi)};
        sum.add({n,common.midpoint()});
        ++count;
    }
    return sum.mean(count);
}

// Eqs. (12)-(15). On a convex CCW polygon the generating edge is already
// a support face. The signed SAT gap along its oriented normal is the min
// of (robot_vertex - obstacle_vertex) dot n over the opposite polygon.
// The two sets of edges generate all outward normals of O + (-R).
template<class T>
T evaluate(const Polygon<T>& robot, const Polygon<T>& obstacle, T* gaps, Nearest<T>& nearest) {
    std::fill_n(gaps,robot.size(),inf<T>);
    T best = -inf<T>;
    for (size_t j=0; j<obstacle.size(); ++j) {
        const auto& o = obstacle[j];
        T gap = inf<T>;
        for (size_t i=0; i<robot.size(); ++i) {
            const auto& r = robot[i];
            Vec<T> delta = r.a - o.a;
            T hr = dot(delta,r.n), ho = dot(delta,o.n);
            gaps[i] = std::min(gaps[i],hr);
            gap = std::min(gap,ho);
            T sq = dot(delta,delta);
            if (sq <= nearest.sq) nearest.offer(sq,delta,r.a);
            nearest.interior(r,delta,hr,o.a);
            nearest.interior(o,delta,ho,r.a);
        }
        gaps[robot.size()+j] = gap;
        best = std::max(best,gap);
    }
    return std::max(best,*std::max_element(gaps,gaps+robot.size()));
}

template<class T> class Scene {
    Polygon<T> robot;
    std::vector<Polygon<T>> obstacles;
    size_t max_edges = 0;

    explicit Scene(const Array<T>& vertices) {
        if (vertices.ndim()!=2 || vertices.shape(1)!=2)
            throw py::value_error("Expected robot (V,2)");
        robot = polygon(vertices.data(), vertices.shape(0), true);
    }

    void add_obstacle(const T* data, size_t size) {
        obstacles.push_back(polygon(data, size, false));
        max_edges = std::max(max_edges, size);
    }

    // Per-call storage stays independent of B and M and is reused for every pose.
    struct Scratch {
        Polygon<T> local;
        std::vector<T> gaps;
        explicit Scratch(const Scene& scene)
            : local(scene.max_edges), gaps(scene.robot.size()+scene.max_edges) {}
    };

    void query_pose(T x, T y, T yaw, T* result, Scratch& scratch) const {
        auto& local = scratch.local;
        auto& gaps = scratch.gaps;
        Vec<T> origin{x,y};
        T c = std::cos(yaw), s = std::sin(yaw);
        auto rotate = [=](Vec<T> p) -> Vec<T> { return {c*p.x+s*p.y,c*p.y-s*p.x}; };
        T minimum = inf<T>;
        Gradient<T> sum;
        size_t count = 0;
        for (const auto& obstacle : obstacles) {
            local.resize(obstacle.size());
            for (size_t j=0; j<obstacle.size(); ++j) {
                const auto& e = obstacle[j];
                local[j] = {rotate(e.a-origin),rotate(e.n),e.length};
            }
            Nearest<T> nearest;
            T gap = evaluate(robot,local,gaps.data(),nearest);
            T value = gap > 0 ? std::sqrt(nearest.sq) : gap;
            if (value > minimum) continue;
            if (value < minimum) { minimum = value; sum = {}; count = 0; }
            sum.add(gap > 0 && value > 0 ? nearest.gradient(value)
                                         : contact<T>(robot,local,{gaps.data(),robot.size()+local.size()},gap));
            ++count;
        }
        // Eqs. (4), (16). Only the translation derivative rotates to world coordinates.
        auto mean = sum.mean(count);
        result[0] = minimum;
        result[1] = c*mean.xy.x - s*mean.xy.y;
        result[2] = s*mean.xy.x + c*mean.xy.y;
        result[3] = mean.yaw;
    }
public:
    Scene(const Array<T>& vertices, const Array<T>& obs) : Scene(vertices) {
        if (obs.ndim()!=3 || obs.shape(2)!=2 || obs.shape(0)==0)
            throw py::value_error("Expected nonempty obstacles (M,E,2)");
        obstacles.reserve(obs.shape(0));
        for (py::ssize_t i=0; i<obs.shape(0); ++i)
            add_obstacle(obs.data(i), obs.shape(1));
    }

    // Keep all polygon sizes in one reduction so ties across sizes are averaged.
    Scene(const Array<T>& vertices, const py::list& obs) : Scene(vertices) {
        if (obs.empty()) throw py::value_error("Expected a nonempty polygon list");
        obstacles.reserve(obs.size());
        for (auto item : obs) {
            if (!Array<T>::check_(item))
                throw py::type_error("Expected contiguous vertices in the scene precision");
            const auto points = py::reinterpret_borrow<Array<T>>(item);
            if (points.ndim()!=2 || points.shape(1)!=2)
                throw py::value_error("Expected obstacle vertices (E,2)");
            add_obstacle(points.data(), points.shape(0));
        }
    }

    static Scene from_edges(const Array<T>& vertices, const Array<T>& starts, const Array<T>& ends) {
        Scene scene(vertices);
        if (starts.ndim()!=3 || !starts.shape(0))
            throw py::value_error("Expected nonempty (K,E,2) obstacle edges");
        scene.obstacles.reserve(starts.shape(0));
        mpc_io::for_each_polygon(starts, ends, [&](const T* data, size_t edges) {
            scene.add_obstacle(data, edges);
        });
        return scene;
    }

    py::array_t<double> query_params(const mpc_io::Poses& poses) const {
        Scratch scratch(*this);
        return mpc_io::query_params<T, false>(poses, [&](T x, T y, T yaw, T* result) {
            query_pose(x, y, yaw, result, scratch);
        });
    }

    py::tuple query(const Array<T>& poses) const {
        if (poses.ndim()!=2 || poses.shape(1)!=3) throw py::value_error("Expected poses (B,3)");
        auto q = poses.template unchecked<2>();
        Array<T> distances(q.shape(0)), gradients({q.shape(0),py::ssize_t(3)});
        auto d = distances.template mutable_unchecked<1>();
        auto g = gradients.template mutable_unchecked<2>();
        Scratch scratch(*this);
        for (py::ssize_t k=0; k<q.shape(0); ++k) {
            if (!std::isfinite(q(k,0)) || !std::isfinite(q(k,1)) || !std::isfinite(q(k,2)))
                throw py::value_error("Expected finite poses");
            T result[4];
            query_pose(q(k,0), q(k,1), q(k,2), result, scratch);
            d(k) = result[0];
            g(k,0) = result[1];
            g(k,1) = result[2];
            g(k,2) = result[3];
        }
        return py::make_tuple(distances,gradients);
    }
};

template<class T> void bind(py::module_& m, const char* name) {
    py::class_<Scene<T>>(m,name)
        .def(py::init<const Array<T>&,const Array<T>&>(),
             py::arg("robot").noconvert(),py::arg("obstacles").noconvert())
        .def(py::init<const Array<T>&,const py::list&>(),
             py::arg("robot").noconvert(),py::arg("obstacles").noconvert())
        .def_static("from_edges",&Scene<T>::from_edges,py::arg("robot").noconvert(),
                    py::arg("starts").noconvert(),py::arg("ends").noconvert())
        .def("query_params",&Scene<T>::query_params,py::arg("poses"))
        .def("query",&Scene<T>::query,py::arg("poses").noconvert());
}
}  // namespace

PYBIND11_MODULE(_psdf_cpu,m) {
    bind<float>(m,"Scene32");
    bind<double>(m,"Scene64");
}
