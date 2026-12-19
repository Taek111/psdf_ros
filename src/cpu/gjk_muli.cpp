// One pybind11 call evaluates all poses against a fixed scene of convex polygons.
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "mpc_io.hpp"
#include "muli/collision.h"
#include "muli/polygon_shape.h"

namespace py = pybind11;
using namespace muli;
using Scalar = decltype(Vec2::x);
using Array = py::array_t<Scalar, py::array::c_style>;
using Poly = std::unique_ptr<Polygon>;

namespace {
Poly polygon(const Scalar* data, py::ssize_t count) {
    if (count < 3 || count > std::numeric_limits<int32>::max())
        throw py::value_error("A polygon needs at least three vertices");
    std::vector<Vec2> v;
    v.reserve(count);
    for (py::ssize_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[2*i]) || !std::isfinite(data[2*i+1]))
            throw py::value_error("Non-finite vertex");
        v.emplace_back(data[2*i], data[2*i+1]);
    }
    // Both the robot and the obstacles must be strictly convex and CCW.
    for (py::ssize_t i = 0; i < count; ++i) {
        const Vec2 a = v[i], b = v[(i+1)%count], c = v[(i+2)%count];
        if (!(Cross(b-a, c-b) > 0))
            throw py::value_error("Expected strictly convex CCW vertices");
    }
    // Keep the pose origin, including non-centred footprints. No rounding radius.
    return std::make_unique<Polygon>(v.data(), int32(count), false, Scalar(0));
}

Poly polygon(const Array& vertices) {
    if (vertices.ndim() != 2 || vertices.shape(1) != 2)
        throw py::value_error("Expected (V,2) polygon vertices");
    return polygon(vertices.data(), vertices.shape(0));
}

struct Hit {
    Scalar distance;
    Vec2 normal;  // outward derivative with respect to robot translation
    Vec2 witness; // world coordinates of a point on the robot
};

Hit separated(GJKResult& gjk) {
    auto& simplex = gjk.simplex;
    Vec2 robot, obstacle;
    simplex.GetWitnessPoint(&robot, &obstacle);
    Vec2 closest = simplex.GetClosestPoint();
    Vec2 n = closest / gjk.distance;
    if (simplex.count == 2) {
        // Avoid normalizing a tiny residual between near-contact witnesses.
        Vec2 edge = simplex.vertices[1].point - simplex.vertices[0].point;
        n = Normalize(Cross(edge, Scalar(1)));
        if (Dot(n, closest) < 0) n = -n;
    }
    return {gjk.distance, n, robot};
}

Hit penetrating(const Polygon& a, const Transform& pose, const Polygon& b,
                const Simplex& simplex) {
    const Transform world(identity);
    EPAResult epa;
    if (simplex.count == 3) {
        EPA(&a, pose, &b, world, simplex, &epa);
    } else {
        // Muli's polygon dispatcher expands point/segment seeds before EPA.
        ContactManifold contacts{};
        if (!Collide(&a, pose, &b, world, &contacts))
            throw std::runtime_error("Muli could not expand a contact simplex");
        epa.penetrationDepth = contacts.penetrationDepth;
        epa.contactNormal = contacts.featureFlipped ? -contacts.contactNormal : contacts.contactNormal;
    }

    // EPA returns the normal from A to B, but does not return a witness.
    // The incident vertex and its projection on the reference edge have
    // identical tangential coordinates. At a face tie, clip to the actual edge.
    const Vec2 n = -epa.contactNormal;
    const Edge ra = a.GetFeaturedEdge(pose, -n);
    const Edge ob = b.GetFeaturedEdge(world, n);
    Vec2 p;
    // Use sine, since cosines of nearly parallel normals can both round to 1.
    if (Abs(Cross(ra.normal, n)) <= Abs(Cross(ob.normal, n))) {
        Vec2 q = Dot(ob.p1.p - ob.p2.p, n) > 0 ? ob.p1.p : ob.p2.p;
        Vec2 edge = ra.p2.p - ra.p1.p;
        Scalar t = std::clamp(Dot(q - ra.p1.p, edge) / Dot(edge, edge), Scalar(0), Scalar(1));
        p = ra.p1.p + edge * t;
    } else {
        p = Dot(ra.p1.p - ra.p2.p, n) < 0 ? ra.p1.p : ra.p2.p;
    }
    return {-epa.penetrationDepth, n, p};
}

class Scene {
    Poly robot;
    Vec2 pivot;
    Poly shifted;
    std::vector<Poly> obstacles;

    explicit Scene(const Array& vertices) : robot(polygon(vertices)), pivot(robot->GetVertex(0)) {
        // Muli seeds GJK from the transform positions. At a zero origin the
        // first support can be interior, so cache the same shape re-anchored
        // at a nonzero vertex. Only the transformed pivot depends on yaw.
        if (pivot == Vec2::zero) pivot = robot->GetVertex(1);
        shifted = std::make_unique<Polygon>(*robot, Transform(-pivot));
    }

    Vec2 query_pose(Scalar x, Scalar y, Scalar yaw, Scalar* result) const {
        const Transform world(identity);
        const Vec2 origin{x, y};
        Transform pose(origin, yaw);
        const Polygon* shape = robot.get();
        if (origin == Vec2::zero) {
            shape = shifted.get();
            pose.position = Mul(pose.rotation, pivot);
        }
        Hit best{std::numeric_limits<Scalar>::infinity(), {}, {}};
        for (const auto& b : obstacles) {
            GJKResult gjk;
            bool contact = GJK(shape, pose, b.get(), world, &gjk);
            if (!std::isfinite(gjk.distance))
                throw std::runtime_error("Non-finite GJK distance");
            if (!contact && gjk.distance >= best.distance) continue;
            Hit h = contact ? penetrating(*shape, pose, *b, gjk.simplex) : separated(gjk);
            if (!std::isfinite(h.distance))
                throw std::runtime_error("Non-finite EPA distance");
            if (h.distance < best.distance) best = h;
        }
        result[0] = best.distance;
        result[1] = best.normal.x;
        result[2] = best.normal.y;
        result[3] = Cross(best.witness - origin, best.normal);
        if (!std::isfinite(result[3]) || !(best.normal.Length2() > 0))
            throw std::runtime_error("Invalid Muli witness or normal");
        return best.witness;
    }

public:
    Scene(const Array& vertices, const Array& obs) : Scene(vertices) {
        if (obs.ndim() != 3 || obs.shape(2) != 2 || obs.shape(0) == 0)
            throw py::value_error("Expected (M,E,2) obstacles, M > 0");
        obstacles.reserve(obs.shape(0));
        for (py::ssize_t i = 0; i < obs.shape(0); ++i)
            obstacles.push_back(polygon(obs.data(i), obs.shape(1)));
    }

    // Preserve obstacle order (including exact ties) for mixed polygon sizes.
    Scene(const Array& vertices, const py::list& obs) : Scene(vertices) {
        if (obs.empty()) throw py::value_error("Expected at least one obstacle");
        obstacles.reserve(obs.size());
        for (auto item : obs) {
            if (!Array::check_(item)) throw py::type_error("Expected contiguous polygon arrays of matching precision");
            obstacles.push_back(polygon(py::reinterpret_borrow<Array>(item)));
        }
    }

    static Scene from_edges(const Array& vertices, const Array& starts, const Array& ends) {
        Scene scene(vertices);
        if (starts.ndim() != 3 || !starts.shape(0))
            throw py::value_error("Expected nonempty (K,E,2) obstacle edges");
        scene.obstacles.reserve(starts.shape(0));
        mpc_io::for_each_polygon(starts, ends, [&](const Scalar* data, size_t count) {
            scene.obstacles.push_back(polygon(data, count));
        });
        return scene;
    }

    py::array_t<double> query_params(const mpc_io::Poses& poses) const {
        return mpc_io::query_params<Scalar, true>(poses, [this](Scalar x, Scalar y, Scalar yaw, Scalar* out) {
            query_pose(x, y, yaw, out);
        });
    }

    py::tuple query(const Array& poses, bool return_witness) const {
        if (poses.ndim() != 2 || poses.shape(1) != 3)
            throw py::value_error("Expected (B,3) poses");
        const auto q = poses.unchecked<2>();
        Array distances(q.shape(0)), gradients({q.shape(0), py::ssize_t(3)});
        std::optional<Array> witnesses;
        if (return_witness)
            witnesses.emplace(py::array::ShapeContainer{q.shape(0), py::ssize_t(2)});
        auto d = distances.mutable_unchecked<1>();
        auto g = gradients.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < q.shape(0); ++i) {
            if (!std::isfinite(q(i,0)) || !std::isfinite(q(i,1)) || !std::isfinite(q(i,2)))
                throw py::value_error("Non-finite pose");
            Scalar result[4];
            const Vec2 witness = query_pose(q(i,0), q(i,1), q(i,2), result);
            d(i) = result[0];
            g(i,0) = result[1];
            g(i,1) = result[2];
            g(i,2) = result[3];
            if (witnesses) {
                auto* p = witnesses->mutable_data(i);
                p[0] = witness.x;
                p[1] = witness.y;
            }
        }
        if (witnesses) return py::make_tuple(distances, gradients, *witnesses);
        return py::make_tuple(distances, gradients);
    }
};
}  // namespace

PYBIND11_MODULE(MODULE_NAME, m) {
    m.attr("commit") = MULI_COMMIT;
    m.attr("scalar_bytes") = sizeof(Scalar);
    py::class_<Scene>(m, "Scene", py::module_local())
        .def(py::init<const Array&, const Array&>(), py::arg("robot").noconvert(),
             py::arg("obstacles").noconvert())
        .def(py::init<const Array&, const py::list&>(), py::arg("robot").noconvert(),
             py::arg("obstacles").noconvert())
        .def_static("from_edges", &Scene::from_edges, py::arg("robot").noconvert(),
                    py::arg("starts").noconvert(), py::arg("ends").noconvert())
        .def("query_params", &Scene::query_params, py::arg("poses"))
        .def("query", &Scene::query, py::arg("poses").noconvert(), py::arg("return_witness") = false);
}
