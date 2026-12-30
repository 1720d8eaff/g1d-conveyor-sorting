// Thin C ABI around installed OMPL; collision geometry remains in Python.
// https://ompl.kavrakilab.org/geometricPlanningSE3.html
// https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRTConnect.html
#include <ompl/base/MotionValidator.h>
#include <ompl/base/ScopedState.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ob = ompl::base;
namespace og = ompl::geometric;
using Clock = std::chrono::steady_clock;
using ValidityCallback = int (*)(const double *, std::size_t, void *);

extern "C" {
struct ConveyorOmplResult {
    int status;  // 0 exact, 1 no_solution, 2 error
    std::size_t state_count;
    double *path;
    double elapsed_s;
    std::size_t validity_checks;
    int timed_out;
    char message[512];
};
}

namespace {
struct DeadlineExpired {};

struct Context {
    std::size_t dimension;
    ValidityCallback callback;
    void *user;
    Clock::time_point deadline;
    std::size_t checks = 0;

    void checkTime() const {
        if (Clock::now() >= deadline) throw DeadlineExpired{};
    }
    bool valid(const ob::State *state) {
        checkTime();
        ++checks;
        const auto *values = state->as<ob::RealVectorStateSpace::StateType>()->values;
        const int answer = callback(values, dimension, user);
        if (answer < 0) throw std::runtime_error("Python validity callback failed");
        if (answer != 0 && answer != 1) throw std::runtime_error("Invalid callback return code");
        checkTime();
        return answer == 1;
    }
};

std::size_t edgeSteps(const ob::State *a, const ob::State *b, std::size_t dimension, double step) {
    const auto *av = a->as<ob::RealVectorStateSpace::StateType>()->values;
    const auto *bv = b->as<ob::RealVectorStateSpace::StateType>()->values;
    double maximum = 0.;
    for (std::size_t i = 0; i < dimension; ++i) maximum = std::max(maximum, std::abs(av[i]-bv[i]));
    const double count = std::max(1., std::ceil(maximum/step));
    if (!std::isfinite(count) || count > 1000000.) throw std::runtime_error("Edge sampling exceeds supported size");
    return static_cast<std::size_t>(count);
}

class JointStepValidator final : public ob::MotionValidator {
    std::size_t dimension_;
    double step_;
public:
    JointStepValidator(const ob::SpaceInformationPtr &si, std::size_t dimension, double step)
        : ob::MotionValidator(si), dimension_(dimension), step_(step) {}

    bool checkMotion(const ob::State *a, const ob::State *b) const override {
        std::pair<ob::State *, double> ignored{nullptr, 0.};
        return checkMotion(a, b, ignored);
    }
    bool checkMotion(const ob::State *a, const ob::State *b,
                     std::pair<ob::State *, double> &lastValid) const override {
        const auto count = edgeSteps(a, b, dimension_, step_);
        ob::ScopedState<> sample(si_->getStateSpace());
        for (std::size_t i = 1; i <= count; ++i) {
            si_->getStateSpace()->interpolate(a, b, double(i)/count, sample.get());
            if (!si_->isValid(sample.get())) {
                lastValid.second = double(i-1)/count;
                if (lastValid.first)
                    si_->getStateSpace()->interpolate(a, b, lastValid.second, lastValid.first);
                ++invalid_;
                return false;
            }
        }
        ++valid_;
        return true;
    }
};

void message(ConveyorOmplResult *out, const char *text) {
    std::snprintf(out->message, sizeof(out->message), "%s", text);
}
}

extern "C" int conveyor_ompl_abi_version() noexcept { return 1; }

extern "C" void conveyor_ompl_free(double *path) noexcept { std::free(path); }

extern "C" int conveyor_ompl_connect(
    std::size_t dimension, const double *start, const double *goal,
    const double *lower, const double *upper, ValidityCallback callback, void *user,
    double timeout_s, double max_joint_step, ConveyorOmplResult *out) noexcept {
    if (!out) return 2;
    std::memset(out, 0, sizeof(*out));
    out->status = 2;
    const auto begun = Clock::now();
    Context context{dimension, callback, user, begun, 0};
    try {
        if (dimension == 0 || dimension > 64 || !start || !goal || !lower || !upper || !callback)
            throw std::invalid_argument("Invalid state arrays or callback");
        if (!std::isfinite(timeout_s) || timeout_s <= 0. || timeout_s > 3600. ||
            !std::isfinite(max_joint_step) || max_joint_step <= 0. || max_joint_step > .02)
            throw std::invalid_argument("Expected 0 < timeout <= 3600 and 0 < max_joint_step <= 0.02");
        context.deadline = begun + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout_s));
        auto space = std::make_shared<ob::RealVectorStateSpace>(dimension);
        ob::RealVectorBounds bounds(dimension);
        for (std::size_t i = 0; i < dimension; ++i) {
            if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) || lower[i] >= upper[i] ||
                !std::isfinite(upper[i]-lower[i]) || !std::isfinite(start[i]) || !std::isfinite(goal[i]))
                throw std::invalid_argument("Nonfinite states or invalid joint bounds");
            if (start[i] < lower[i] || start[i] > upper[i] || goal[i] < lower[i] || goal[i] > upper[i])
                throw std::invalid_argument("Start or goal exceeds joint bounds");
            bounds.setLow(i, lower[i]); bounds.setHigh(i, upper[i]);
        }
        space->setBounds(bounds);
        og::SimpleSetup setup(space);
        const auto si = setup.getSpaceInformation();
        setup.setStateValidityChecker([&context, space](const ob::State *s) {
            return space->satisfiesBounds(s) && context.valid(s);
        });
        si->setMotionValidator(std::make_shared<JointStepValidator>(si, dimension, max_joint_step));
        ob::ScopedState<> a(space), b(space);
        for (std::size_t i = 0; i < dimension; ++i) { a[i] = start[i]; b[i] = goal[i]; }
        if (!si->isValid(a.get()) || !si->isValid(b.get())) {
            out->status = 1;
            message(out, "Start or goal rejected by validity callback");
        } else {
            setup.setStartAndGoalStates(a, b, 1e-12);
            setup.setPlanner(std::make_shared<og::RRTConnect>(si));
            const ob::PlannerTerminationCondition termination([&context] {
                return Clock::now() >= context.deadline;
            });
            const ob::PlannerStatus status = setup.solve(termination);
            if (status != ob::PlannerStatus::EXACT_SOLUTION || !setup.haveExactSolutionPath()) {
                out->status = 1;
                out->timed_out = Clock::now() >= context.deadline;
                message(out, status == ob::PlannerStatus::APPROXIMATE_SOLUTION ?
                    "Approximate solution rejected" : status.asString().c_str());
            } else {
                context.checkTime();
                const auto &path = setup.getSolutionPath();
                if (path.getStateCount() == 0) throw std::runtime_error("OMPL returned an empty exact path");
                const auto *first = path.getState(0)->as<ob::RealVectorStateSpace::StateType>()->values;
                const auto *last = path.getState(path.getStateCount()-1)->as<ob::RealVectorStateSpace::StateType>()->values;
                for (std::size_t i = 0; i < dimension; ++i)
                    if (first[i] != start[i] || last[i] != goal[i])
                        throw std::runtime_error("OMPL path does not preserve exact start and goal");
                std::vector<double> dense(first, first+dimension);
                ob::ScopedState<> sample(space);
                // These are the same samples validated on each planner edge;
                // no shortcut or unchecked interpolation is introduced here.
                for (std::size_t segment = 1; segment < path.getStateCount(); ++segment) {
                    const auto *from = path.getState(segment-1), *to = path.getState(segment);
                    const auto steps = edgeSteps(from, to, dimension, max_joint_step);
                    if (dense.size()/dimension+steps > 1000000) throw std::runtime_error("Output path exceeds supported size");
                    for (std::size_t i = 1; i <= steps; ++i) {
                        context.checkTime();
                        space->interpolate(from, to, double(i)/steps, sample.get());
                        const auto *values = sample.get()->as<ob::RealVectorStateSpace::StateType>()->values;
                        dense.insert(dense.end(), values, values+dimension);
                    }
                }
                out->path = static_cast<double *>(std::malloc(dense.size()*sizeof(double)));
                if (!out->path) throw std::bad_alloc();
                std::memcpy(out->path, dense.data(), dense.size()*sizeof(double));
                out->state_count = dense.size()/dimension;
                context.checkTime();
                out->status = 0;
                message(out, "Exact RRTConnect path; joint-step collision samples validated");
            }
        }
    } catch (const DeadlineExpired &) {
        out->status = 1; out->timed_out = 1;
        message(out, "Planning/validation time budget exhausted");
    } catch (const std::exception &error) {
        out->status = 2; message(out, error.what());
    } catch (...) {
        out->status = 2; message(out, "Unknown native planning error");
    }
    if (out->status != 0) {
        std::free(out->path); out->path = nullptr; out->state_count = 0;
    }
    out->elapsed_s = std::chrono::duration<double>(Clock::now()-begun).count();
    out->validity_checks = context.checks;
    return out->status;
}
