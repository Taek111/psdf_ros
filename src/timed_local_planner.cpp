#include <chrono>
#include <cstdint>
#include <stdexcept>

#include <nav_core/base_local_planner.h>
#include <pluginlib/class_list_macros.h>
#include <pluginlib/class_loader.h>
#include <psdf_ros/ControllerTiming.h>
#include <ros/ros.h>

namespace psdf_ros {

// One measurement boundary for both native planners and service-backed planners.
class TimedLocalPlanner final : public nav_core::BaseLocalPlanner {
 public:
  void initialize(std::string name, tf2_ros::Buffer* tf,
                  costmap_2d::Costmap2DROS* costmap) override {
    ros::NodeHandle nh("~/" + name);
    std::string plugin;
    if (!nh.getParam("plugin", plugin) || plugin == "psdf_ros/TimedLocalPlanner" ||
        !nh.getParam("planner", planner_) || !nh.getParam("run_id", run_id_)) {
      throw std::runtime_error("TimedLocalPlanner requires a delegate plugin, planner and run_id");
    }
    delegate_ = loader_.createInstance(plugin);
    // Preserve move_base's original plugin namespace, including tuning and topics.
    delegate_->initialize(loader_.getName(plugin), tf, costmap);
    timing_pub_ = nh.advertise<ControllerTiming>("/experiment/controller_stats", 1000);
  }

  bool setPlan(const std::vector<geometry_msgs::PoseStamped>& plan) override {
    return delegate_->setPlan(plan);
  }

  bool isGoalReached() override { return delegate_->isGoalReached(); }

  bool computeVelocityCommands(geometry_msgs::Twist& cmd_vel) override {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const bool ok = delegate_->computeVelocityCommands(cmd_vel);
    const auto end = Clock::now();

    ControllerTiming sample;
    sample.header.stamp = ros::Time::now();
    sample.run_id = run_id_;
    sample.planner = planner_;
    sample.call_index = ++call_index_;
    sample.wall_duration.fromNSec(std::chrono::duration_cast<std::chrono::nanoseconds>(
        end - start).count());
    sample.returned_ok = ok;
    timing_pub_.publish(sample);
    return ok;
  }

 private:
  pluginlib::ClassLoader<nav_core::BaseLocalPlanner> loader_{"nav_core", "nav_core::BaseLocalPlanner"};
  boost::shared_ptr<nav_core::BaseLocalPlanner> delegate_;
  ros::Publisher timing_pub_;
  std::string planner_, run_id_;
  std::uint64_t call_index_ = 0;
};

}  // namespace psdf_ros

PLUGINLIB_EXPORT_CLASS(psdf_ros::TimedLocalPlanner, nav_core::BaseLocalPlanner)
