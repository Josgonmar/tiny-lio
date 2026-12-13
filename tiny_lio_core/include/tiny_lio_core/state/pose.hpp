#pragma once

#include <manif/manif.h>

#include <Eigen/Dense>
#include <optional>

namespace tiny_lio_core::state {

// Pose of the IMU in the world frame at one instant. Unlike State, it has no velocity, biases or
// gravity: it is what the pose buffer stores and what the deskewing consumes.
struct Pose
{
    Eigen::Vector3d p = Eigen::Vector3d::Zero();     // ^W p_I: IMU position in the world frame [m]
    manif::SO3d     R = manif::SO3d::Identity();     // ^W R_I: rotates IMU-frame vectors into the world frame

    double time_sec = 0.0;                           // timestamp of this pose [s]
};

// Pose at `time_sec`, interpolated between two neighbouring poses (pure function, no side effects).
//   s = (t − t_a) / (t_b − t_a)                     fraction of the way from a to b, in [0, 1]
//   p = p_a + s (p_b − p_a)                         linear in position
//   R = R_a ⊞ s (R_b ⊟ R_a) = R_a Exp(s Log(R_aᵀ R_b))   constant-rate rotation along the geodesic
//
// Precondition: pose_a.time_sec <= pose_b.time_sec.
// Returns std::nullopt (no extrapolation) when:
//   - the two poses share the same timestamp (s would divide by zero), or
//   - time_sec lies outside [pose_a.time_sec, pose_b.time_sec].
inline std::optional<Pose> interpolate_pose(const Pose& pose_a, const Pose& pose_b, double time_sec)
{
    if (pose_a.time_sec == pose_b.time_sec)
        return std::nullopt;
    else if (pose_a.time_sec > time_sec || pose_b.time_sec < time_sec)
        return std::nullopt;

    // s = 0 gives exactly pose_a and s = 1 exactly pose_b, so the endpoints need no special case.
    const double s = (time_sec - pose_a.time_sec) / (pose_b.time_sec - pose_a.time_sec);

    Pose interpolated_pose;

    // The pose is AT the requested time: the timestamp is the argument, not a function of s.
    interpolated_pose.time_sec = time_sec;
    interpolated_pose.p        = pose_a.p + s * (pose_b.p - pose_a.p);

    // rminus(b, a) = Log(R_aᵀ R_b) is the relative rotation as a rotation vector [rad], expressed in
    // a's frame. Scaling it by s and applying it on the right of R_a matches the ⊞ convention.
    interpolated_pose.R = pose_a.R.rplus(s * pose_b.R.rminus(pose_a.R));

    return interpolated_pose;
}

// ^W T_I as a rigid transform: maps coordinates in the IMU frame to coordinates in the world frame.
inline Eigen::Isometry3d to_isometry(const Pose& pose)
{
    Eigen::Isometry3d W_T_I = Eigen::Isometry3d::Identity();
    W_T_I.linear()          = pose.R.rotation();
    W_T_I.translation()     = pose.p;
    return W_T_I;
}

} // namespace tiny_lio_core::state
