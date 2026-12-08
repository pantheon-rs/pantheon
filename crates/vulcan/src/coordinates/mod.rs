//! Coordinates and frames: geodetic and geocentric positions, and the
//! rotations between the Earth-fixed, local and vehicle frames, and the
//! kinematics of those frames.

pub mod frame_kinematics;
pub mod geodesic;
pub mod geodetic;
pub mod line_of_sight;
pub mod local_frames;
pub mod vehicle_frames;
