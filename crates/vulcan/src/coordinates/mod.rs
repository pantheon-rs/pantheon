//! Coordinates and frames: geodetic and geocentric positions, and the
//! rotations between the Earth-fixed, local and vehicle frames, the
//! kinematics of those frames, and the Earth's rotation angle.

mod cip_series;
pub mod earth_orientation;
pub mod earth_rotation;
pub mod frame_kinematics;
pub mod geodesic;
pub mod geodetic;
pub mod line_of_sight;
pub mod local_frames;
pub mod vehicle_frames;
