//! Holds the three-component vectors every drone's state is laid out in,
//! in single precision, the precision the flight has always run at.

/// An east, north, and up component triple.
pub type V3 = [f32; 3];

/// The zero vector.
pub const ZERO: V3 = [0.0; 3];

/// Adds two vectors.
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Subtracts `b` from `a`.
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Multiplies a vector by a number.
pub fn scale(a: V3, by: f32) -> V3 {
    [a[0] * by, a[1] * by, a[2] * by]
}

/// Divides a vector by a number.
pub fn divide(a: V3, by: f32) -> V3 {
    [a[0] / by, a[1] / by, a[2] / by]
}

/// Takes the dot product of two vectors.
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Takes the cross product of two vectors.
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Measures a vector's length.
pub fn norm(a: V3) -> f32 {
    dot(a, a).sqrt()
}

/// Divides a vector by its length, a zero vector staying zero.
pub fn unit(a: V3) -> V3 {
    divide(a, norm(a).max(f32::MIN_POSITIVE))
}

/// Removes the part of `a` along `velocity`.
pub fn across(a: V3, velocity: V3) -> V3 {
    sub(a, along(a, velocity))
}

/// Projects `a` onto `velocity`.
pub fn along(a: V3, velocity: V3) -> V3 {
    let direction = unit(velocity);
    scale(direction, dot(a, direction))
}

/// Computes the angular velocity at which `a` turns `velocity`, the cross
/// product of the velocity and `a` over the squared speed.
pub fn torque(a: V3, velocity: V3) -> V3 {
    divide(
        cross(velocity, a),
        dot(velocity, velocity).max(f32::MIN_POSITIVE),
    )
}
