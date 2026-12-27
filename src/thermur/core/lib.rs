//! Flies the flock and reads its costliest statistics in compiled code,
//! which Python imports as `thermur.core.native`, reading the composite,
//! the plan, and the air off the records `thermur` builds.

pub mod air;
pub mod brownian;
pub mod flight;
pub mod plant;
pub mod radio;
pub mod random;
pub mod slots;
pub mod statistics;
pub mod vector;

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::air::Air;
use crate::flight::{seed_keys, Controller, Course, Lane};
use crate::plant::Plant;
use crate::radio::Radio;
use crate::slots::{Composite, Coupling, Force, Heading, Home, Noise, Projection, Sky, Speed, Zig};
use crate::vector::V3;

/// Reads the number `record` holds under `name`.
fn number(record: &Bound<PyAny>, name: &str) -> PyResult<f64> {
    record.getattr(name)?.extract()
}

/// Reads a number `record` holds under `name` in single precision.
fn single(record: &Bound<PyAny>, name: &str) -> PyResult<f32> {
    Ok(number(record, name)? as f32)
}

/// Lays out any array Python holds as rows of three numbers.
fn rows(array: &Bound<PyAny>) -> PyResult<Vec<V3>> {
    let numpy = array.py().import("numpy")?;
    let held = numpy.call_method1("asarray", (array, "float32"))?;
    let read: PyReadonlyArrayDyn<f32> = held.extract()?;
    let flat = read.as_slice()?;
    Ok(flat.chunks_exact(3).map(|row| [row[0], row[1], row[2]]).collect())
}

/// Names the class of a slot's component.
fn kind(slot: &Bound<PyAny>) -> PyResult<String> {
    Ok(slot.get_type().name()?.to_string())
}

/// Reads a slot adding an acceleration.
fn force(slot: &Bound<PyAny>) -> PyResult<Force> {
    Ok(match kind(slot)?.as_str() {
        "Centered" => Force::Centered {
            blind_deg: single(slot, "blind_deg")?,
            sphere_m: single(slot, "sphere_m")?,
            weight_m_s2: single(slot, "weight_m_s2")?,
        },
        "Centroid" => Force::Centroid { stiffness_per_s2: single(slot, "stiffness_per_s2")? },
        "Elastic" => Force::Elastic {
            rest_m: single(slot, "rest_m")?,
            stiffness_per_s2: single(slot, "stiffness_per_s2")?,
        },
        "Fitted" => Force::Fitted {
            bearing: single(slot, "bearing")?,
            range_m: single(slot, "range_m")?,
            rest_m: single(slot, "rest_m")?,
            stiffness_per_s2: single(slot, "stiffness_per_s2")?,
        },
        "HardSphere" => Force::HardSphere {
            sphere_m: single(slot, "sphere_m")?,
            spread_m: single(slot, "spread_m")?,
            weight_m_s2: single(slot, "weight_m_s2")?,
        },
        "Home" => {
            let center: (f64, f64) = slot.getattr("center_m")?.extract()?;
            let height: Option<f64> = slot.getattr("height_m")?.extract()?;
            Force::Home(Home {
                band_m: single(slot, "band_m")?,
                bound_m_s2: single(slot, "bound_m_s2")?,
                center_m: [center.0 as f32, center.1 as f32],
                free_share: single(slot, "free_share")?,
                height_m: height.unwrap_or(150.0) as f32,
                orbit: single(slot, "orbit")?,
                radius_m: single(slot, "radius_m")?,
                stiffness_per_s2: single(slot, "stiffness_per_s2")?,
            })
        }
        "Projection" => {
            let schemas = slot.py().import("thermur.controller.schemas")?;
            let neighbors: Vec<Vec<usize>> = schemas.getattr("SKY_NEIGHBORS")?.call_method0("tolist")?.extract()?;
            Force::Projection(Projection {
                edge_m_s2: single(slot, "edge_m_s2")?,
                homeostasis_m_s2: single(slot, "homeostasis_m_s2")?,
                opacity_scale: single(slot, "opacity_scale")?,
                radius_m: single(slot, "radius_m")?,
                sky: Sky {
                    neighbors: neighbors
                        .into_iter()
                        .map(|around| std::array::from_fn(|at| around[at]))
                        .collect(),
                    rays: rows(&schemas.getattr("SKY_RAYS")?)?,
                },
                target_visibility: single(slot, "target_visibility")?,
            })
        }
        other => return Err(PyValueError::new_err(format!("No compiled slot adds the force of `{other}`"))),
    })
}

/// Reads the coupling slot.
fn coupling(slot: &Bound<PyAny>) -> PyResult<Coupling> {
    let rate = single(slot, "coupling_per_s")?;
    Ok(match kind(slot)?.as_str() {
        "Anisotropic" => Coupling::Anisotropic { across: single(slot, "across")?, coupling_per_s: rate },
        "Constant" => Coupling::Constant { coupling_per_s: rate },
        "Metric" => Coupling::Metric {
            coupling_per_s: rate,
            onset_k: single(slot, "onset_k")?,
            range_m: single(slot, "range_m")?,
        },
        "Salient" => Coupling::Salient {
            alpha: single(slot, "alpha")?,
            coupling_per_s: rate,
            lag_s: single(slot, "lag_s")?,
        },
        "Weighted" => Coupling::Weighted { coupling_per_s: rate, range_m: single(slot, "range_m")? },
        other => return Err(PyValueError::new_err(format!("No compiled coupling matches `{other}`"))),
    })
}

/// Reads the heading slot.
fn heading(slot: &Bound<PyAny>) -> PyResult<Heading> {
    let spin = || -> PyResult<(f32, f32)> { Ok((single(slot, "friction")?, single(slot, "inertia_s")?)) };
    Ok(match kind(slot)?.as_str() {
        "Consensus" => Heading::Consensus { centering: single(slot, "centering")? },
        "Delayed" => Heading::Delayed,
        "Overdamped" => Heading::Overdamped,
        "InertialSpin" => {
            let (friction, inertia_s) = spin()?;
            Heading::InertialSpin { friction, inertia_s }
        }
        "Conserved" => {
            let (friction, inertia_s) = spin()?;
            Heading::Conserved { friction, inertia_s }
        }
        "Nonmutual" => {
            let (friction, inertia_s) = spin()?;
            Heading::Nonmutual { asymmetry: single(slot, "asymmetry")?, friction, inertia_s }
        }
        "Quartic" => {
            let (friction, inertia_s) = spin()?;
            Heading::Quartic { friction, inertia_s, quartic: single(slot, "quartic")? }
        }
        other => return Err(PyValueError::new_err(format!("No compiled heading matches `{other}`"))),
    })
}

/// Reads the noise slot.
fn noise(slot: &Bound<PyAny>) -> PyResult<Noise> {
    Ok(match kind(slot)?.as_str() {
        "Intrinsic" => Noise::Intrinsic {
            copying_per_s: single(slot, "copying_per_s")?,
            spontaneous: single(slot, "spontaneous")?,
        },
        "Persistent" => Noise::Persistent {
            persistence_s: single(slot, "persistence_s")?,
            strength_m_s2: single(slot, "strength_m_s2")?,
        },
        "Vectorial" => Noise::Vectorial { amplitude: single(slot, "amplitude")?, floor: single(slot, "floor")? },
        "White" => Noise::White { amplitude: single(slot, "amplitude")? },
        "Zig" => Noise::Zig(Zig {
            accel_m_s2: single(slot, "accel_m_s2")?,
            amplitude: single(slot, "amplitude")?,
            back_s: single(slot, "back_s")?,
            branching: single(slot, "branching")?,
            cue_s: single(slot, "cue_s")?,
            reaction_s: single(slot, "reaction_s")?,
            refractory_s: single(slot, "refractory_s")?,
            side_s: single(slot, "side_s")?,
        }),
        other => return Err(PyValueError::new_err(format!("No compiled noise matches `{other}`"))),
    })
}

/// Reads the speed slot.
fn speed(slot: &Bound<PyAny>) -> PyResult<Speed> {
    let fixed: bool = slot.getattr("fixed")?.extract()?;
    Ok(match kind(slot)?.as_str() {
        "Cruise" => Speed::Cruise {
            cruise_m_s: single(slot, "cruise_m_s")?,
            fixed,
            relaxation_s: single(slot, "relaxation_s")?,
        },
        "Marginal" => Speed::Marginal {
            amplitude: single(slot, "amplitude")?,
            confinement_per_s: single(slot, "confinement_per_s")?,
            fixed,
        },
        other => return Err(PyValueError::new_err(format!("No compiled speed matches `{other}`"))),
    })
}

/// Reads the composite, its link, and its lag off a `Composite`.
fn controller(composite: &Bound<PyAny>) -> PyResult<Controller> {
    let plant = composite.getattr("plant")?;
    let radio = composite.getattr("radio")?;
    Ok(Controller {
        composite: Composite {
            cohesion: force(&composite.getattr("cohesion")?)?,
            contact: force(&composite.getattr("contact")?)?,
            coupling: coupling(&composite.getattr("coupling")?)?,
            heading: heading(&composite.getattr("heading")?)?,
            noise: noise(&composite.getattr("noise")?)?,
            plant: Plant {
                climb_m_s: single(&plant, "climb_m_s")?,
                climbing_m_s2: single(&plant, "climbing_m_s2")?,
                descending_m_s2: single(&plant, "descending_m_s2")?,
                descent_m_s: single(&plant, "descent_m_s")?,
                lag_s: single(&plant, "lag_s")?,
                level_m_s: single(&plant, "level_m_s")?,
                level_m_s2: single(&plant, "level_m_s2")?,
            },
            roost: force(&composite.getattr("roost")?)?,
            speed: speed(&composite.getattr("speed")?)?,
        },
        lag_s: number(composite, "lag_s")?,
        radio: Radio {
            delay_s: number(&radio, "delay_s")?,
            hold_periods: radio.getattr("hold_periods")?.extract()?,
            loss: number(&radio, "loss")?,
            range_m: single(&radio, "range_m")?,
            rate_hz: number(&radio, "rate_hz")?,
            slots: radio.getattr("slots")?.extract()?,
        },
    })
}

/// Reads what a flight reads of a `Plan`.
fn course(plan: &Bound<PyAny>) -> PyResult<Course> {
    let axes: (f64, f64, f64) = plan.getattr("axes")?.extract()?;
    let center: (f64, f64, f64) = plan.getattr("center_m")?.extract()?;
    Ok(Course {
        axes: [axes.0 as f32, axes.1 as f32, axes.2 as f32],
        center_m: [center.0 as f32, center.1 as f32, single(plan, "height_m")?],
        course_deg: single(plan, "course_deg")?,
        cruise_m_s: single(plan, "cruise_m_s")?,
        drones: plan.getattr("drones")?.extract()?,
        duration_s: number(plan, "duration_s")?,
        frame_every: plan.getattr("frame_every")?.extract()?,
        neighbors: plan.getattr("neighbors")?.extract()?,
        reach_m: single(plan, "reach_m")?,
        resolution_s: number(plan, "resolution_s")?,
        scatter_deg: single(plan, "scatter_deg")?,
        seed: plan.getattr("seed")?.extract()?,
        seeds: plan.getattr("seeds")?.extract()?,
        similarity: number(plan, "similarity")?,
        spacing_m: single(plan, "spacing_m")?,
        step_s: number(plan, "step_s")?,
        turn_at_s: number(plan, "turn_at_s")?,
        turn_deg: number(plan, "turn_deg")?,
        turn_initiators: plan.getattr("turn_initiators")?.extract()?,
        turn_ramp_s: number(plan, "turn_ramp_s")?,
    })
}

/// Reads the channels of an `Air`.
fn air(record: &Bound<PyAny>) -> PyResult<Air> {
    let numpy = record.py().import("numpy")?;
    let channels = numpy.call_method1("asarray", (record.getattr("channels")?, "float32"))?;
    let read: PyReadonlyArrayDyn<f32> = channels.extract()?;
    let shape = read.shape();
    let origin: (f64, f64, f64, f64) = record.getattr("origin")?.extract()?;
    let spacing: (f64, f64, f64, f64) = record.getattr("spacing")?.extract()?;
    Ok(Air {
        channels: read.as_slice()?.to_vec(),
        names: record.getattr("names")?.extract()?,
        origin: [origin.0 as f32, origin.1 as f32, origin.2 as f32, origin.3 as f32],
        shape: [shape[1], shape[2], shape[3], shape[4]],
        spacing: [spacing.0 as f32, spacing.1 as f32, spacing.2 as f32, spacing.3 as f32],
    })
}

/// The flocks of one flight, one per seed and turn lane, flown together a
/// chunk of frames at a time.
#[pyclass(module = "thermur.core.native")]
struct Flights {
    air: Air,
    controller: Controller,
    course: Course,
    frame: usize,
    lanes: Vec<Lane>,
}

#[pymethods]
impl Flights {
    /// Launches one flock per seed under `plan`, twice where the plan sets
    /// a turn, the second lane leaving the initiating flank unturned.
    #[new]
    fn new(air_record: &Bound<PyAny>, composite: &Bound<PyAny>, plan: &Bound<PyAny>) -> PyResult<Self> {
        let course = course(plan)?;
        let controller = controller(composite)?;
        let keys = seed_keys(&course);
        let turning: &[bool] = if course.turn_deg != 0.0 { &[true, false] } else { &[true] };
        let lanes = turning
            .iter()
            .flat_map(|&turn| keys.iter().map(move |&key| (turn, key)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(turn, key)| Lane::opened(&controller, &course, key, turn))
            .collect();
        Ok(Self { air: air(air_record)?, controller, course, frame: 0, lanes })
    }

    /// Flies `count` frames from the frame the flights stand at.
    ///
    /// Returns each array of the flock at each frame, by name, laid out as
    /// `(n_lanes, n_seeds, count, n_drones, 3)`.
    fn flown<'py>(&mut self, py: Python<'py>, count: usize) -> PyResult<Bound<'py, PyDict>> {
        let (air, controller, course) = (&self.air, &self.controller, &self.course);
        let first = self.frame;
        let every = course.frame_every;
        let frames: Vec<Vec<radio::Swarm>> = py.detach(|| {
            self.lanes
                .par_iter_mut()
                .map(|lane| {
                    (0..count)
                        .map(|frame| {
                            for offset in 0..every {
                                let step = ((first + frame) * every + offset) as i64;
                                lane.advance(air, controller, course, step);
                            }
                            lane.flock().clone()
                        })
                        .collect()
                })
                .collect()
        });
        self.frame += count;
        let lanes = if course.turn_deg != 0.0 { 2 } else { 1 };
        let shape = [lanes, course.seeds, count, course.drones, 3];
        let laid = PyDict::new(py);
        let fields: [(&str, fn(&radio::Swarm) -> &Vec<V3>); 5] = [
            ("commands", |flock| &flock.commands),
            ("forces", |flock| &flock.forces),
            ("positions", |flock| &flock.positions),
            ("spins", |flock| &flock.spins),
            ("velocities", |flock| &flock.velocities),
        ];
        for (name, field) in fields {
            let flat: Vec<f32> = frames
                .iter()
                .flat_map(|lane| lane.iter().flat_map(|flock| field(flock).iter().flatten().copied()))
                .collect();
            laid.set_item(name, flat.into_pyarray(py).reshape(shape)?)?;
        }
        Ok(laid)
    }

    /// Reads the turn of each seed's turning lane.
    ///
    /// Returns the initiating flank, the flock's positions at onset, the
    /// reference heading, and the onset step, each led by the seed.
    fn turns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let seeds = &self.lanes[..self.course.seeds];
        let drones = self.course.drones;
        let laid = PyDict::new(py);
        let initiators: Vec<bool> = seeds.iter().flat_map(|lane| lane.turn.initiators.clone()).collect();
        let positions: Vec<f32> =
            seeds.iter().flat_map(|lane| lane.turn.positions.iter().flatten().copied().collect::<Vec<_>>()).collect();
        let reference: Vec<f32> = seeds.iter().flat_map(|lane| lane.turn.reference).collect();
        let step: Vec<i64> = seeds.iter().map(|lane| lane.turn.step).collect();
        laid.set_item("initiators", initiators.into_pyarray(py).reshape([seeds.len(), drones])?)?;
        laid.set_item("positions", positions.into_pyarray(py).reshape([seeds.len(), drones, 3])?)?;
        laid.set_item("reference", reference.into_pyarray(py).reshape([seeds.len(), 3])?)?;
        laid.set_item("step", PyArray1::from_vec(py, step))?;
        Ok(laid)
    }
}

/// Computes the mean sky visibility of each cloud in `clouds`, `(...,
/// n_drones, 3)`, one value per cloud.
#[pyfunction]
fn sky_visibility<'py>(
    py: Python<'py>,
    clouds: PyReadonlyArrayDyn<'py, f64>,
    opacity_scale: f64,
    radius_m: f64,
    rays: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = clouds.shape().to_vec();
    let drones = shape[shape.len() - 2];
    let count: usize = shape[..shape.len() - 2].iter().product();
    let points: Vec<[f64; 3]> = clouds.as_slice()?.chunks_exact(3).map(|row| [row[0], row[1], row[2]]).collect();
    let directions: Vec<[f64; 3]> = rays.as_slice()?.chunks_exact(3).map(|row| [row[0], row[1], row[2]]).collect();
    let visible: Vec<f64> = py.detach(|| {
        (0..count)
            .map(|index| {
                let cloud = &points[index * drones..(index + 1) * drones];
                statistics::sky_visibility(cloud, opacity_scale, radius_m, &directions)
            })
            .collect()
    });
    Ok(PyArray1::from_vec(py, visible))
}

/// Reads the integrated autocorrelation time of each seed's headings,
/// `(n_seeds, n_frames, n_drones, 3)`, relative to the flock's mean
/// heading, frames `step` seconds apart, in seconds.
#[pyfunction]
fn autocorrelation_s<'py>(
    py: Python<'py>,
    headings: PyReadonlyArrayDyn<'py, f64>,
    step: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = headings.shape().to_vec();
    let (seeds, per, drones) = (shape[0], shape[1] * shape[2], shape[2]);
    let rows: Vec<[f64; 3]> = headings.as_slice()?.chunks_exact(3).map(|row| [row[0], row[1], row[2]]).collect();
    let times: Vec<f64> = py.detach(|| {
        (0..seeds)
            .map(|seed| statistics::autocorrelation_s(&rows[seed * per..(seed + 1) * per], drones, step))
            .collect()
    });
    Ok(PyArray1::from_vec(py, times))
}

/// Registers the compiled flight and statistics with Python.
#[pymodule]
fn native(module: &Bound<PyModule>) -> PyResult<()> {
    module.add_class::<Flights>()?;
    module.add_function(wrap_pyfunction!(sky_visibility, module)?)?;
    module.add_function(wrap_pyfunction!(autocorrelation_s, module)?)?;
    Ok(())
}
