//! Exposes the flight and its statistics through `thermur_core`.

use crate::{radio, statistics};
use numpy::{
    IntoPyArray, PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::air::Air;
use crate::flight::{Controller, Course, Lane, seed_keys};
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
    record.getattr(name)?.extract()
}

/// Lays out any array Python holds as rows of three numbers.
fn rows(array: &Bound<PyAny>) -> PyResult<Vec<V3>> {
    let numpy = array.py().import("numpy")?;
    let held = numpy.call_method1("ascontiguousarray", (array, "float32"))?;
    let read: PyReadonlyArrayDyn<f32> = held.extract()?;
    let (rows, remainder) = read.as_slice()?.as_chunks::<3>();
    if !remainder.is_empty() {
        return Err(PyValueError::new_err("Expected rows of three numbers"));
    }
    Ok(rows.to_vec())
}

/// Lays out a double-precision array as rows of three in standard order.
fn triples(array: &Bound<PyArrayDyn<f64>>) -> PyResult<Vec<[f64; 3]>> {
    let read = array.try_readonly()?;
    let view = read.as_array();
    let standard = view.as_standard_layout();
    let slice = standard
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Expected standard-layout rows of three numbers"))?;
    let (rows, remainder) = slice.as_chunks::<3>();
    if !remainder.is_empty() {
        return Err(PyValueError::new_err("Expected rows of three numbers"));
    }
    Ok(rows.to_vec())
}

/// Identifies the exact built-in component class from
/// `thermur.controller.components` by Python type object identity
/// (`type(slot) is BuiltinClass`), returning `None` for any custom Python
/// class or subclass, even one sharing a built-in class's name.
fn builtin_kind(
    slot: &Bound<PyAny>,
    components: &Bound<PyModule>,
    candidates: &[&'static str],
) -> PyResult<Option<&'static str>> {
    let slot_type = slot.get_type();
    for &name in candidates {
        if slot_type.is(components.getattr(name)?) {
            return Ok(Some(name));
        }
    }
    Ok(None)
}

/// Formats the module and qualified name of `slot`'s Python class for error
/// messages.
fn class_label(slot: &Bound<PyAny>) -> PyResult<String> {
    let kind = slot.get_type();
    Ok(format!("{}.{}", kind.module()?, kind.qualname()?))
}

/// Reads a slot adding an acceleration.
fn force(slot: &Bound<PyAny>, components: &Bound<PyModule>) -> PyResult<Force> {
    const BUILTINS: [&str; 7] = [
        "Centered",
        "Centroid",
        "Elastic",
        "Fitted",
        "HardSphere",
        "Home",
        "Projection",
    ];
    Ok(match builtin_kind(slot, components, &BUILTINS)? {
        Some("Centered") => Force::Centered {
            blind_deg: single(slot, "blind_deg")?,
            sphere_m: single(slot, "sphere_m")?,
            weight_m_s2: single(slot, "weight_m_s2")?,
        },
        Some("Centroid") => Force::Centroid {
            stiffness_per_s2: single(slot, "stiffness_per_s2")?,
        },
        Some("Elastic") => Force::Elastic {
            rest_m: single(slot, "rest_m")?,
            stiffness_per_s2: single(slot, "stiffness_per_s2")?,
        },
        Some("Fitted") => Force::Fitted {
            bearing: single(slot, "bearing")?,
            range_m: single(slot, "range_m")?,
            rest_m: single(slot, "rest_m")?,
            stiffness_per_s2: single(slot, "stiffness_per_s2")?,
        },
        Some("HardSphere") => Force::HardSphere {
            sphere_m: single(slot, "sphere_m")?,
            spread_m: single(slot, "spread_m")?,
            weight_m_s2: single(slot, "weight_m_s2")?,
        },
        Some("Home") => {
            let center = slot.getattr("center_m")?.extract()?;
            let height: Option<f32> = slot.getattr("height_m")?.extract()?;
            Force::Home(Home {
                band_m: single(slot, "band_m")?,
                bound_m_s2: single(slot, "bound_m_s2")?,
                center_m: center,
                free_share: single(slot, "free_share")?,
                height_m: height.unwrap_or(150.0),
                orbit: single(slot, "orbit")?,
                radius_m: single(slot, "radius_m")?,
                stiffness_per_s2: single(slot, "stiffness_per_s2")?,
            })
        }
        Some("Projection") => {
            let schemas = slot.py().import("thermur.controller.schemas")?;
            let neighbors: Vec<Vec<usize>> = schemas
                .getattr("SKY_NEIGHBORS")?
                .call_method0("tolist")?
                .extract()?;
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
        _ => {
            let other = class_label(slot)?;
            return Err(PyValueError::new_err(format!(
                "No compiled slot adds the force of `{other}`"
            )));
        }
    })
}

/// Reads the coupling slot.
fn coupling(slot: &Bound<PyAny>, components: &Bound<PyModule>) -> PyResult<Coupling> {
    const BUILTINS: [&str; 5] = ["Anisotropic", "Constant", "Metric", "Salient", "Weighted"];
    let Some(matched) = builtin_kind(slot, components, &BUILTINS)? else {
        let other = class_label(slot)?;
        return Err(PyValueError::new_err(format!(
            "No compiled coupling matches `{other}`"
        )));
    };
    let rate = single(slot, "coupling_per_s")?;
    Ok(match matched {
        "Anisotropic" => Coupling::Anisotropic {
            across: single(slot, "across")?,
            coupling_per_s: rate,
        },
        "Constant" => Coupling::Constant {
            coupling_per_s: rate,
        },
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
        "Weighted" => Coupling::Weighted {
            coupling_per_s: rate,
            range_m: single(slot, "range_m")?,
        },
        _ => unreachable!("matched only from BUILTINS"),
    })
}

/// Reads the heading slot.
fn heading(slot: &Bound<PyAny>, components: &Bound<PyModule>) -> PyResult<Heading> {
    const BUILTINS: [&str; 7] = [
        "Consensus",
        "Delayed",
        "Overdamped",
        "InertialSpin",
        "Conserved",
        "Nonmutual",
        "Quartic",
    ];
    let spin =
        || -> PyResult<(f32, f32)> { Ok((single(slot, "friction")?, single(slot, "inertia_s")?)) };
    Ok(match builtin_kind(slot, components, &BUILTINS)? {
        Some("Consensus") => Heading::Consensus {
            centering: single(slot, "centering")?,
        },
        Some("Delayed") => Heading::Delayed,
        Some("Overdamped") => Heading::Overdamped,
        Some("InertialSpin") => {
            let (friction, inertia_s) = spin()?;
            Heading::InertialSpin {
                friction,
                inertia_s,
            }
        }
        Some("Conserved") => {
            let (friction, inertia_s) = spin()?;
            Heading::Conserved {
                friction,
                inertia_s,
            }
        }
        Some("Nonmutual") => {
            let (friction, inertia_s) = spin()?;
            Heading::Nonmutual {
                asymmetry: single(slot, "asymmetry")?,
                friction,
                inertia_s,
            }
        }
        Some("Quartic") => {
            let (friction, inertia_s) = spin()?;
            Heading::Quartic {
                friction,
                inertia_s,
                quartic: single(slot, "quartic")?,
            }
        }
        _ => {
            let other = class_label(slot)?;
            return Err(PyValueError::new_err(format!(
                "No compiled heading matches `{other}`"
            )));
        }
    })
}

/// Reads the noise slot, matching only exact built-in classes from
/// `thermur.controller.components` and rejecting custom Python subclasses.
fn noise(slot: &Bound<PyAny>, components: &Bound<PyModule>) -> PyResult<Noise> {
    const BUILTINS: [&str; 5] = ["Intrinsic", "Persistent", "Vectorial", "White", "Zig"];
    Ok(match builtin_kind(slot, components, &BUILTINS)? {
        Some("Intrinsic") => Noise::Intrinsic {
            copying_per_s: single(slot, "copying_per_s")?,
            spontaneous: single(slot, "spontaneous")?,
        },
        Some("Persistent") => Noise::Persistent {
            persistence_s: single(slot, "persistence_s")?,
            strength_m_s2: single(slot, "strength_m_s2")?,
        },
        Some("Vectorial") => Noise::Vectorial {
            amplitude: single(slot, "amplitude")?,
            floor: single(slot, "floor")?,
        },
        Some("White") => Noise::White {
            amplitude: single(slot, "amplitude")?,
        },
        Some("Zig") => Noise::Zig(Zig {
            accel_m_s2: single(slot, "accel_m_s2")?,
            amplitude: single(slot, "amplitude")?,
            back_s: single(slot, "back_s")?,
            branching: single(slot, "branching")?,
            cue_s: single(slot, "cue_s")?,
            reaction_s: single(slot, "reaction_s")?,
            refractory_s: single(slot, "refractory_s")?,
            side_s: single(slot, "side_s")?,
        }),
        _ => {
            let other = class_label(slot)?;
            return Err(PyValueError::new_err(format!(
                "No compiled noise matches `{other}`"
            )));
        }
    })
}

/// Reads the speed slot.
fn speed(slot: &Bound<PyAny>, components: &Bound<PyModule>) -> PyResult<Speed> {
    const BUILTINS: [&str; 2] = ["Cruise", "Marginal"];
    let Some(matched) = builtin_kind(slot, components, &BUILTINS)? else {
        let other = class_label(slot)?;
        return Err(PyValueError::new_err(format!(
            "No compiled speed matches `{other}`"
        )));
    };
    let fixed: bool = slot.getattr("fixed")?.extract()?;
    Ok(match matched {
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
        _ => unreachable!("matched only from BUILTINS"),
    })
}

/// Checks the exact class before replacing its methods with compiled behavior.
fn require_builtin(slot: &Bound<PyAny>, module: &str, name: &str) -> PyResult<()> {
    if !slot.get_type().is(slot.py().import(module)?.getattr(name)?) {
        let other = class_label(slot)?;
        return Err(PyValueError::new_err(format!(
            "No compiled {name} matches `{other}`"
        )));
    }
    Ok(())
}

/// Reads the composite, its link, and its lag off a `Composite`.
fn controller(composite: &Bound<PyAny>) -> PyResult<Controller> {
    let components = composite.py().import("thermur.controller.components")?;
    let plant = composite.getattr("plant")?;
    let radio = composite.getattr("radio")?;
    require_builtin(&plant, "thermur.environment.plant", "Plant")?;
    require_builtin(&radio, "thermur.controller.schemas", "Radio")?;
    Ok(Controller {
        composite: Composite {
            cohesion: force(&composite.getattr("cohesion")?, &components)?,
            contact: force(&composite.getattr("contact")?, &components)?,
            coupling: coupling(&composite.getattr("coupling")?, &components)?,
            heading: heading(&composite.getattr("heading")?, &components)?,
            noise: noise(&composite.getattr("noise")?, &components)?,
            plant: Plant {
                climb_m_s: single(&plant, "climb_m_s")?,
                climbing_m_s2: single(&plant, "climbing_m_s2")?,
                descending_m_s2: single(&plant, "descending_m_s2")?,
                descent_m_s: single(&plant, "descent_m_s")?,
                lag_s: single(&plant, "lag_s")?,
                level_m_s: single(&plant, "level_m_s")?,
                level_m_s2: single(&plant, "level_m_s2")?,
            },
            roost: force(&composite.getattr("roost")?, &components)?,
            speed: speed(&composite.getattr("speed")?, &components)?,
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
    let axes = plan.getattr("axes")?.extract()?;
    let center: V3 = plan.getattr("center_m")?.extract()?;
    Ok(Course {
        axes,
        center_m: [center[0], center[1], single(plan, "height_m")?],
        heading_deg: single(plan, "course_deg")?,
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
    let channels = numpy.call_method1(
        "ascontiguousarray",
        (record.getattr("channels")?, "float32"),
    )?;
    let read: PyReadonlyArrayDyn<f32> = channels.extract()?;
    let shape = read.shape();
    if shape.len() != 5 || shape.contains(&0) || shape[0] != record.getattr("names")?.len()? {
        return Err(PyValueError::new_err(
            "Expected one four-dimensional grid per air channel",
        ));
    }
    let spacing = record.getattr("spacing")?.extract()?;
    Air::validate_spacing(spacing).map_err(PyValueError::new_err)?;
    Ok(Air {
        channels: read.as_slice()?.to_vec(),
        names: record.getattr("names")?.extract()?,
        origin: record.getattr("origin")?.extract()?,
        shape: [shape[1], shape[2], shape[3], shape[4]],
        spacing,
    })
}

fn validate_neighbors(neighbors: usize, slots: usize) -> Result<(), &'static str> {
    if (1..=slots).contains(&neighbors) {
        Ok(())
    } else {
        Err("Neighbor count must be positive and fit the radio table")
    }
}

/// Upper bound on total radio history bytes allocated across all lanes of one
/// flight, preventing multi-lane oversized timings from exhausting memory.
const MAX_TOTAL_HISTORY_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Computes the aggregate radio history bytes across all seed and turn lanes,
/// rejecting lane counts that overflow or aggregate allocations past
/// `MAX_TOTAL_HISTORY_BYTES`.
fn total_history_bytes(
    radio: &Radio,
    drones: usize,
    kept: usize,
    seeds: u32,
    turning: bool,
) -> Result<usize, &'static str> {
    let per_lane = radio.history_bytes(drones, kept)?;
    let lane_count = usize::from(if turning { 2_u8 } else { 1_u8 })
        .checked_mul(seeds as usize)
        .ok_or("Flight lane count overflows capacity")?;
    lane_count
        .checked_mul(per_lane)
        .filter(|&total| total <= MAX_TOTAL_HISTORY_BYTES)
        .ok_or("Radio history across lanes exceeds allocation capacity")
}

/// The flocks of one flight, one per seed and turn lane, flown together a
/// chunk of frames at a time.
#[pyclass(module = "thermur_core")]
pub(crate) struct Flights {
    air: Air,
    controller: Controller,
    course: Course,
    frame: usize,
    limit: usize,
    lanes: Vec<Lane>,
}

#[pymethods]
impl Flights {
    /// Launches one flock per seed under `plan`, twice where the plan sets
    /// a turn, the second lane leaving the initiating flank unturned.
    #[new]
    fn new(
        air_record: &Bound<PyAny>,
        composite: &Bound<PyAny>,
        plan: &Bound<PyAny>,
    ) -> PyResult<Self> {
        let course = course(plan)?;
        let controller = controller(composite)?;
        let air = air(air_record)?;
        crate::launch::validate_count(course.drones).map_err(PyValueError::new_err)?;
        validate_neighbors(course.neighbors, controller.radio.slots)
            .map_err(PyValueError::new_err)?;
        if course.drones == 0 || course.seeds == 0 || course.frame_every == 0 {
            return Err(PyValueError::new_err(
                "Invalid flock, seed count, or frame interval",
            ));
        }
        if !course.step_s.is_finite()
            || course.step_s <= 0.0
            || !controller.lag_s.is_finite()
            || controller.lag_s < 0.0
        {
            return Err(PyValueError::new_err(
                "Invalid integrator step or controller lag",
            ));
        }
        let lag = radio::rounded_steps(controller.lag_s / course.step_s)
            .map_err(PyValueError::new_err)?;
        let kept = controller
            .radio
            .history_len(course.drones, lag, course.step_s)
            .map_err(PyValueError::new_err)?;
        let _ = total_history_bytes(
            &controller.radio,
            course.drones,
            kept,
            course.seeds,
            course.turn_deg != 0.0,
        )
        .map_err(PyValueError::new_err)?;
        for name in ["u", "v", "w"] {
            if air.channel(name).is_none() {
                return Err(PyValueError::new_err(format!(
                    "Air is missing the `{name}` channel"
                )));
            }
        }
        if controller.composite.coupling.reads_excess() && air.channel("excess").is_none() {
            return Err(PyValueError::new_err("Air is missing the `excess` channel"));
        }
        let keys = seed_keys(&course);
        let turning: &[bool] = if course.turn_deg == 0.0 {
            &[true]
        } else {
            &[true, false]
        };
        let lanes = turning
            .iter()
            .flat_map(|&turn| keys.iter().map(move |&key| (turn, key)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(turn, key)| Lane::opened(&controller, &course, key, turn))
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            air,
            controller,
            course,
            frame: 0,
            limit: plan.getattr("frames")?.extract()?,
            lanes,
        })
    }

    /// Flies `count` frames from the frame the flights stand at.
    ///
    /// Returns each array of the flock at each frame, by name, laid out as
    /// `(n_lanes, n_seeds, count, n_drones, 3)`.
    fn flown<'py>(&mut self, py: Python<'py>, count: usize) -> PyResult<Bound<'py, PyDict>> {
        type Field = fn(&radio::Swarm) -> &[V3];
        let (air, controller, course) = (&self.air, &self.controller, &self.course);
        let first = self.frame;
        let every = course.frame_every;
        let next_frame = first
            .checked_add(count)
            .filter(|end| {
                end.checked_mul(every)
                    .is_some_and(|steps| u32::try_from(steps).is_ok())
                    && *end <= self.limit
            })
            .ok_or_else(|| PyValueError::new_err("Requested frames exceed the plan"))?;
        let frames = py
            .detach(|| {
                self.lanes
                    .par_iter_mut()
                    .map(|lane| {
                        (0..count)
                            .map(|frame| {
                                for offset in 0..every {
                                    let step = u32::try_from((first + frame) * every + offset)
                                        .expect("validated frame range");
                                    lane.advance(air, controller, course, step)?;
                                }
                                Ok(lane.flock().clone())
                            })
                            .collect::<Result<Vec<_>, &'static str>>()
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(PyValueError::new_err)?;
        self.frame = next_frame;
        let lanes = if course.turn_deg == 0.0 { 1 } else { 2 };
        let shape = [lanes, course.seeds as usize, count, course.drones, 3];
        let laid = PyDict::new(py);
        let fields: [(&str, Field); 5] = [
            ("commands", |flock| &flock.commands),
            ("forces", |flock| &flock.forces),
            ("positions", |flock| &flock.positions),
            ("spins", |flock| &flock.spins),
            ("velocities", |flock| &flock.velocities),
        ];
        for (name, field) in fields {
            let flat: Vec<f32> = frames
                .iter()
                .flat_map(|lane| {
                    lane.iter()
                        .flat_map(|flock| field(flock).iter().flatten().copied())
                })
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
        let seeds = &self.lanes[..self.course.seeds as usize];
        let drones = self.course.drones;
        let laid = PyDict::new(py);
        let initiators: Vec<bool> = seeds
            .iter()
            .flat_map(|lane| lane.turn.initiators.clone())
            .collect();
        let positions: Vec<f32> = seeds
            .iter()
            .flat_map(|lane| {
                lane.turn
                    .positions
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect();
        let reference: Vec<f32> = seeds.iter().flat_map(|lane| lane.turn.reference).collect();
        let step: Vec<i64> = seeds.iter().map(|lane| lane.turn.step).collect();
        laid.set_item(
            "initiators",
            initiators.into_pyarray(py).reshape([seeds.len(), drones])?,
        )?;
        laid.set_item(
            "positions",
            positions
                .into_pyarray(py)
                .reshape([seeds.len(), drones, 3])?,
        )?;
        laid.set_item(
            "reference",
            reference.into_pyarray(py).reshape([seeds.len(), 3])?,
        )?;
        laid.set_item("step", PyArray1::from_vec(py, step))?;
        Ok(laid)
    }
}

/// Computes the mean sky visibility of each cloud in `clouds`, `(...,
/// n_drones, 3)`, one value per cloud.
#[pyfunction]
pub(crate) fn sky_visibility<'py>(
    py: Python<'py>,
    clouds: &Bound<'py, PyArrayDyn<f64>>,
    opacity_scale: f64,
    radius_m: f64,
    rays: &Bound<'py, PyArrayDyn<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = clouds.shape().to_vec();
    if shape.len() < 2 || shape.last() != Some(&3) || !matches!(rays.shape(), [n, 3] if *n > 0) {
        return Err(PyValueError::new_err(
            "Expected clouds (..., drones, 3) and rays (directions, 3)",
        ));
    }
    let drones = shape[shape.len() - 2];
    let count: usize = shape[..shape.len() - 2].iter().product();
    let points = triples(clouds)?;
    let directions = triples(rays)?;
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
pub(crate) fn autocorrelation_s<'py>(
    py: Python<'py>,
    headings: &Bound<'py, PyArrayDyn<f64>>,
    step: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = headings.shape().to_vec();
    if !matches!(shape.as_slice(), [_, frames, drones, 3] if *frames > 0 && *drones > 0) {
        return Err(PyValueError::new_err(
            "Expected headings (seeds, frames, drones, 3) with nonempty frames",
        ));
    }
    let (seeds, per, drones) = (shape[0], shape[1] * shape[2], shape[2]);
    let rows = triples(headings)?;
    let times: Vec<f64> = py.detach(|| {
        (0..seeds)
            .map(|seed| {
                statistics::autocorrelation_s(&rows[seed * per..(seed + 1) * per], drones, step)
            })
            .collect()
    });
    Ok(PyArray1::from_vec(py, times))
}

#[cfg(test)]
mod tests {
    use super::{MAX_TOTAL_HISTORY_BYTES, total_history_bytes, validate_neighbors};
    use crate::radio::{MAX_HISTORY_BYTES, Radio};

    #[test]
    fn neighbors_must_fill_at_least_one_radio_slot() {
        assert!(validate_neighbors(0, 7).is_err());
        assert!(validate_neighbors(1, 7).is_ok());
        assert!(validate_neighbors(7, 7).is_ok());
        assert!(validate_neighbors(8, 7).is_err());
    }

    #[test]
    fn total_history_bytes_enforces_aggregate_cap_and_turn_doubling() {
        let radio = Radio {
            delay_s: 0.0,
            hold_periods: 1,
            loss: 0.0,
            range_m: 10.0,
            rate_hz: 1.0,
            slots: 4,
        };
        let drones = 4;
        let per_step = radio
            .history_bytes(drones, 1)
            .expect("one history step fits inside the per-lane cap");

        // Six lanes (3 seeds with turn-lane doubling) hit MAX_TOTAL_HISTORY_BYTES
        // well before any single lane reaches MAX_HISTORY_BYTES.
        let six_lane_step = 6 * per_step;
        let max_kept_six = MAX_TOTAL_HISTORY_BYTES / six_lane_step;
        let below_lane = max_kept_six * per_step;
        let above_lane = (max_kept_six + 1) * per_step;
        assert!(below_lane <= MAX_HISTORY_BYTES);
        assert!(above_lane <= MAX_HISTORY_BYTES);
        assert!(6 * below_lane <= MAX_TOTAL_HISTORY_BYTES);
        assert!(6 * above_lane > MAX_TOTAL_HISTORY_BYTES);

        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_six, 3, true),
            Ok(6 * below_lane)
        );
        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_six + 1, 3, true),
            Err("Radio history across lanes exceeds allocation capacity")
        );
        // Without turn-lane doubling, 3 lanes stay well below 2 GiB.
        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_six + 1, 3, false),
            Ok(3 * above_lane)
        );

        // At the per-lane cap, 4 lanes fit inside 2 GiB (4 seeds unturned or 2
        // seeds turning), while 5 lanes or 3 turning seeds exceed 2 GiB.
        let max_kept_lane = MAX_HISTORY_BYTES / per_step;
        let per_lane = max_kept_lane * per_step;
        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_lane, 4, false),
            Ok(4 * per_lane)
        );
        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_lane, 2, true),
            Ok(4 * per_lane)
        );
        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_lane, 5, false),
            Err("Radio history across lanes exceeds allocation capacity")
        );
        assert_eq!(
            total_history_bytes(&radio, drones, max_kept_lane, 3, true),
            Err("Radio history across lanes exceeds allocation capacity")
        );
    }
}
