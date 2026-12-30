pub mod aero;
pub mod crash;
pub mod vehicle;

pub const FIXED_DT: f32 = 1.0 / 60.0;
/// 4 internal sub-steps per 60 Hz tick (240 Hz effective integration).
pub const SUBSTEPS: u32 = 4;
pub const SUBSTEP_DT: f32 = FIXED_DT / SUBSTEPS as f32;

pub use aero::{
    compute_aero, compute_aero_full, AeroForces, AIR_DENSITY_KG_M3, BASE_CD, BASE_CL,
    DAMAGE_FRONT_WING, DAMAGE_REAR_WING, DAMAGE_SUSPENSION, DRS_CD_FACTOR, DRS_CL_FACTOR,
    FRONTAL_AREA_M2,
};
pub use crash::{
    compute_impact_impulses, contact_torque_delta_omega, effective_restitution, surface_stiffness,
    tecpro_compression_m, wheel_launch_delta_vy, ImpactResolution, StructuralDamageState,
    CRASH_SLIDING_MU, CRASH_YAW_INERTIA_KG_M2, MAX_IMPACT_G_LOCAL, MAX_STEERING_PULL_RAD,
    NUM_DAMAGE_ZONES, ZONE_ENERGY_THRESHOLDS, ZONE_MONOCOQUE_CORE, ZONE_POWER_UNIT_GEARBOX,
};
pub use vehicle::{
    wrap_pi, CarAction, SubstepEnvModifiers, SubstepMetrics, VehicleState, ACT_DIM, BASE_MASS_KG,
    CAR_HALF_LENGTH, CAR_HALF_WIDTH, DEFAULT_FUEL_KG,
};
