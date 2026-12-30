pub const AIR_DENSITY_KG_M3: f32 = 1.225;
pub const FRONTAL_AREA_M2: f32 = 1.45;
pub const BASE_CD: f32 = 0.82;
/// ~25% aerodynamic drag reduction when the rear DRS flap opens.
pub const DRS_CD_FACTOR: f32 = 0.75;
pub const BASE_CL: f32 = 2.65;
pub const DRS_CL_FACTOR: f32 = 0.86;
pub const FRONT_DOWNFORCE_BIAS: f32 = 0.44;

pub const DAMAGE_FRONT_WING: u16 = 0x01;
pub const DAMAGE_REAR_WING: u16 = 0x02;
pub const DAMAGE_SUSPENSION: u16 = 0x04;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AeroForces {
    pub drag_n: f32,
    pub downforce_n: f32,
    pub front_downforce_n: f32,
    pub rear_downforce_n: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_aero_full(
    speed_mps: f32,
    drs_active: bool,
    damage_flags: u16,
    rho_rel: f32,
    k_df_front: f32,
    k_df_rear: f32,
    extra_drag_cd: f32,
) -> AeroForces {
    let v = speed_mps.max(0.0);
    let rho = (AIR_DENSITY_KG_M3 * rho_rel.clamp(0.55, 1.15)).max(0.5);
    let q = 0.5 * rho * FRONTAL_AREA_M2 * v * v;

    let mut cd = BASE_CD + extra_drag_cd.max(0.0);
    let mut cl_front = BASE_CL * FRONT_DOWNFORCE_BIAS * k_df_front.clamp(0.20, 1.0);
    let mut cl_rear = BASE_CL * (1.0 - FRONT_DOWNFORCE_BIAS) * k_df_rear.clamp(0.20, 1.0);

    if drs_active {
        cd *= DRS_CD_FACTOR;
        cl_rear *= DRS_CL_FACTOR;
    }

    if (damage_flags & DAMAGE_FRONT_WING) != 0 {
        cd *= 1.09;
        cl_front *= 0.65;
    }
    if (damage_flags & DAMAGE_REAR_WING) != 0 {
        cd *= 1.12;
        cl_rear *= 0.60;
    }

    let front_downforce_n = q * cl_front;
    let rear_downforce_n = q * cl_rear;
    AeroForces {
        drag_n: q * cd,
        downforce_n: front_downforce_n + rear_downforce_n,
        front_downforce_n,
        rear_downforce_n,
    }
}

pub fn compute_aero(speed_mps: f32, drs_active: bool, damage_flags: u16) -> AeroForces {
    compute_aero_full(speed_mps, drs_active, damage_flags, 1.0, 1.0, 1.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drs_reduces_drag_and_rear_downforce() {
        let closed = compute_aero(85.0, false, 0);
        let open = compute_aero(85.0, true, 0);
        assert!((open.drag_n / closed.drag_n - DRS_CD_FACTOR).abs() < 1e-4);
        assert!((open.rear_downforce_n / closed.rear_downforce_n - DRS_CL_FACTOR).abs() < 1e-4);
        assert!((open.front_downforce_n - closed.front_downforce_n).abs() < 1e-3);
        assert!(open.drag_n < closed.drag_n * 0.78);
    }

    #[test]
    fn altitude_air_density_scales_drag_and_downforce() {
        let sea = compute_aero_full(85.0, false, 0, 1.0, 1.0, 1.0, 0.0);
        let mex_rho = crate::track::compute_air_density_rel(2240.0);
        let mex = compute_aero_full(85.0, false, 0, mex_rho, 1.0, 1.0, 0.0);
        assert!((mex.downforce_n / sea.downforce_n - mex_rho).abs() < 1e-4);
        assert!((mex.drag_n / sea.drag_n - mex_rho).abs() < 1e-4);
    }
}
