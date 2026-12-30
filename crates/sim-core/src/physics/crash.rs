use crate::telemetry::{ImpactSurface, ImpactTelemetry, ModularPartSlot};

pub const NUM_DAMAGE_ZONES: usize = 14;
pub const ZONE_MONOCOQUE_CORE: usize = 12;
pub const ZONE_POWER_UNIT_GEARBOX: usize = 13;

pub const CRASH_YAW_INERTIA_KG_M2: f32 = 1150.0;
pub const CRASH_SLIDING_MU: f32 = 0.42;
pub const TECPRO_MAX_COMPRESSION_M: f32 = 0.65;
pub const TECPRO_ENERGY_SCALE_J: f32 = 180_000.0;
pub const MAX_IMPACT_G_LOCAL: f32 = 45.0;
pub const MAX_STEERING_PULL_RAD: f32 = 0.18;
pub const WHEEL_LAUNCH_THRESHOLD_MPS: f32 = 9.0;
pub const WHEEL_LAUNCH_MAX_VY_MPS: f32 = 6.2;

/// Exact yield and fracture energy thresholds `(E_yield_j, E_frac_j)` for all 14 structural zones.
pub const ZONE_ENERGY_THRESHOLDS: [(f32, f32); NUM_DAMAGE_ZONES] = [
    (4_000.0, 26_000.0),       // 0: FrontWingMain
    (2_000.0, 11_000.0),       // 1: FrontWingEndplateL
    (2_000.0, 11_000.0),       // 2: FrontWingEndplateR
    (5_000.0, 30_000.0),       // 3: RearWingAssembly
    (6_000.0, 36_000.0),       // 4: SidepodL
    (6_000.0, 36_000.0),       // 5: SidepodR
    (3_000.0, 18_000.0),       // 6: FloorEdgeL
    (3_000.0, 18_000.0),       // 7: FloorEdgeR
    (18_000.0, 65_000.0),      // 8: WheelFL
    (18_000.0, 65_000.0),      // 9: WheelFR
    (20_000.0, 68_000.0),      // 10: WheelRL
    (20_000.0, 68_000.0),      // 11: WheelRR
    (95_000.0, f32::INFINITY), // 12: MonocoqueCore (never fractures)
    (35_000.0, 90_000.0),      // 13: PowerUnitGearbox
];

/// Single-pass energy propagation topology (up to 3 neighbor zones with `alpha_ij` weights).
const PROPAGATION_LINKS: [[(u8, f32); 3]; NUM_DAMAGE_ZONES] = [
    [(1, 0.25), (2, 0.25), (8, 0.14)], // 0: FrontWingMain -> Endplates, WheelFL
    [(0, 0.30), (8, 0.22), (6, 0.10)], // 1: FrontWingEndplateL
    [(0, 0.30), (9, 0.22), (7, 0.10)], // 2: FrontWingEndplateR
    [(13, 0.28), (10, 0.16), (11, 0.16)], // 3: RearWingAssembly -> PU, Rears
    [(6, 0.32), (12, 0.22), (13, 0.18)], // 4: SidepodL -> FloorL, Mono, PU
    [(7, 0.32), (12, 0.22), (13, 0.18)], // 5: SidepodR -> FloorR, Mono, PU
    [(4, 0.26), (10, 0.14), (12, 0.12)], // 6: FloorEdgeL
    [(5, 0.26), (11, 0.14), (12, 0.12)], // 7: FloorEdgeR
    [(0, 0.20), (1, 0.24), (12, 0.18)], // 8: WheelFL
    [(0, 0.20), (2, 0.24), (12, 0.18)], // 9: WheelFR
    [(6, 0.18), (13, 0.24), (3, 0.12)], // 10: WheelRL
    [(7, 0.18), (13, 0.24), (3, 0.12)], // 11: WheelRR
    [(13, 0.20), (4, 0.10), (5, 0.10)], // 12: MonocoqueCore
    [(3, 0.22), (10, 0.14), (11, 0.14)], // 13: PowerUnitGearbox
];

#[inline]
pub const fn surface_stiffness(surface: ImpactSurface) -> f32 {
    match surface {
        ImpactSurface::TecproBarrier => 0.62,
        ImpactSurface::ArmcoBarrier => 0.84,
        ImpactSurface::CarBody => 0.90,
        ImpactSurface::CarWheel => 0.95,
        ImpactSurface::ConcreteBarrier
        | ImpactSurface::Asphalt
        | ImpactSurface::Gravel
        | ImpactSurface::TrackDebris => 1.00,
    }
}

#[inline]
pub fn tecpro_compression_m(energy_j: f32) -> f32 {
    if !energy_j.is_finite() || energy_j <= 0.0 {
        return 0.0;
    }
    (energy_j / TECPRO_ENERGY_SCALE_J).clamp(0.0, TECPRO_MAX_COMPRESSION_M)
}

#[inline]
pub fn wheel_launch_delta_vy(surface: ImpactSurface, normal_speed_mps: f32) -> f32 {
    if !normal_speed_mps.is_finite() {
        return 0.0;
    }
    if surface == ImpactSurface::CarWheel && normal_speed_mps > WHEEL_LAUNCH_THRESHOLD_MPS {
        (0.24 * (normal_speed_mps - 8.5)).clamp(0.0, WHEEL_LAUNCH_MAX_VY_MPS)
    } else {
        0.0
    }
}

#[inline]
pub fn effective_restitution(base_e0: f32, eta_absorb: f32, part_detached: bool) -> f32 {
    let e0 = if base_e0.is_finite() {
        base_e0.clamp(0.0, 1.0)
    } else {
        0.15
    };
    let eta = if eta_absorb.is_finite() {
        eta_absorb.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let e_eff = (e0 * (1.0 - 0.75 * eta)).clamp(0.08_f32.min(e0), e0);
    if part_detached {
        e_eff.min(0.14)
    } else {
        e_eff
    }
}

#[inline]
pub fn contact_torque_delta_omega(r_xy: [f32; 2], impulse_xy: [f32; 2]) -> f32 {
    if !r_xy[0].is_finite()
        || !r_xy[1].is_finite()
        || !impulse_xy[0].is_finite()
        || !impulse_xy[1].is_finite()
    {
        return 0.0;
    }
    let tau_z = r_xy[0] * impulse_xy[1] - r_xy[1] * impulse_xy[0];
    let dw = tau_z / CRASH_YAW_INERTIA_KG_M2;
    if dw.is_finite() {
        dw.clamp(-25.0, 25.0)
    } else {
        0.0
    }
}

#[inline]
pub fn compute_impact_impulses(
    normal_speed: f32,
    tangent_speed: f32,
    reduced_mass: f32,
    e_eff: f32,
) -> (f32, f32) {
    let j_n = ((1.0 + e_eff) * normal_speed.max(0.0) * reduced_mass).clamp(0.0, 220_000.0);
    let max_jt = CRASH_SLIDING_MU * j_n;
    let j_t = (-tangent_speed * reduced_mass).clamp(-max_jt, max_jt);
    (j_n, j_t)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactResolution {
    pub primary_zone: u8,
    pub part_detached: bool,
    pub triggers_wheel_tether: bool,
    pub caused_puncture: bool,
    pub wheel_launch: bool,
    pub wheel_launch_delta_vy: f32,
    pub eta_absorb: f32,
    pub effective_restitution: f32,
    pub tecpro_comp_m: f32,
    pub shard_count: u8,
    pub leaked_coolant: bool,
    pub damaged_pu: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructuralDamageState {
    pub health: [f32; NUM_DAMAGE_ZONES],
    pub k_df_front: f32,
    pub k_df_rear: f32,
    pub extra_drag_cd: f32,
    pub tyre_wear_mul: f32,
    pub engine_power_mul: f32,
    pub radiator_leak: f32,
    pub pu_damage: f32,
    pub cooling_penalty: f32,
    pub puncture_growth_per_sec: [f32; 4],
    pub wheel_launch_vy: f32,
    pub height_offset_m: f32,
    pub coolant_temp_offset_c: f32,
}

impl Default for StructuralDamageState {
    fn default() -> Self {
        Self::new()
    }
}

impl StructuralDamageState {
    pub fn new() -> Self {
        Self {
            health: [1.0; NUM_DAMAGE_ZONES],
            k_df_front: 1.0,
            k_df_rear: 1.0,
            extra_drag_cd: 0.0,
            tyre_wear_mul: 1.0,
            engine_power_mul: 1.0,
            radiator_leak: 0.0,
            pu_damage: 0.0,
            cooling_penalty: 1.0,
            puncture_growth_per_sec: [0.0; 4],
            wheel_launch_vy: 0.0,
            height_offset_m: 0.0,
            coolant_temp_offset_c: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_impact(
        &mut self,
        telemetry: &mut ImpactTelemetry,
        primary_zone: usize,
        raw_energy_j: f32,
        surface: ImpactSurface,
        normal_speed_mps: f32,
        base_restitution: f32,
        air_density_cooling_factor: f32,
    ) -> ImpactResolution {
        let z = primary_zone.min(NUM_DAMAGE_ZONES - 1);
        let safe_energy = if raw_energy_j.is_finite() {
            raw_energy_j.max(0.0)
        } else {
            0.0
        };
        let safe_speed = if normal_speed_mps.is_finite() {
            normal_speed_mps.max(0.0)
        } else {
            0.0
        };
        let safe_e0 = if base_restitution.is_finite() {
            base_restitution.clamp(0.0, 1.0)
        } else {
            0.15
        };
        let safe_cool = if air_density_cooling_factor.is_finite() {
            air_density_cooling_factor.clamp(0.65, 1.05)
        } else {
            1.0
        };
        let eta_surf = surface_stiffness(surface);
        let scaled_energy = safe_energy * eta_surf;
        let tecpro_comp_m = if surface == ImpactSurface::TecproBarrier {
            tecpro_compression_m(safe_energy)
        } else {
            0.0
        };

        let mut absorbed_ratio = 0.0_f32;
        let mut part_detached = false;
        let mut triggers_wheel_tether = false;
        let mut caused_puncture = false;

        // Primary zone damage
        absorbed_ratio += self.damage_zone(
            telemetry,
            z,
            scaled_energy,
            &mut part_detached,
            &mut triggers_wheel_tether,
            &mut caused_puncture,
        );

        // Single-pass stress propagation to up to 3 neighbor zones
        let links = PROPAGATION_LINKS[z];
        for (nbr_idx, alpha) in links {
            let prop_e = scaled_energy * alpha;
            if prop_e > 150.0 {
                absorbed_ratio += 0.35
                    * self.damage_zone(
                        telemetry,
                        nbr_idx as usize,
                        prop_e,
                        &mut part_detached,
                        &mut triggers_wheel_tether,
                        &mut caused_puncture,
                    );
            }
        }

        let eta_absorb = absorbed_ratio.clamp(0.0, 1.0);
        let e_eff = effective_restitution(safe_e0, eta_absorb, part_detached);

        // Wheel-to-wheel launch impulse
        let launch_dv = wheel_launch_delta_vy(surface, safe_speed);
        if launch_dv > 0.0 {
            self.wheel_launch_vy = self.wheel_launch_vy.max(launch_dv);
        }

        self.recompute_degradation(telemetry, safe_cool);

        let shard_count = if part_detached {
            (scaled_energy / 8_000.0).clamp(2.0, 10.0) as u8
        } else if eta_absorb > 0.2 {
            (scaled_energy / 16_000.0).clamp(1.0, 4.0) as u8
        } else {
            0
        };

        ImpactResolution {
            primary_zone: z as u8,
            part_detached,
            triggers_wheel_tether,
            caused_puncture,
            wheel_launch: launch_dv > 0.0,
            wheel_launch_delta_vy: launch_dv,
            eta_absorb,
            effective_restitution: e_eff,
            tecpro_comp_m,
            shard_count,
            leaked_coolant: self.radiator_leak > 0.05,
            damaged_pu: self.pu_damage > 0.05,
        }
    }

    fn damage_zone(
        &mut self,
        telemetry: &mut ImpactTelemetry,
        z: usize,
        energy_j: f32,
        part_detached: &mut bool,
        triggers_wheel_tether: &mut bool,
        caused_puncture: &mut bool,
    ) -> f32 {
        let (e_yield, e_frac) = ZONE_ENERGY_THRESHOLDS[z];
        if energy_j <= e_yield {
            return 0.0;
        }
        let excess = energy_j - e_yield;
        let span = if e_frac.is_finite() {
            (e_frac - e_yield).max(1.0)
        } else {
            160_000.0
        };
        let loss = (excess / span).clamp(0.0, 1.0);
        let prev_h = self.health[z];
        let next_h = if z == ZONE_MONOCOQUE_CORE {
            (prev_h - loss).max(0.15)
        } else {
            (prev_h - loss).max(0.0)
        };
        self.health[z] = next_h;
        let deform = 1.0 - next_h;

        match z {
            0..=7 => {
                // CFRP blendshape mapping
                match z {
                    0..=2 => telemetry.blendshapes[0] = telemetry.blendshapes[0].max(deform),
                    4 | 6 => telemetry.blendshapes[1] = telemetry.blendshapes[1].max(deform),
                    5 | 7 => telemetry.blendshapes[2] = telemetry.blendshapes[2].max(deform),
                    3 => telemetry.blendshapes[3] = telemetry.blendshapes[3].max(deform),
                    _ => {}
                }
                if prev_h > 0.0 && next_h <= 0.0 {
                    if let Some(slot) = ModularPartSlot::from_u8(z as u8) {
                        telemetry.detached_parts_mask |= slot.mask_bit();
                    }
                    *part_detached = true;
                }
            }
            8..=11 => {
                // Suspension bend & wheel tether on fracture
                let w = z - 8;
                let s_side = if w.is_multiple_of(2) {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let psi = 1.0 - next_h;
                telemetry.wheel_camber_offset_rad[w] = s_side * 0.14 * psi;
                telemetry.wheel_toe_offset_rad[w] = s_side * 0.08 * psi;
                if prev_h > 0.0 && next_h <= 0.0 {
                    telemetry.tethered_wheels_mask |= 1 << w;
                    telemetry.active_puncture_mask |= 1 << w;
                    telemetry.wheel_puncture_severity[w] = 255;
                    *triggers_wheel_tether = true;
                    *caused_puncture = true;
                } else if psi > 0.55 && (telemetry.active_puncture_mask & (1 << w)) == 0 {
                    telemetry.active_puncture_mask |= 1 << w;
                    telemetry.wheel_puncture_severity[w] =
                        telemetry.wheel_puncture_severity[w].max(60);
                    self.puncture_growth_per_sec[w] = 3.2;
                    *caused_puncture = true;
                }
            }
            ZONE_MONOCOQUE_CORE => {}
            ZONE_POWER_UNIT_GEARBOX => {
                self.pu_damage = (1.0 - next_h).clamp(0.0, 1.0);
            }
            _ => {}
        }

        (prev_h - next_h).max(0.0)
    }

    pub fn recompute_degradation(
        &mut self,
        telemetry: &mut ImpactTelemetry,
        air_density_cooling_factor: f32,
    ) {
        let theta_fl = telemetry.wheel_toe_offset_rad[0];
        let theta_fr = telemetry.wheel_toe_offset_rad[1];
        telemetry.steering_pull_rad =
            (0.65 * (theta_fl + theta_fr)).clamp(-MAX_STEERING_PULL_RAD, MAX_STEERING_PULL_RAD);

        // Asymmetric downforce loss & drag penalty
        let fw_loss = (1.0 - self.health[0]) * 0.42
            + (1.0 - self.health[1]) * 0.11
            + (1.0 - self.health[2]) * 0.11
            + (1.0 - self.health[6]) * 0.10
            + (1.0 - self.health[7]) * 0.10;
        let rw_loss = (1.0 - self.health[3]) * 0.55
            + (1.0 - self.health[6]) * 0.10
            + (1.0 - self.health[7]) * 0.10;
        self.k_df_front = (1.0 - fw_loss).clamp(0.25, 1.0);
        self.k_df_rear = (1.0 - rw_loss).clamp(0.28, 1.0);
        self.extra_drag_cd = (fw_loss + rw_loss) * 0.18;

        // Suspension bend elevates tyre wear multiplier
        let susp_dmg = ((1.0 - self.health[8])
            + (1.0 - self.health[9])
            + (1.0 - self.health[10])
            + (1.0 - self.health[11]))
            * 0.25;
        self.tyre_wear_mul = (1.0 + susp_dmg * 1.4).clamp(1.0, 2.8);

        // Sidepod radiator leak -> coolant smoke & cooling penalty scaled by rho_rel^0.75
        let sidepod_dmg = ((1.0 - self.health[4]) + (1.0 - self.health[5])) * 0.5;
        self.radiator_leak = sidepod_dmg.clamp(0.0, 1.0);
        telemetry.coolant_smoke_intensity = self.radiator_leak;
        let rho_cool = if air_density_cooling_factor.is_finite() {
            air_density_cooling_factor.clamp(0.65, 1.05)
        } else {
            1.0
        };
        self.cooling_penalty = (1.0 - 0.55 * self.radiator_leak) * rho_cool;

        // Power unit / gearbox damage -> oil smoke & up to 45% power cut
        self.pu_damage = (1.0 - self.health[ZONE_POWER_UNIT_GEARBOX]).clamp(0.0, 1.0);
        telemetry.oil_smoke_intensity = self.pu_damage;
        self.engine_power_mul = (1.0 - 0.45 * self.pu_damage).clamp(0.55, 1.0);
    }

    /// Pit nose change: repairs zones `0..=2` and resets front punctures ONLY.
    /// Does NOT repair bent suspension (`8..=11`) or radiator/oil leaks (`4..=5`, `13`).
    pub fn repair_nose_only(&mut self, telemetry: &mut ImpactTelemetry) -> u16 {
        let mask = ModularPartSlot::FrontWingMain.mask_bit()
            | ModularPartSlot::FrontWingEndplateL.mask_bit()
            | ModularPartSlot::FrontWingEndplateR.mask_bit();
        self.health[0] = 1.0;
        self.health[1] = 1.0;
        self.health[2] = 1.0;
        telemetry.detached_parts_mask &= !mask;
        telemetry.blendshapes[0] = 0.0;
        // Reset active punctures on nose/tyre service while leaving bent wishbones intact.
        telemetry.active_puncture_mask &= !0b0011;
        telemetry.wheel_puncture_severity[0] = 0;
        telemetry.wheel_puncture_severity[1] = 0;
        self.puncture_growth_per_sec[0] = 0.0;
        self.puncture_growth_per_sec[1] = 0.0;
        self.recompute_degradation(telemetry, 1.0);
        mask
    }

    /// Steps slow punctures, wheel-launch ballistic height, and radiator heat buildup.
    pub fn step_ongoing(
        &mut self,
        telemetry: &mut ImpactTelemetry,
        dt: f32,
        speed_mps: f32,
        air_density_cooling_factor: f32,
    ) {
        if self.wheel_launch_vy > 0.0 || self.height_offset_m > 0.0 {
            self.wheel_launch_vy -= 9.81 * dt;
            self.height_offset_m += self.wheel_launch_vy * dt;
            if self.height_offset_m <= 0.0 {
                self.height_offset_m = 0.0;
                self.wheel_launch_vy = 0.0;
            }
        }

        let speed_factor = (speed_mps / 65.0).clamp(0.1, 1.5);
        for w in 0..4 {
            if (telemetry.active_puncture_mask & (1 << w)) != 0
                && telemetry.wheel_puncture_severity[w] < 255
                && self.puncture_growth_per_sec[w] > 0.0
            {
                let inc = (self.puncture_growth_per_sec[w] * speed_factor * dt).max(0.0);
                let next = (telemetry.wheel_puncture_severity[w] as f32 + inc).min(255.0) as u8;
                telemetry.wheel_puncture_severity[w] = next;
                if next == 255 {
                    telemetry.floor_scrape_intensity = telemetry.floor_scrape_intensity.max(0.85);
                }
            }
        }

        if self.radiator_leak > 0.05 {
            let cool = if air_density_cooling_factor.is_finite() {
                air_density_cooling_factor.max(0.5)
            } else {
                1.0
            };
            let heat_rate = self.radiator_leak * 2.8 / cool;
            self.coolant_temp_offset_c =
                (self.coolant_temp_offset_c + heat_rate * dt).clamp(0.0, 55.0);
        }
    }

    pub fn worst_puncture_grip_multiplier(&self, telemetry: &ImpactTelemetry) -> f32 {
        let mut worst_sev = 0_u8;
        for w in 0..4 {
            if (telemetry.active_puncture_mask & (1 << w)) != 0 {
                worst_sev = worst_sev.max(telemetry.wheel_puncture_severity[w]);
            }
        }
        if worst_sev == 0 {
            1.0
        } else if worst_sev == 255 {
            0.30 // -70% grip on sudden blowout
        } else {
            1.0 - 0.55 * (worst_sev as f32 / 255.0)
        }
    }
}
