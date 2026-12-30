#import bevy_ui::ui_vertex_output::UiVertexOutput

struct VisorRainUniform {
    rain_intensity: f32,
    spray_exposure: f32,
    speed_norm: f32,
    lateral_g: f32,
    elapsed_time: f32,
    sun_elevation: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(1) @binding(0)
var<uniform> visor: VisorRainUniform;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn droplet_layer(uv: vec2<f32>, grid_scale: f32, speed_sweep: f32, t: f32) -> f32 {
    let center_vec = uv - vec2<f32>(0.5, 0.5);
    let radial_dir = normalize(center_vec + vec2<f32>(0.0001, 0.0001));
    let aero_uv = uv - radial_dir * (t * speed_sweep * (0.15 + length(center_vec)));
    let skewed = vec2<f32>(aero_uv.x + visor.lateral_g * 0.04 * (uv.y - 0.5), aero_uv.y);
    let cell = floor(skewed * grid_scale);
    let local = fract(skewed * grid_scale) - 0.5;
    let seed = hash21(cell);
    let offset = vec2<f32>(fract(seed * 17.3) - 0.5, fract(seed * 31.7) - 0.5) * 0.35;
    let dist = length(local - offset);
    let radius = 0.09 + 0.10 * fract(seed * 7.1);
    let mask = smoothstep(radius, radius * 0.35, dist);
    // Meniscus / specular highlight rim on droplet top edge.
    let rim = smoothstep(radius * 0.55, radius * 0.92, dist) * (1.0 - smoothstep(radius * 0.92, radius * 1.15, dist));
    return mask * 0.55 + rim * 0.85;
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let wet = clamp(visor.rain_intensity + visor.spray_exposure, 0.0, 1.0);
    if (wet < 0.02) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let uv = in.uv;
    let center_dist = length((uv - vec2<f32>(0.5, 0.52)) * vec2<f32>(1.15, 1.45));
    // Clear Center Sight Cone: suppress 85% of droplet density in center viewport.
    let clear_cone = mix(0.15, 1.0, smoothstep(0.18, 0.58, center_dist));

    let sweep = 0.12 + 0.55 * clamp(visor.speed_norm, 0.0, 1.0);
    let l1 = droplet_layer(uv, 18.0, sweep, visor.elapsed_time);
    let l2 = droplet_layer(uv + vec2<f32>(0.37, 0.61), 31.0, sweep * 1.35, visor.elapsed_time * 1.1);
    let drops = clamp((l1 * 0.65 + l2 * 0.45) * wet * clear_cone, 0.0, 1.0);

    let day_spec = clamp(0.45 + visor.sun_elevation * 0.015, 0.30, 1.0);
    let tint = mix(vec3<f32>(0.55, 0.64, 0.78), vec3<f32>(0.92, 0.96, 1.0), day_spec);
    return vec4<f32>(tint, drops * 0.42);
}
