#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
}

#ifdef PREPASS_PIPELINE
#import bevy_pbr::{
    prepass_io::{VertexOutput, FragmentOutput},
    pbr_deferred_functions::deferred_output,
}
#else
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}
#endif

struct AsphaltWeatherUniform {
    track_wetness: f32,
    drying_line_progress: f32,
    rubber_level: f32,
    rain_intensity: f32,
    elapsed_time: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(2) @binding(100)
var<uniform> weather: AsphaltWeatherUniform;

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn rain_ripple_normal(world_xz: vec2<f32>, time_s: f32, intensity: f32) -> vec2<f32> {
    let grid = world_xz * 1.45;
    let cell = floor(grid);
    let local = fract(grid) - vec2<f32>(0.5, 0.5);
    let seed = hash21(cell);
    let phase = fract(time_s * 1.6 + seed * 6.2831);
    let dist = length(local);
    let ring = sin((dist - phase * 0.45) * 42.0) * exp(-dist * 5.2) * (1.0 - phase);
    let dir = normalize(local + vec2<f32>(0.0001, 0.0001));
    return dir * ring * intensity * 0.18;
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

#ifdef VERTEX_COLORS
    let vcol = in.color;
#else
    let vcol = vec4<f32>(0.5, 0.25, 0.1, 0.5);
#endif

    let racing_line = clamp(vcol.r, 0.0, 1.0);
    let puddle_basin = clamp(vcol.g, 0.0, 1.0);
    let edge_wear = clamp(vcol.b, 0.0, 1.0);
    let macro_variation = clamp(vcol.a, 0.0, 1.0);

    let dry_factor = racing_line * weather.drying_line_progress * 0.75;
    let local_wetness = clamp(weather.track_wetness - dry_factor, 0.0, 1.0);
    let puddle_mask = smoothstep(1.0 - local_wetness, 1.14 - local_wetness, puddle_basin);

    let rubber_mask = clamp(racing_line * weather.rubber_level, 0.0, 1.0);
    let grain = hash21(floor(in.world_position.xz * 28.0)) * 0.05 - 0.025;

    var base_rgb = pbr_input.material.base_color.rgb;
    base_rgb *= mix(0.92, 1.08, macro_variation) + grain;
    base_rgb = mix(base_rgb, base_rgb * 1.18 + vec3<f32>(0.02, 0.02, 0.018), edge_wear * 0.45);
    base_rgb = mix(base_rgb, base_rgb * 0.82, rubber_mask);
    base_rgb = mix(base_rgb, base_rgb * 0.65, local_wetness);
    pbr_input.material.base_color = vec4<f32>(base_rgb, pbr_input.material.base_color.a);

    // Tiered roughness: 0.84 dry -> 0.62 rubbered -> 0.28 damp -> 0.04 standing puddle.
    var rough = mix(0.84, 0.62, rubber_mask);
    rough = mix(rough, 0.28, smoothstep(0.05, 0.65, local_wetness));
    rough = mix(rough, 0.04, puddle_mask);
    pbr_input.material.perceptual_roughness = clamp(rough, 0.04, 0.96);
    pbr_input.material.reflectance = mix(0.38, 0.78, max(local_wetness * 0.6, puddle_mask));

    if (puddle_mask > 0.02) {
        var puddle_n = vec3<f32>(0.0, 1.0, 0.0);
        if (weather.rain_intensity > 0.05) {
            let ripple = rain_ripple_normal(in.world_position.xz, weather.elapsed_time, weather.rain_intensity);
            puddle_n = normalize(vec3<f32>(ripple.x, 1.0, ripple.y));
        }
        pbr_input.N = normalize(mix(pbr_input.N, puddle_n, puddle_mask * 0.92));
    }

    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

#ifdef PREPASS_PIPELINE
    let out = deferred_output(in, pbr_input);
#else
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
#endif
    return out;
}
