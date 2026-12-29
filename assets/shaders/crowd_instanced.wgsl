#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
    forward_io::{Vertex, VertexOutput},
}

struct CrowdAnimUniform {
    elapsed_time: f32,
    hype_level: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(2) @binding(100)
var<uniform> crowd_anim: CrowdAnimUniform;

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
#ifdef VERTEX_POSITIONS
    var local_pos = vertex.position;
#else
    var local_pos = vec3<f32>(0.0);
#endif

#ifdef VERTEX_COLORS
    let phase = vertex.color.r * 6.2831853;
    let vertical_weight = vertex.color.g;
#else
    let phase = 0.0;
    let vertical_weight = 0.0;
#endif

    let amp = mix(0.05, 0.24, clamp(crowd_anim.hype_level, 0.0, 1.0));
    let speed = mix(2.2, 6.8, clamp(crowd_anim.hype_level, 0.0, 1.0));
    local_pos.y += abs(sin(crowd_anim.elapsed_time * speed + phase)) * vertical_weight * amp;

    var world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(local_pos, 1.0));
    out.position = position_world_to_clip(out.world_position.xyz);

#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(vertex.normal, vertex.instance_index);
#else
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
#endif
#ifdef VERTEX_UVS_A
    out.uv = vertex.uv;
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = vertex.uv_b;
#endif
#ifdef VERTEX_TANGENTS
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(world_from_local, vertex.tangent, vertex.instance_index);
#endif
#ifdef VERTEX_COLORS
    out.color = vertex.color;
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex.instance_index;
#endif
    return out;
}
