from core.effects.sdk import params_types, effects_utils, actions_types
import numpy as np
import math

# Lens Flare: a flare placed at a point you drag in the viewport.
# Four parts, each with its own switch: Glow, Streak, Rays, Ghosts.

# 1. Describe the effect and its parameters
def params_setup():
    light_position = params_types.create_point_2d("Light Position", [0.3, 0.3])                 # 0
    brightness = params_types.create_slider_1v("Brightness", 1.0, [0], step=0.01)                # 1
    color = params_types.create_color_picker("Color", [1.0, 0.85, 0.6, 1.0])                     # 2

    glow = params_types.create_check_box("Glow", 1)                                              # 3
    glow_size = params_types.create_slider_1v("Glow Size", 150, [0], step=1)                     # 4, pixels
    glow_intensity = params_types.create_slider_1v("Glow Intensity", 1.0, [0], step=0.01)        # 5

    streak = params_types.create_check_box("Streak", 1)                                          # 6
    streak_length = params_types.create_slider_1v("Streak Length", 800, [0], step=1)             # 7, pixels
    streak_thickness = params_types.create_slider_1v("Streak Thickness", 4, [0], step=0.1)       # 8, pixels
    streak_intensity = params_types.create_slider_1v("Streak Intensity", 0.6, [0], step=0.01)    # 9

    rays = params_types.create_check_box("Rays", 1)                                              # 10
    ray_count = params_types.create_slider_1v("Ray Count", 6, [2, 32], step=1)                   # 11
    ray_length = params_types.create_slider_1v("Ray Length", 300, [0], step=1)                   # 12, pixels
    ray_intensity = params_types.create_slider_1v("Ray Intensity", 0.4, [0], step=0.01)          # 13
    ray_angle = params_types.create_slider_1v("Ray Angle", 0, [0, 360], step=0.1)                # 14, degrees

    ghosts = params_types.create_check_box("Ghosts", 1)                                          # 15
    ghost_count = params_types.create_slider_1v("Ghost Count", 5, [1, 8], step=1)                # 16
    ghost_size = params_types.create_slider_1v("Ghost Size", 40, [0], step=1)                    # 17, pixels
    ghost_spread = params_types.create_slider_1v("Ghost Spread", 1.0, [0, 2], step=0.01)         # 18
    ghost_intensity = params_types.create_slider_1v("Ghost Intensity", 0.3, [0], step=0.01)      # 19

    mix = params_types.create_slider_1v("Mix", 1.0, [0, 1], step=0.01)                           # 20

    parameters = [
        light_position, brightness, color,
        glow, glow_size, glow_intensity,
        streak, streak_length, streak_thickness, streak_intensity,
        rays, ray_count, ray_length, ray_intensity, ray_angle,
        ghosts, ghost_count, ghost_size, ghost_spread, ghost_intensity,
        mix,
    ]

    actions = [
        actions_types.create_show_or_hide_action(3, "value == 1", [4, 5]),            # Glow controls
        actions_types.create_show_or_hide_action(6, "value == 1", [7, 8, 9]),         # Streak controls
        actions_types.create_show_or_hide_action(10, "value == 1", [11, 12, 13, 14]), # Ray controls
        actions_types.create_show_or_hide_action(15, "value == 1", [16, 17, 18, 19]), # Ghost controls
    ]

    return params_types.create_effect_setup("Plugins", "Lens Flare", parameters, actions)

# 2. The shader, run once per pixel on the graphics card
LENS_FLARE_SHADER = """
struct Params {
    light: vec2<f32>,
    center: vec2<f32>,
    color: vec4<f32>,
    brightness: f32,
    glow_on: i32,
    glow_size: f32,
    glow_intensity: f32,
    streak_on: i32,
    streak_length: f32,
    streak_thickness: f32,
    streak_intensity: f32,
    rays_on: i32,
    ray_count: f32,
    ray_length: f32,
    ray_intensity: f32,
    ray_angle: f32,
    ghosts_on: i32,
    ghost_count: i32,
    ghost_size: f32,
    ghost_spread: f32,
    ghost_intensity: f32,
    mix_amount: f32
};
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<uniform> p: Params;

// Repeatable pseudo-random number from 0 to 1
fn hash(n: f32) -> f32 {
    return fract(sin(n * 12.9898) * 43758.5453);
}

@compute @workgroup_size(auto)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pos = vec2<f32>(f32(pixel_x) + 0.5, f32(pixel_y) + 0.5);
    let delta = pos - p.light;
    let d = length(delta);
    var flare = vec3<f32>(0.0, 0.0, 0.0);

    // Glow: a bright core plus a wide soft halo
    if (p.glow_on != 0) {
        let s = max(p.glow_size, 1e-3);
        let r = d / s;
        let core = exp(-r * r * 4.0);
        let halo = 0.25 / (1.0 + r * r);
        flare += p.color.rgb * (core + halo) * p.glow_intensity;
    }

    // Streak: a thin horizontal line through the light
    if (p.streak_on != 0) {
        let len = max(p.streak_length, 1e-3);
        let thick = max(p.streak_thickness, 1e-3);
        let along = max(1.0 - abs(delta.x) / len, 0.0);
        let across = abs(delta.y) / thick;
        let streak = along * along * exp(-across * across);
        flare += p.color.rgb * vec3<f32>(0.8, 0.9, 1.0) * streak * p.streak_intensity;
    }

    // Rays: a starburst of thin spikes fading with distance
    if (p.rays_on != 0) {
        let len = max(p.ray_length, 1e-3);
        let a = atan2(delta.y, delta.x) - p.ray_angle;
        let spike = pow(max(cos(a * p.ray_count), 0.0), 80.0);
        let fade = exp(-3.0 * d / len);
        let near = smoothstep(0.0, 3.0, d);   // Avoids a hard point at the very center
        flare += p.color.rgb * spike * fade * near * p.ray_intensity;
    }

    // Ghosts: soft discs with a brighter rim, spaced along the line from the light through the frame center
    if (p.ghosts_on != 0) {
        let axis = p.center - p.light;
        for (var k = 0; k < p.ghost_count; k++) {
            let fk = f32(k);
            let t = p.ghost_spread * (0.5 + fk * 0.4 + hash(fk + 1.0) * 0.2);
            let gpos = p.light + axis * (1.0 + t);
            let gsize = max(p.ghost_size * (0.5 + hash(fk + 7.0) * 1.2), 1e-3);
            let r = distance(pos, gpos) / gsize;
            let disc = 1.0 - smoothstep(0.85, 1.0, r);
            let rim = 0.35 + 0.65 * smoothstep(0.6, 1.0, r);
            let tint = mix(vec3<f32>(1.0, 0.8, 0.6), vec3<f32>(0.6, 0.8, 1.0), hash(fk + 3.0));
            flare += p.color.rgb * tint * disc * rim * p.ghost_intensity;
        }
    }

    let add = max(flare, vec3<f32>(0.0, 0.0, 0.0)) * p.brightness * p.mix_amount;
    data[i]      = data[i] + add.x;
    data[i + 1u] = data[i + 1u] + add.y;
    data[i + 2u] = data[i + 2u] + add.z;
}
"""

# 3. Process the image, on every frame
def render_gpu(params, data):
    (img, light_position, brightness, color,
     glow, glow_size, glow_intensity,
     streak, streak_length, streak_thickness, streak_intensity,
     rays, ray_count, ray_length, ray_intensity, ray_angle,
     ghosts, ghost_count, ghost_size, ghost_spread, ghost_intensity,
     mix) = effects_utils.get_effect_data(params, data)

    # Nothing to draw: skip the GPU pass
    if mix <= 0 or brightness <= 0 or not (glow or streak or rays or ghosts):
        return

    down_sampling = effects_utils.get_down_sampling_factor(data)
    light = effects_utils.get_point_in_pixels(data, light_position)
    center = effects_utils.get_point_in_pixels(data, [0.5, 0.5])

    effects_utils.apply_shader(LENS_FLARE_SHADER, img, params={      # Order of the Params struct
        "light": np.array([light[0], light[1]], dtype=np.float32),
        "center": np.array([center[0], center[1]], dtype=np.float32),
        "color": np.array(color, dtype=np.float32),
        "brightness": np.float32(brightness),
        "glow_on": int(glow),
        "glow_size": np.float32(glow_size / down_sampling),
        "glow_intensity": np.float32(glow_intensity),
        "streak_on": int(streak),
        "streak_length": np.float32(streak_length / down_sampling),
        "streak_thickness": np.float32(streak_thickness / down_sampling),
        "streak_intensity": np.float32(streak_intensity),
        "rays_on": int(rays),
        "ray_count": np.float32(int(round(ray_count))),
        "ray_length": np.float32(ray_length / down_sampling),
        "ray_intensity": np.float32(ray_intensity),
        "ray_angle": np.float32(math.radians(ray_angle)),
        "ghosts_on": int(ghosts),
        "ghost_count": int(round(ghost_count)),
        "ghost_size": np.float32(ghost_size / down_sampling),
        "ghost_spread": np.float32(ghost_spread),
        "ghost_intensity": np.float32(ghost_intensity),
        "mix_amount": np.float32(mix),
    })
