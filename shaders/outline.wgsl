// Ink outline + distance haze, blended over the finished colour pass.
//
// The main pass writes *linear* view depth (see vs_terrain_mesh), so 1/z is
// affine across any flat triangle in screen space. Its discrete Laplacian
// is ~0 inside faces and spikes at silhouettes and convex creases; keeping
// only the side nearer the camera gives one-pixel lines on the foreground
// object. Only g_camera/g_cyl/g_depth are read, all in the fragment stage.

struct CameraParams {
    pos: vec3f,
    rot: vec4f,
    half_plane: vec2f,
    clip_near: f32,
    clip_far: f32,
}
var<uniform> g_camera: CameraParams;
// Declared as a float texture: naga's GLSL backend cannot `textureLoad`
// a texture_depth_2d, while texelFetch on a plain sampler2D reads depth.
var g_depth: texture_2d<f32>;

const INK: vec3f = vec3f(0.10, 0.07, 0.12);

@vertex
fn vs_outline(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let ic = vec2<u32>(vi & 1u, (vi & 2u) >> 1u);
    return vec4f(4.0 * vec2f(ic) - 1.0, 0.0, 1.0);
}

fn view_z(p: vec2i, size: vec2i) -> f32 {
    let d = textureLoad(g_depth, clamp(p, vec2i(0), size - 1), 0).r;
    return mix(g_camera.clip_near, g_camera.clip_far, d);
}

@fragment
fn fs_outline(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(g_depth, 0));
    let p = vec2i(frag.xy);
    let z = view_z(p, size);
    // 8-neighbour Laplacian of 1/z; diagonals weigh half (a 3x3 kernel).
    var sum = 0.0;
    var nearest = z;
    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let w = select(0.5, 1.0, dx == 0 || dy == 0);
            let zn = view_z(p + vec2i(dx, dy), size);
            nearest = min(nearest, zn);
            sum += select(w / zn, 0.0, dx == 0 && dy == 0);
        }
    }
    // > 0 when this pixel is nearer than its neighbours on average.
    let lap = (6.0 / z - sum) * z;
    let far = g_camera.clip_far;
    // Big depth jumps also ink the far side, doubling silhouettes against
    // the sky or distant ground while creases stay one pixel.
    let edge = max(smoothstep(0.03, 0.09, lap), smoothstep(0.4, 0.8, -lap));
    let ink = edge * (1.0 - smoothstep(0.35 * far, 0.8 * far, nearest));
    // Sky pixels sit at the far plane: no haze, only the terrain's rim ink.
    let is_sky = z >= 0.999 * far;
    let lava = g_cyl.world == WORLD_LAVA;
    let haze_amount = select(0.45, 0.75, lava);
    let haze_start = select(0.1, 0.03, lava);
    let haze = select(haze_amount * smoothstep(haze_start * far, 0.8 * far, z), 0.0, is_sky);
    // Composite haze, then ink, as one straight-alpha blend.
    let a = 1.0 - (1.0 - haze) * (1.0 - ink);
    let rgb = (srgb(world_haze(g_camera.pos)) * haze * (1.0 - ink) + srgb(INK) * ink) / max(a, 1e-4);
    return vec4f(tone(rgb), a);
}
