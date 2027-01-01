// Shared declarations prepended into every WGSL shader by Render::load_shader.
// Keep this to declarations that every consumer is happy to inherit: constants,
// pure helpers, and bindings that *every* pipeline includes (g_cyl is the only
// such binding right now — shadow + main pipelines all bind it). Anything used
// by only some pipelines (g_camera, g_environment, g_shadow, …) stays local to
// the shader files that need it, otherwise pipelines that don't bind it will
// fail to validate.

const PI: f32 = 3.1415926;
const TAU: f32 = 6.2831853;
// Sized several R16Float quantisation steps above zero (the step near 1.0
// is ~5e-4, half of the old 0.001 bias) so half-float rounding in the
// shadow target can not read as self-shadowing on any backend.
const SHADOW_BIAS: f32 = 0.004;
// 0.0 = pure white ambient (env map ignored); 1.0 = pure env map. In between
// mixes the two: 0.5 takes half the directional colour from the env map and
// half from neutral white, which avoids the whole scene turning a single tint.
const ENV_TINT: f32 = 0.5;
// Soft-shadow / cheap GI parameters. PCF samples a (2·R+1)² grid of taps at
// `SHADOW_SAMPLE_SPREAD` texels of spacing, and per-tap visibility uses
// `smoothstep` over a depth window of `SHADOW_SOFTNESS`. Result in [0, 1].
const SHADOW_SAMPLE_SPREAD: f32 = 6.0;
const SHADOW_SOFTNESS: f32 = 0.02;
const SHADOW_PCF_RADIUS: i32 = 2;

// World topology — matches `config::WorldShape` discriminants.
const SHAPE_CYLINDER: u32 = 0u;
const SHAPE_SPHERE: u32 = 1u;
const SHAPE_TORUS: u32 = 2u;

fn qrot(q: vec4f, v: vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn qinv(q: vec4f) -> vec4f {
    return vec4f(-q.xyz, q.w);
}

struct CylParams {
    radius_start: f32,
    radius_end: f32,
    length: f32,
    // Radial "sun-at-infinity" plane for the shadow map; r in
    // [radius_start, shadow_radius_top] maps to depth in [1, 0]. Chosen wider
    // than radius_end so vehicles sitting above the heightmap peaks fit inside
    // the depth range without clamping.
    shadow_radius_top: f32,
    // SHAPE_CYLINDER / SHAPE_SPHERE / SHAPE_TORUS.
    world_shape: u32,
    // Torus centreline radius (`length / 2π`); unused for other shapes.
    major_radius: f32,
    // Output gamma exponent: 1.0 on sRGB surfaces, 1/2.2 on linear ones
    // (WebGL2 canvases), where fragment shaders must encode manually.
    // Lives here rather than in CameraParams because naga's GLSL-ES output
    // cannot link a uniform block referenced by BOTH stages of a pipeline —
    // g_cyl is fragment-only in every draw pipeline and vertex-only in the
    // shadow pipeline, so it is safe in each.
    gamma: f32,
    // LOOK_CLASSIC / LOOK_SABLE; see the "Sable look" section below.
    look: u32,
    // WORLD_FOSTRAL / WORLD_LAVA: which palette the Sable look paints.
    world: u32,
    // Seconds since the renderer started; animates lava and sky smoke.
    time: f32,
    _pad0: u32,
    _pad1: u32,
}
var<uniform> g_cyl: CylParams;

fn tone(color: vec3f) -> vec3f {
    return pow(max(color, vec3f(0.0)), vec3f(g_cyl.gamma));
}

fn cyl_depth(r: f32) -> f32 {
    return clamp(
        (g_cyl.shadow_radius_top - r) / (g_cyl.shadow_radius_top - g_cyl.radius_start),
        0.0, 1.0,
    );
}

// World point → height-map coordinates. Three cases:
//
// * **Cylinder**: `radius` = distance from the Z axis, `centre` = projection
//   of the point onto the Z axis, `depth` = z.
// * **Sphere**: `radius` = distance from the origin, `centre` = origin,
//   `depth` = sin(latitude) — Lambert equal-area cylindrical projection.
// * **Torus**: `centre` = nearest point of the centreline circle (radius
//   `major_radius` in the XY plane), `radius` = distance from it, `alpha` =
//   the tube angle around the centreline, `depth` = the *arc length* along
//   the centreline (φ · length / 2π) so the cylinder's `depth / length + 0.5`
//   texture mapping applies verbatim.
//
// `(pos - centre) / radius` gives the local "up" direction in every world;
// that's the direction the terrain elevation grows along.
struct RadialCoordinates {
    alpha: f32,    // angle around the local axis (radians)
    radius: f32,   // distance from local centre
    depth: f32,    // axial coordinate (see above)
    centre: vec3f, // local "axis" point
}

fn cartesian_to_radial(p: vec3f) -> RadialCoordinates {
    var rc: RadialCoordinates;
    if (g_cyl.world_shape == SHAPE_SPHERE) {
        let r = max(length(p), 1e-6);
        rc.alpha = atan2(p.y, p.x);
        rc.radius = r;
        rc.depth = clamp(p.z / r, -1.0, 1.0); // sin φ
        rc.centre = vec3f(0.0);
    } else if (g_cyl.world_shape == SHAPE_TORUS) {
        let rxy = max(length(p.xy), 1e-6);
        let phi = atan2(p.y, p.x);
        rc.centre = vec3f(p.xy * (g_cyl.major_radius / rxy), 0.0);
        let q = p - rc.centre;
        rc.radius = max(length(q), 1e-6);
        rc.alpha = atan2(p.z, rxy - g_cyl.major_radius);
        rc.depth = phi / TAU * g_cyl.length;
    } else {
        rc.alpha = atan2(p.y, p.x);
        rc.radius = length(p.xy);
        rc.depth = p.z;
        rc.centre = vec3f(0.0, 0.0, p.z);
    }
    return rc;
}

fn terrain_uv(rc: RadialCoordinates) -> vec2f {
    if (g_cyl.world_shape == SHAPE_SPHERE) {
        // Lambert equal-area cylindrical: u = θ/2π, v = (sin φ + 1) / 2.
        return vec2f(rc.alpha / TAU, (rc.depth + 1.0) * 0.5);
    }
    // Cylinder and torus share the formula: the torus `depth` is already the
    // arc length along the centreline.
    return vec2f(rc.alpha / TAU, rc.depth / g_cyl.length + 0.5);
}

fn shadow_uv(rc: RadialCoordinates) -> vec2f {
    // Shadow-map convention: u = alpha/(2π) + 0.5 (so the shadow rasterizer's
    // clip_x = alpha/π maps to the same u after the viewport transform). The
    // v axis matches the heightmap's v.
    if (g_cyl.world_shape == SHAPE_SPHERE) {
        return vec2f(rc.alpha / TAU + 0.5, (rc.depth + 1.0) * 0.5);
    }
    return vec2f(rc.alpha / TAU + 0.5, rc.depth / g_cyl.length + 0.5);
}

// Unit direction pointing radially away from the world's gravity anchor —
// "up" as the player experiences it.
fn world_up(p: vec3f) -> vec3f {
    let rc = cartesian_to_radial(p);
    return (p - rc.centre) / max(rc.radius, 1e-6);
}

// ===== Local lights (ported shading idea from blade-render; fixed ≤8) =====
// Binding `g_lights` lives in the draw shaders that use it — not here —
// so pipelines that don't bind local lights still validate.
const MAX_LOCAL_LIGHTS: u32 = 8u;
const LOCAL_LIGHT_OMNI: u32 = 0u;
const LOCAL_LIGHT_SPOT: u32 = 1u;

struct LocalLight {
    position: vec3f,
    range: f32,
    color: vec3f,
    intensity: f32,
    // Spot aim direction (world space, unit). Unused for omni.
    direction: vec3f,
    kind: u32,
    // Spot cone: cos(inner), cos(outer), falloff exponent.
    cone_inner_cos: f32,
    cone_outer_cos: f32,
    cone_falloff: f32,
    _pad: f32,
}

struct LocalLightsParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lights: array<LocalLight, 8>,
}

// Inverse-square + smooth range fade, optional spot cone. Additive over
// the existing radial/env lighting.
fn shade_one_local_light(light: LocalLight, world_pos: vec3f, normal: vec3f) -> vec3f {
    let delta = light.position - world_pos;
    let dist2 = max(dot(delta, delta), 0.04);
    let dist = sqrt(dist2);
    let range = max(light.range, 0.01);
    let range_fade = max(1.0 - dist / range, 0.0);
    let ldir = delta / dist;
    let ndotl = max(dot(normal, ldir), 0.0);
    var spot = 1.0;
    if (light.kind == LOCAL_LIGHT_SPOT) {
        // light.direction points where the cone aims; compare against -ldir
        // (direction from light toward the surface).
        let cos_theta = dot(-ldir, light.direction);
        let inner = light.cone_inner_cos;
        let outer = light.cone_outer_cos;
        // Guard against inverted cones from bad CPU data.
        let denom = max(inner - outer, 1e-4);
        spot = clamp((cos_theta - outer) / denom, 0.0, 1.0);
        spot = pow(spot, max(light.cone_falloff, 1e-3));
    }
    let atten = range_fade * range_fade / dist2;
    return light.color * light.intensity * atten * ndotl * spot;
}

fn shade_local_lights(params: LocalLightsParams, world_pos: vec3f, normal: vec3f) -> vec3f {
    var sum = vec3f(0.0);
    // Fixed trip count keeps WebGL2/naga indexing happy.
    for (var i = 0u; i < MAX_LOCAL_LIGHTS; i = i + 1u) {
        if (i >= params.count) {
            break;
        }
        sum = sum + shade_one_local_light(params.lights[i], world_pos, normal);
    }
    return sum;
}

// ===== Sable look =====
// Flat colour, a hard two-band light ramp and a fixed tilted sun, so the
// low-poly planet reads as deliberate ink-and-paint. LOOK_CLASSIC keeps the
// original soft env-map shading for comparison.
const LOOK_CLASSIC: u32 = 0u;
const LOOK_SABLE: u32 = 1u;
// Shadow band: darker and slightly cooler than the lit band.
const TOON_SHADE: vec3f = vec3f(0.42, 0.40, 0.52);
const TOON_SHADE_LAVA: vec3f = vec3f(0.34, 0.26, 0.38);
const TOON_EDGE: f32 = 0.25;

// Which world palette the Sable look paints (see Look/World in render.rs).
const WORLD_FOSTRAL: u32 = 0u;
const WORLD_LAVA: u32 = 1u;

// Distance haze colour (sRGB) and strength; the sky horizon matches it so
// far ground melts into the skyline.
fn world_haze(p: vec3f) -> vec3f {
    if (g_cyl.world != WORLD_LAVA) {
        return vec3f(0.98, 0.92, 0.78);
    }
    let w = biome_weights(p);
    return w.x * vec3f(0.93, 0.42, 0.20) + w.y * HIVE_HAZE + w.z * SWAMP_HAZE;
}

// Lava-world biomes are bands around the torus ring (the fraction of the
// way round, 0 at phi = 0): lava, then the violet hive from 0.42, the swamp
// from 0.72 and lava again from 0.95, with short blends between. Mirrored
// by props::biome_at on the CPU. Returns (lava, hive, swamp) weights.
const HIVE_HAZE: vec3f = vec3f(0.70, 0.56, 0.84);
const SWAMP_HAZE: vec3f = vec3f(0.80, 0.86, 0.62);

fn biome_weights_t(t: f32) -> vec3f {
    let hive = smoothstep(0.40, 0.44, t) * (1.0 - smoothstep(0.70, 0.74, t));
    let swamp = smoothstep(0.70, 0.74, t) * (1.0 - smoothstep(0.93, 0.97, t));
    return vec3f(1.0 - hive - swamp, hive, swamp);
}

fn biome_weights(p: vec3f) -> vec3f {
    if (g_cyl.world_shape != SHAPE_TORUS) {
        return vec3f(1.0, 0.0, 0.0);
    }
    let rc = cartesian_to_radial(p);
    return biome_weights_t(fract(rc.depth / g_cyl.length));
}

// Palette constants are authored as sRGB; shading happens in linear space.
fn srgb(c: vec3f) -> vec3f {
    return pow(c, vec3f(2.2));
}

// Tangent "along the world" direction: the cylinder axis, the torus
// centreline, or east on the sphere. Tilts the sun so slopes facing it
// split cleanly from slopes facing away.
fn world_forward(p: vec3f) -> vec3f {
    if (g_cyl.world_shape == SHAPE_CYLINDER) {
        return vec3f(0.0, 0.0, 1.0);
    }
    let t = vec3f(-p.y, p.x, 0.0);
    return t / max(length(t), 1e-6);
}

fn sun_dir(p: vec3f) -> vec3f {
    let up = world_up(p);
    let fwd = normalize(world_forward(p) - up * dot(world_forward(p), up));
    return normalize(up + 0.8 * fwd + 0.45 * cross(up, fwd));
}

// 1 in the lit band, 0 in the shadow band. The radial cast shadow and AO
// fold into the same band instead of a soft gradient.
fn toon_lit(p: vec3f, normal: vec3f, occlusion: f32) -> f32 {
    let n_dot_l = dot(normal, sun_dir(p));
    return hard_step(TOON_EDGE, n_dot_l) * hard_step(0.5, occlusion);
}

// A step antialiased over one pixel, however slowly `x` varies.
fn hard_step(edge: f32, x: f32) -> f32 {
    return clamp((x - edge) / max(fwidth(x), 1e-4) + 0.5, 0.0, 1.0);
}

fn toon_shade(albedo: vec3f, lit: f32) -> vec3f {
    let shade = select(TOON_SHADE, TOON_SHADE_LAVA, g_cyl.world == WORLD_LAVA);
    return albedo * mix(shade, vec3f(1.0), lit);
}

// Local lights (headlights, beacons) step into flat pools of light.
fn toon_band(light: vec3f) -> vec3f {
    return floor(light * 3.0 + 0.5) / 3.0;
}
