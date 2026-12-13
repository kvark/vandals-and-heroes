// Terrain mesh rasterizer.
//
// The CPU fits a triangulated irregular network to the height map (see
// `src/tin.rs`), so the vertex stage is just the camera transform.
// Everything about the *shading* still comes from the terrain texture — the
// colour, the surface gradient for the normal, the horizon AO. That matters:
// the triangles are deliberately coarse, but colour boundaries stay at full
// texel resolution, so this mode keeps the ray-traced-era colouring instead
// of flat-shading each triangle.
//
// Shared constants, qrot/qinv, CylParams + g_cyl, cartesian_to_radial and
// friends live in common.wgsl and are prepended at shader-load time.

struct CameraParams {
    pos: vec3f,
    rot: vec4f,
    half_plane: vec2f,
    clip_near: f32,
    clip_far: f32,
}
var<uniform> g_camera: CameraParams;

var g_shadow: texture_2d<f32>;
var g_shadow_sampler: sampler;

var g_environment: texture_2d<f32>;
var g_env_sampler: sampler;

var g_terrain: texture_2d<f32>;
var g_terrain_sampler: sampler;

var<uniform> g_lights: LocalLightsParams;

fn sample_environment(dir: vec3f) -> vec3f {
    let d = normalize(dir);
    // World Z is the cylinder axis ("up" for the env panorama). Equirectangular UV:
    // u wraps around the horizontal angle, v goes from top (z=+1) to bottom (z=-1).
    let u = atan2(d.y, d.x) / TAU + 0.5;
    let v = acos(clamp(d.z, -1.0, 1.0)) / PI;
    return textureSampleLevel(g_environment, g_env_sampler, vec2f(u, v), 0.0).rgb;
}

fn sample_map(rc: RadialCoordinates) -> vec4f {
    return textureSampleLevel(g_terrain, g_terrain_sampler, terrain_uv(rc), 0.0);
}

// Bilinear height gradient → world-space outward surface normal, smooth
// across triangle boundaries. On the cylinder the surface is
// p(θ, z) = (r·cos θ, r·sin θ, z); on the sphere
// p(θ, φ) = r · (cos φ·cos θ, cos φ·sin θ, sin φ); on the torus
// p(θ, φ) = C(φ) + r·(cos θ·e_r(φ) + sin θ·Z). The cross product of the two
// tangents is the outward normal in every case.
fn terrain_normal(rc: RadialCoordinates) -> vec3f {
    let tc = terrain_uv(rc);
    let dims = vec2f(textureDimensions(g_terrain, 0));
    let texel = 1.0 / dims;
    let h_l = textureSampleLevel(g_terrain, g_terrain_sampler, tc - vec2f(texel.x, 0.0), 0.0).a;
    let h_r = textureSampleLevel(g_terrain, g_terrain_sampler, tc + vec2f(texel.x, 0.0), 0.0).a;
    let h_b = textureSampleLevel(g_terrain, g_terrain_sampler, tc - vec2f(0.0, texel.y), 0.0).a;
    let h_t = textureSampleLevel(g_terrain, g_terrain_sampler, tc + vec2f(0.0, texel.y), 0.0).a;
    let dr_range = g_cyl.radius_end - g_cyl.radius_start;
    let dh_du = (h_r - h_l) * 0.5 / texel.x; // d(alpha) / d(u)
    let dh_dv = (h_t - h_b) * 0.5 / texel.y; // d(alpha) / d(v)
    let cos_t = cos(rc.alpha);
    let sin_t = sin(rc.alpha);
    let r = rc.radius;
    if (g_cyl.world_shape == SHAPE_SPHERE) {
        // u = θ/TAU, v = (sin φ + 1)/2, so dθ/du = TAU and d(sin φ)/dv = 2.
        // Reparameterise the surface by (θ, sin φ) = (θ, s):
        //   p(θ, s) = r(θ, s) · (sqrt(1 - s²) cos θ, sqrt(1 - s²) sin θ, s)
        let dr_dtheta = dh_du * dr_range / TAU;
        let dr_ds = dh_dv * dr_range * 0.5; // 2 dv = ds
        let s = rc.depth; // sin φ
        let c = sqrt(max(1.0 - s * s, 0.0)); // cos φ
        let radial = vec3f(c * cos_t, c * sin_t, s);
        // ∂p/∂θ = dr_dθ · radial + r · (-c sin θ, c cos θ, 0)
        let dp_dtheta = dr_dtheta * radial + vec3f(-r * c * sin_t, r * c * cos_t, 0.0);
        // ∂p/∂s  = dr_ds · radial + r · (-s/c · cos θ, -s/c · sin θ, 1)
        //   (derivative of (c cos θ, c sin θ, s) w.r.t. s, with dc/ds = -s/c)
        let dp_ds = dr_ds * radial + vec3f(-r * s / max(c, 1e-3) * cos_t, -r * s / max(c, 1e-3) * sin_t, r);
        return normalize(cross(dp_dtheta, dp_ds));
    }
    if (g_cyl.world_shape == SHAPE_TORUS) {
        // depth is the arc length: φ = depth / R. dφ/dv = TAU.
        let phi = rc.depth / g_cyl.length * TAU;
        let e_r = vec3f(cos(phi), sin(phi), 0.0);
        let e_phi = vec3f(-sin(phi), cos(phi), 0.0);
        let outward = cos_t * e_r + vec3f(0.0, 0.0, sin_t);
        let dr_dtheta = dh_du * dr_range / TAU;
        let dr_dphi = dh_dv * dr_range / TAU;
        let dp_dtheta = dr_dtheta * outward
            + r * (-sin_t * e_r + vec3f(0.0, 0.0, cos_t));
        let ring = g_cyl.major_radius + r * cos_t;
        let dp_dphi = dr_dphi * outward + ring * e_phi;
        // (θ, φ) order gives the inward normal on a torus; swap the cross.
        return normalize(cross(dp_dphi, dp_dtheta));
    }
    let dz_per_uv = g_cyl.length;
    let dr_du = dh_du * dr_range / TAU;
    let dr_dv = dh_dv * dr_range / dz_per_uv;
    let dp_dtheta = vec3f(dr_du * cos_t - r * sin_t, dr_du * sin_t + r * cos_t, 0.0);
    let dp_dz     = vec3f(dr_dv * cos_t,             dr_dv * sin_t,             1.0);
    return normalize(cross(dp_dtheta, dp_dz));
}

fn sky_visibility(rc: RadialCoordinates) -> f32 {
    let d_frag = cyl_depth(rc.radius);
    let uv = shadow_uv(rc);
    let texel = 1.0 / vec2f(textureDimensions(g_shadow, 0));
    let off = texel * SHADOW_SAMPLE_SPREAD;
    var sum = 0.0;
    var count = 0.0;
    // Smoothstep PCF over a (2·R+1)² grid. Bigger R + spread = softer shadow
    // with neighbouring vehicle parts merging into one blob.
    for (var dy = -SHADOW_PCF_RADIUS; dy <= SHADOW_PCF_RADIUS; dy = dy + 1) {
        for (var dx = -SHADOW_PCF_RADIUS; dx <= SHADOW_PCF_RADIUS; dx = dx + 1) {
            let p = uv + vec2f(f32(dx), f32(dy)) * off;
            let d_shadow = textureSampleLevel(g_shadow, g_shadow_sampler, p, 0.0).r;
            sum = sum + smoothstep(d_frag - SHADOW_SOFTNESS, d_frag + SHADOW_BIAS, d_shadow);
            count = count + 1.0;
        }
    }
    return sum / count;
}

// Horizon-based terrain AO in world-space tangent coordinates.
//
// For each of N tangent directions around the fragment, march along that
// direction and find the maximum elevation angle the actual terrain reaches
// above the fragment's tangent plane. The mean of sin(horizon_angle) over
// directions approximates the fraction of the upper hemisphere blocked.
//
// Each sample is dropped onto the local surface of revolution (via
// cartesian_to_radial + the height map), so the world's own curvature does
// not masquerade as elevation — only height-map deviation produces it.
fn terrain_ao(frag_pos: vec3f, rc: RadialCoordinates) -> f32 {
    let normal = terrain_normal(rc);

    // Tangent basis. The helper picks a vector well off the normal so the
    // cross product is stable everywhere on the surface.
    let helper = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(normal.z) > 0.9);
    let tangent = normalize(cross(normal, helper));
    let bitangent = cross(normal, tangent);

    let dr_range = g_cyl.radius_end - g_cyl.radius_start;
    let dist_steps = array<f32, 4>(0.5, 1.5, 3.5, 7.0);
    let dirs: i32 = 8;
    var sum_sin_horizon = 0.0;
    for (var di = 0; di < dirs; di = di + 1) {
        let angle = f32(di) * (TAU / f32(dirs));
        let dir = tangent * cos(angle) + bitangent * sin(angle);
        var max_tan = 0.0;
        for (var si = 0; si < 4; si = si + 1) {
            let d = dist_steps[si];
            let sample_pos = frag_pos + dir * d;
            let sample_rc = cartesian_to_radial(sample_pos);
            let h_alpha = sample_map(sample_rc).a;
            let ground_r = g_cyl.radius_start + h_alpha * dr_range;
            let outward = (sample_pos - sample_rc.centre) / max(sample_rc.radius, 1e-6);
            let ground_pos = sample_rc.centre + ground_r * outward;
            let elev = dot(ground_pos - frag_pos, normal);
            max_tan = max(max_tan, elev / d);
        }
        // tan → sin so the contribution caps near 1 for steep horizons.
        let sin_h = max_tan / sqrt(1.0 + max_tan * max_tan);
        sum_sin_horizon = sum_sin_horizon + sin_h;
    }
    let avg_sin = sum_sin_horizon / f32(dirs);
    // Amplify and floor: 1.5× makes typical 5-10° horizons noticeable; the
    // 0.3 floor keeps the deepest basins from going pure black.
    return clamp(1.0 - avg_sin * 1.5, 0.3, 1.0);
}

fn shade_terrain(frag_pos: vec3f, rc: RadialCoordinates, albedo: vec3f) -> vec3f {
    let normal = terrain_normal(rc);
    let vis = sky_visibility(rc);
    let ao = terrain_ao(frag_pos, rc);
    let local = shade_local_lights(g_lights, frag_pos, normal);
    if (g_cyl.look == LOOK_SABLE) {
        let lit = toon_lit(frag_pos, normal, min(vis, ao + 0.2));
        return toon_shade(albedo, lit) + albedo * toon_band(local);
    }
    let env = sample_environment(normal);
    let light = mix(vec3f(1.0), env, ENV_TINT);
    // Keep AO on the env/radial term; local headlights/fills stay additive.
    return albedo * light * vis * ao + albedo * local;
}

// V1 Fostral ("web swamp") palette. The map's own colour classes keep the
// level layout: blue-grey pits become swamp water, the brown band becomes
// rust soil, and the sage ground splits by height into swamp-green plain,
// ochre web on the raised growth and bone-pale crests. The source
// luminance survives as a faint detail term so flat is not featureless.
fn fostral_palette(albedo: vec3f, height: f32) -> vec3f {
    let c = pow(albedo, vec3f(1.0 / 2.2));
    let water = smoothstep(0.0, 0.06, c.b - c.g);
    let rust = smoothstep(-0.03, 0.02, c.r - c.g) * (1.0 - water);
    var ground = mix(vec3f(0.27, 0.42, 0.20), vec3f(0.45, 0.58, 0.28), smoothstep(0.40, 0.46, height));
    ground = mix(ground, vec3f(0.76, 0.66, 0.30), smoothstep(0.66, 0.70, height));
    ground = mix(ground, vec3f(0.88, 0.82, 0.56), smoothstep(0.82, 0.86, height));
    var pal = mix(ground, vec3f(0.56, 0.28, 0.12), rust);
    pal = mix(pal, vec3f(0.14, 0.36, 0.34), water);
    let detail = clamp(dot(c, vec3f(0.3, 0.59, 0.11)) / 0.58, 0.8, 1.2);
    return srgb(pal * mix(1.0, detail, 0.5));
}


// ===== Lava world =====
// V1 Vangers lava world: glowing red lakes in the pits, dark teal-flecked
// basalt on the plains and crusted maroon ground cracked open with
// emissive seams. Everything is procedural from world position, so the
// material has no texture stretch on the curved planet. Colours are
// authored in sRGB; bands are hard steps to keep the ink-and-paint feel.

fn hash31(p: vec3f) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}

fn vnoise(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(
        mix(hash31(i), hash31(i + vec3f(1.0, 0.0, 0.0)), u.x),
        mix(hash31(i + vec3f(0.0, 1.0, 0.0)), hash31(i + vec3f(1.0, 1.0, 0.0)), u.x),
        u.y);
    let b = mix(
        mix(hash31(i + vec3f(0.0, 0.0, 1.0)), hash31(i + vec3f(1.0, 0.0, 1.0)), u.x),
        mix(hash31(i + vec3f(0.0, 1.0, 1.0)), hash31(i + vec3f(1.0, 1.0, 1.0)), u.x),
        u.y);
    return mix(a, b, u.z);
}

fn fbm3(p: vec3f) -> f32 {
    return 0.5 * vnoise(p) + 0.3 * vnoise(p * 2.03 + 11.7) + 0.2 * vnoise(p * 4.11 + 23.1);
}

const LAVA_DEEP: vec3f = vec3f(0.42, 0.03, 0.03);
const LAVA_RED: vec3f = vec3f(0.80, 0.12, 0.04);
const LAVA_ORANGE: vec3f = vec3f(1.00, 0.42, 0.07);
const LAVA_HOT: vec3f = vec3f(1.00, 0.80, 0.30);
const LAVA_CRUST: vec3f = vec3f(0.20, 0.04, 0.05);

// The blue-grey pit class of the height map becomes molten rock.
fn lava_class(c: vec3f) -> f32 {
    return smoothstep(0.0, 0.06, c.b - c.g);
}

// Molten surface colour: slow warped flow in four hard bands, dark crust
// plates drifting on top and sparse white-hot boils.
fn lava_flow(p: vec3f, t: f32) -> vec3f {
    let warp = vec3f(
        vnoise(p * 0.45 + vec3f(0.0, 0.0, t * 0.05)),
        vnoise(p * 0.45 + vec3f(7.1, 3.3, t * 0.04)),
        vnoise(p * 0.45 + vec3f(2.9, 9.4, -t * 0.03)));
    let q = p * 0.55 + (warp - 0.5) * 2.6;
    let v = fbm3(q + vec3f(t * 0.05, -t * 0.03, 0.0));
    var col = LAVA_DEEP;
    col = mix(col, LAVA_RED, step(0.40, v));
    col = mix(col, LAVA_ORANGE, step(0.52, v));
    col = mix(col, LAVA_HOT, step(0.64, v));
    let plate = step(0.62, vnoise(p * 0.30 + (warp - 0.5) * 1.5 + vec3f(t * 0.012, 0.0, 0.0)));
    let rim = step(0.58, vnoise(p * 0.30 + (warp - 0.5) * 1.5 + vec3f(t * 0.012, 0.0, 0.0)));
    col = mix(col, LAVA_RED * 0.55, rim * (1.0 - plate));
    col = mix(col, LAVA_CRUST, plate);
    let boil = step(0.86, vnoise(p * 1.7 + vec3f(0.0, t * 0.25, 0.0)));
    return mix(col, LAVA_HOT * 1.15, boil * (1.0 - plate));
}

// How much of a ring of height-map taps lies in lava: terrain near a lake
// picks up its heat. Offsets are metres converted to map uv.
fn lava_proximity(rc: RadialCoordinates, reach: f32) -> f32 {
    let du = reach / (TAU * max(rc.radius, 1e-3));
    var dv = reach / g_cyl.length;
    if (g_cyl.world_shape == SHAPE_SPHERE) {
        dv = reach / (2.0 * max(rc.radius, 1e-3));
    }
    let uv = terrain_uv(rc);
    var sum = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let a = f32(i) * (TAU / 8.0);
        let c = pow(textureSampleLevel(
            g_terrain, g_terrain_sampler, uv + vec2f(cos(a) * du, sin(a) * dv), 0.0).rgb,
            vec3f(1.0 / 2.2));
        sum = sum + lava_class(c);
    }
    return sum / 8.0;
}

struct LavaSurface {
    color: vec3f,
    glow: vec3f,
}

// Basalt plains, crusted ground, emissive seams. Returns the lit albedo and
// the (unshaded) glow separately so the seams stay bright in shadow.
fn lava_ground(c: vec3f, height: f32, p: vec3f, prox: f32, t: f32) -> LavaSurface {
    let rust = smoothstep(-0.03, 0.02, c.r - c.g) * (1.0 - lava_class(c));
    let warp = (vec3f(vnoise(p * 0.6), vnoise(p * 0.6 + 5.2), vnoise(p * 0.6 + 9.7)) - 0.5) * 1.8;
    // Faceted basalt: warped lattice cells, each a flat tone, a few teal.
    let cell = floor((p + warp) * 0.55);
    let h = hash31(cell);
    var rock = mix(vec3f(0.15, 0.14, 0.18), vec3f(0.29, 0.29, 0.34), h);
    rock = mix(rock, vec3f(0.13, 0.30, 0.32), step(0.82, hash31(cell + 17.0)));
    rock = mix(rock, vec3f(0.46, 0.40, 0.39), smoothstep(0.70, 0.88, height));
    let crust = vec3f(0.36, 0.12, 0.08) * (0.75 + 0.5 * h);
    var color = mix(rock, crust, rust);
    // Scorched edge of every lake.
    color = mix(color, color * vec3f(0.55, 0.40, 0.40), smoothstep(0.1, 0.6, prox));

    // Seams: iso-contours of a noise field, constant pixel width.
    let cn = vnoise(p * 0.8 + warp * 0.5);
    let ridge = abs(cn - 0.5);
    let region = smoothstep(0.38, 0.62, vnoise(p * 0.2 + 3.0));
    let mask = max(0.65 * region, max(0.95 * rust, smoothstep(0.0, 0.5, prox)));
    let wdt = (0.035 + 0.05 * prox + 0.04 * rust) * mask;
    let fw = max(fwidth(cn), 1e-4);
    let seam = clamp((max(wdt, 1.3 * fw * step(0.01, mask)) - ridge) / fw + 0.5, 0.0, 1.0) * step(0.02, mask);
    let core = clamp((0.4 * wdt - ridge) / fw + 0.5, 0.0, 1.0) * seam;
    let pulse = 0.85 + 0.15 * sin(t * 1.6 + cn * 24.0);
    var glow = mix(LAVA_RED, LAVA_ORANGE, core) * seam * pulse;
    glow = glow + LAVA_HOT * core * core * 0.5;
    // Heat bleed: stepped red wash on the ground around lakes.
    let heat = floor(prox * prox * 3.0 + 0.5) / 3.0;
    glow = glow + LAVA_RED * heat * 0.30;
    var s: LavaSurface;
    s.color = color;
    s.glow = srgb(glow);
    return s;
}

// V1 hive world: ochre and olive ground, lilac banks around glowing cyan
// pools, pale lilac crests and thin teal veins.
fn hive_ground(c: vec3f, height: f32, p: vec3f, prox: f32, t: f32) -> LavaSurface {
    let warp = (vec3f(vnoise(p * 0.5), vnoise(p * 0.5 + 4.1), vnoise(p * 0.5 + 8.3)) - 0.5) * 1.6;
    let cell = floor((p + warp) * 0.45);
    let h = hash31(cell);
    var color = mix(vec3f(0.42, 0.40, 0.16), vec3f(0.62, 0.48, 0.20), step(0.5, h));
    color = mix(color, vec3f(0.56, 0.42, 0.62), step(0.35, prox));
    color = mix(color, vec3f(0.80, 0.72, 0.86), smoothstep(0.70, 0.74, height));
    let n = vnoise(p * 0.7 + warp * 0.4);
    let vein = step(abs(n - 0.5), 0.018) * step(0.55, vnoise(p * 0.15 + 11.0));
    color = mix(color, vec3f(0.10, 0.36, 0.38), vein);
    var s: LavaSurface;
    s.color = color;
    s.glow = srgb(vec3f(0.10, 0.75, 0.80)) * vein * (0.5 + 0.2 * sin(t * 1.3 + n * 20.0))
        + srgb(vec3f(0.20, 0.60, 0.75)) * floor(prox * prox * 3.0 + 0.5) / 3.0 * 0.25;
    return s;
}

// Glowing cyan pool surface for the hive biome.
fn hive_pool(p: vec3f, t: f32) -> vec3f {
    let v = fbm3(p * 0.5 + vec3f(t * 0.04, -t * 0.03, 0.0));
    var col = vec3f(0.06, 0.40, 0.52);
    col = mix(col, vec3f(0.14, 0.78, 0.86), step(0.48, v));
    col = mix(col, vec3f(0.70, 1.00, 0.96), step(0.66, v));
    return col;
}

// Lava-world terrain: per-biome albedo, glow and liquid surface, blended by
// the biome weights and shaded once. Only the lava and hive liquids glow;
// the swamp keeps the Fostral palette's dull water.
fn lava_terrain(frag_pos: vec3f, rc: RadialCoordinates, texel: vec4f) -> vec3f {
    let c = pow(texel.rgb, vec3f(1.0 / 2.2));
    let t = g_cyl.time;
    let w = biome_weights_t(fract(rc.depth / g_cyl.length));
    let prox = lava_proximity(rc, 3.0);
    let lava = lava_ground(c, texel.a, frag_pos, prox, t);
    let hive = hive_ground(c, texel.a, frag_pos, prox, t);
    let swamp = fostral_palette(texel.rgb, texel.a);
    let albedo = w.x * srgb(lava.color) + w.y * srgb(hive.color) + w.z * swamp;
    let glow = w.x * lava.glow + w.y * hive.glow;
    let shaded = shade_terrain(frag_pos, rc, albedo) + glow;
    let hot = w.x + w.y;
    let liquid = (w.x * srgb(lava_flow(frag_pos, t)) + w.y * srgb(hive_pool(frag_pos, t))) / max(hot, 1e-3);
    return mix(shaded, liquid, lava_class(c) * hot);
}

// Pastel graded sky with a crisp horizon line. The world is small enough
// that the visible horizon dips well below the camera's eye level, so the
// gradient is measured from that dip rather than from the tangent plane.
// The camera position is passed in because g_cyl is fragment-only here.
fn sable_sky(ray: vec3f, cam_pos: vec3f) -> vec3f {
    let rc = cartesian_to_radial(cam_pos);
    let ground = 0.5 * (g_cyl.radius_start + g_cyl.radius_end) / max(rc.radius, 1e-3);
    let dip = sqrt(max(1.0 - ground * ground, 0.0));
    let e = dot(normalize(ray), world_up(cam_pos)) + dip;
    let zenith = vec3f(0.52, 0.84, 0.80);
    let horizon = vec3f(0.98, 0.92, 0.78);
    let below = vec3f(0.90, 0.82, 0.70);
    let sky = mix(horizon, zenith, smoothstep(0.0, 0.7, e));
    return srgb(mix(below, sky, smoothstep(-0.004, 0.004, e)));
}

// Lava-world sky: smoky bands from a molten horizon up to a bruised
// violet zenith. The band edges wander with slow noise so the smoke reads
// as drifting layers, but each band stays a flat colour.
fn lava_sky(ray: vec3f, cam_pos: vec3f) -> vec3f {
    let rc = cartesian_to_radial(cam_pos);
    let ground = 0.5 * (g_cyl.radius_start + g_cyl.radius_end) / max(rc.radius, 1e-3);
    let dip = sqrt(max(1.0 - ground * ground, 0.0));
    let d = normalize(ray);
    let e = dot(d, world_up(cam_pos)) + dip;
    let smoke = vnoise(d * 5.0 + vec3f(g_cyl.time * 0.02, 0.0, 0.0)) - 0.5;
    let band = floor(clamp(e + 0.07 * smoke * smoothstep(0.0, 0.2, e), 0.0, 1.0) * 6.0) / 6.0;
    let horizon = vec3f(0.97, 0.52, 0.22);
    let mid = vec3f(0.78, 0.30, 0.34);
    let zenith = vec3f(0.30, 0.14, 0.32);
    var sky = mix(horizon, mid, smoothstep(0.0, 0.35, band));
    sky = mix(sky, zenith, smoothstep(0.25, 0.9, band));
    let below = vec3f(0.60, 0.22, 0.14);
    return srgb(mix(below, sky, smoothstep(-0.004, 0.004, e)));
}

// Hive sky: lilac horizon (matching the hive haze) up to deep violet.
fn hive_sky(ray: vec3f, cam_pos: vec3f) -> vec3f {
    let rc = cartesian_to_radial(cam_pos);
    let ground = 0.5 * (g_cyl.radius_start + g_cyl.radius_end) / max(rc.radius, 1e-3);
    let dip = sqrt(max(1.0 - ground * ground, 0.0));
    let e = dot(normalize(ray), world_up(cam_pos)) + dip;
    let band = floor(clamp(e, 0.0, 1.0) * 5.0) / 5.0;
    var sky = mix(HIVE_HAZE, vec3f(0.50, 0.32, 0.66), smoothstep(0.0, 0.4, band));
    sky = mix(sky, vec3f(0.22, 0.12, 0.36), smoothstep(0.3, 0.9, band));
    return srgb(mix(vec3f(0.46, 0.34, 0.50), sky, smoothstep(-0.004, 0.004, e)));
}

// ===== Sky background =====
// A fullscreen triangle sampling the environment panorama along the view
// ray. Drawn before the terrain with depth writes off, so anything the
// terrain does not cover keeps the sky.

struct SkyOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) ray_dir: vec3f,
    @location(1) @interpolate(flat) cam_pos: vec3f,
}

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyOutput {
    var so: SkyOutput;
    let ic = vec2<u32>(vi & 1u, (vi & 2u) >> 1u);
    //Note: camera coordinate system is X-right, Y-down, Z-forward
    let pos = (4.0 * vec2f(ic) - 1.0) * vec2f(1.0, -1.0);
    so.clip_pos = vec4f(pos, 0.0, 1.0);
    let local_dir = vec3f(pos * g_camera.half_plane, 1.0);
    so.ray_dir = qrot(g_camera.rot, local_dir);
    so.cam_pos = g_camera.pos;
    return so;
}

@fragment
fn fs_sky(in: SkyOutput) -> @location(0) vec4f {
    if (g_cyl.look == LOOK_SABLE) {
        if (g_cyl.world == WORLD_LAVA) {
            let w = biome_weights(in.cam_pos);
            let sky = w.x * lava_sky(in.ray_dir, in.cam_pos)
                + w.y * hive_sky(in.ray_dir, in.cam_pos)
                + w.z * sable_sky(in.ray_dir, in.cam_pos);
            return vec4f(tone(sky), 1.0);
        }
        return vec4f(tone(sable_sky(in.ray_dir, in.cam_pos)), 1.0);
    }
    return vec4f(tone(sample_environment(in.ray_dir)), 1.0);
}

// ===== Terrain mesh =====

// Fetched from a plain vertex buffer (see `TerrainVertex` on the Rust side)
// so the pipeline runs on WebGL2-class devices with no storage buffers.
struct TerrainVertex {
    position: vec3f,
}

struct VertexOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
}

@vertex
fn vs_terrain_mesh(v: TerrainVertex) -> VertexOutput {
    let p_camera = qrot(qinv(g_camera.rot), v.position - g_camera.pos);
    var vo: VertexOutput;
    let depth = (p_camera.z - g_camera.clip_near) / (g_camera.clip_far - g_camera.clip_near);
    vo.clip_pos = vec4f(p_camera.xy / g_camera.half_plane, depth * p_camera.z, p_camera.z);
    vo.world_pos = v.position;
    return vo;
}

@fragment
fn fs_terrain_mesh(in: VertexOutput) -> @location(0) vec4f {
    let rc = cartesian_to_radial(in.world_pos);
    let texel = sample_map(rc);
    var albedo = texel.xyz;
    if (g_cyl.look == LOOK_SABLE) {
        if (g_cyl.world == WORLD_LAVA) {
            return vec4f(tone(lava_terrain(in.world_pos, rc, texel)), 1.0);
        }
        albedo = fostral_palette(albedo, texel.a);
    }
    return vec4f(tone(shade_terrain(in.world_pos, rc, albedo)), 1.0);
}
