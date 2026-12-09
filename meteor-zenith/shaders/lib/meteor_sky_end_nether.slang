// Meteor Shader Atmosphere, Clouds, Nether Biomes & End Gargantua Black Hole

float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0f - g2) / (4.0f * METEOR_PI * pow(max(1.0f + g2 - 2.0f * g * cosTheta, 0.05f), 1.5f));
}

float starFieldLayer(float3 dir, float scale, float densityPow) {
    float3 p = dir * scale;
    float3 cell = floor(p);
    float3 f = frac(p) - 0.5f;
    float rnd = hash13(cell);
    float mask = smoothstep(densityPow, 1.0f, rnd);
    float d = length(f - (float3(hash13(cell + 1.1f), hash13(cell + 2.3f), hash13(cell + 3.7f)) - 0.5f) * 0.55f);
    return mask * exp(-d * d * 28.0f);
}

struct VoxelCubeHit {
    bool hit;
    float edgeAlpha;
    float3 faceN;
    float2 fuv;
    int faceId;
};

float3 rotateCubeEuler(float3 v, float yaw, float pitch, float roll) {
    float sr = sin(roll), cr = cos(roll);
    float3 v1 = float3(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);
    float sp = sin(pitch), cp = cos(pitch);
    float3 v2 = float3(v1.x, v1.y * cp - v1.z * sp, v1.y * sp + v1.z * cp);
    float sy = sin(yaw), cy = cos(yaw);
    return float3(v2.x * cy + v2.z * sy, v2.y, -v2.x * sy + v2.z * cy);
}

VoxelCubeHit intersectTiltedVoxelCube(float3 dir, float3 centerDir, float angSize, float tiltYaw, float tiltPitch, float tiltRoll) {
    VoxelCubeHit res;
    res.hit = false;
    res.edgeAlpha = 0.0f;
    res.faceN = float3(0.0f, 0.0f, -1.0f);
    res.fuv = float2(0.5f, 0.5f);
    res.faceId = 0;

    if (dot(dir, centerDir) <= 0.25f) {
        return res;
    }

    float3 refUp = abs(centerDir.y) < 0.94f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 cRight = normalize(cross(refUp, centerDir));
    float3 cUp = normalize(cross(centerDir, cRight));
    float2 tPlane = float2(dot(dir, cRight), dot(dir, cUp)) / max(angSize, 1e-4f);
    if (dot(tPlane, tPlane) > 3.2f) {
        return res;
    }

    float3 ro = rotateCubeEuler(float3(tPlane.x, tPlane.y, -4.0f), tiltYaw, tiltPitch, tiltRoll);
    float3 rd = rotateCubeEuler(float3(0.0f, 0.0f, 1.0f), tiltYaw, tiltPitch, tiltRoll);

    float b = 0.62f;
    float3 invD = float3(
        abs(rd.x) > 1e-5f ? 1.0f / rd.x : 1e5f,
        abs(rd.y) > 1e-5f ? 1.0f / rd.y : 1e5f,
        abs(rd.z) > 1e-5f ? 1.0f / rd.z : 1e5f
    );
    float3 tMinV = (-b - ro) * invD;
    float3 tMaxV = ( b - ro) * invD;
    float3 t0 = min(tMinV, tMaxV);
    float3 t1 = max(tMinV, tMaxV);
    float tNear = max(t0.x, max(t0.y, t0.z));
    float tFar = min(t1.x, min(t1.y, t1.z));

    if (tFar > tNear) {
        res.hit = true;
        res.edgeAlpha = smoothstep(0.0f, 0.045f, tFar - tNear);
        float3 hitP = ro + rd * tNear;
        if (t0.x >= t0.y && t0.x >= t0.z) {
            res.faceN = float3(rd.x < 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
            res.fuv = hitP.yz / (2.0f * b) + 0.5f;
            res.faceId = (rd.x < 0.0f) ? 0 : 1;
        } else if (t0.y >= t0.z) {
            res.faceN = float3(0.0f, rd.y < 0.0f ? 1.0f : -1.0f, 0.0f);
            res.fuv = hitP.xz / (2.0f * b) + 0.5f;
            res.faceId = (rd.y < 0.0f) ? 2 : 3;
        } else {
            res.faceN = float3(0.0f, 0.0f, rd.z < 0.0f ? 1.0f : -1.0f);
            res.fuv = hitP.xy / (2.0f * b) + 0.5f;
            res.faceId = (rd.z < 0.0f) ? 4 : 5;
        }
    }
    return res;
}

float3 evalLunarCubeSurface(VoxelCubeHit hit) {
    float2 qUv = floor(clamp(hit.fuv, 0.0f, 0.9999f) * 16.0f);
    float2 pix = qUv / 16.0f;
    float maria = fbm2D(pix * 3.8f + float2(float(hit.faceId) * 11.3f, float(hit.faceId) * 5.7f));
    float regolith = fbm2D(pix * 7.6f + float2(float(hit.faceId) * 3.1f + 4.2f, 9.7f));
    float grain = hash12(qUv + float2(float(hit.faceId) * 29.0f, 7.0f));
    float craterTex = saturate(smoothstep(0.28f, 0.72f, maria) * 0.55f + smoothstep(0.25f, 0.75f, regolith) * 0.25f + grain * 0.22f);

    float3 keyL = normalize(float3(0.45f, 0.88f, -0.35f));
    float faceShade = clamp(0.45f + 0.55f * max(dot(hit.faceN, keyL), 0.0f), 0.42f, 1.00f);
    float3 craterCol = float3(1.45f, 1.65f, 2.15f);
    float3 ridgeCol = float3(4.60f, 4.95f, 5.60f);
    return lerp(craterCol, ridgeCol, craterTex) * faceShade;
}

float3 evalSolarCubeSurface(VoxelCubeHit hit, float sunChord, float sunAngSize, MeteorEnvFactors env) {
    float3 keyL = normalize(float3(0.40f, 0.90f, -0.30f));
    float nd = max(dot(hit.faceN, keyL), 0.0f);
    float faceW = 0.35f + 0.65f * nd;
    float coreGlow = 1.0f - smoothstep(0.0f, sunAngSize * 0.85f, sunChord);

    float3 litCol = lerp(float3(14.5f, 13.0f, 10.5f), float3(18.0f, 11.5f, 5.2f), env.sunsetFactor);
    float3 shadeCol = lerp(float3(9.5f, 8.0f, 5.6f), float3(12.0f, 6.2f, 2.2f), env.sunsetFactor);
    return lerp(shadeCol, litCol, faceW) + litCol * (coreGlow * 0.45f);
}

float sharpStarLayer(float3 dir, float scale, float densityPow) {
    float3 p = dir * scale;
    float3 cell = floor(p);
    float3 f = frac(p) - 0.5f;
    float rnd = hash13(cell);
    float mask = smoothstep(densityPow, 1.0f, rnd);
    float d = length(f - (float3(hash13(cell + 1.1f), hash13(cell + 2.3f), hash13(cell + 3.7f)) - 0.5f) * 0.58f);
    return mask * (exp(-d * d * 135.0f) + 0.12f * exp(-d * d * 24.0f));
}

float fbm2D2(float2 p) {
    float n0 = noise2D(p);
    float2 p1 = float2(p.x * 1.97f - p.y * 0.42f, p.x * 0.42f + p.y * 1.97f);
    return n0 * 0.65f + noise2D(p1) * 0.35f;
}

float fbm3D2(float3 p) {
    float n0 = noise3D(p);
    float3 p1 = p * 2.04f + float3(13.7f, 7.1f, 19.3f);
    return n0 * 0.64f + noise3D(p1) * 0.36f;
}

float3 evalMilkyWay(float3 d, float timeSec) {
    // Tilted 3D galactic plane (completely pole-singularity-free across full celestial dome)
    float3 gNormal = normalize(float3(0.56f, 0.38f, 0.736f));
    float gLat = dot(d, gNormal);
    float absLat = abs(gLat);
    if (absLat >= 0.56f) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    float gLat2 = gLat * gLat;
    // Smooth zero-derivative window guarantees 100% seamless cutoff at absLat == 0.56
    float edgeWin = smoothstep(0.56f, 0.34f, absLat);
    float outerBand = exp(-gLat2 * 11.0f) * edgeWin;
    float coreBand = exp(-gLat2 * 38.0f) * edgeWin;

    float w1 = fbm3D2(d * 3.1f + float3(1.7f, 4.3f, 2.9f)) - 0.5f;
    float w2 = fbm3D2(d * 6.4f + float3(8.1f, 2.5f, 4.7f)) - 0.5f;
    float3 wd = d + gNormal * (w1 * 0.13f + w2 * 0.045f);

    float cloudLarge = smoothstep(0.26f, 0.76f, fbm3D2(wd * 4.4f));
    float cloudFine = fbm3D(wd * 10.5f + float3(5.4f, 1.9f + timeSec * 0.0002f, 8.2f));
    float wispDetail = smoothstep(0.32f, 0.78f, cloudFine);
    // Wispy filamentous Great Rift dust lanes carved down the galactic spine
    float rift = smoothstep(0.42f, 0.70f, cloudFine) * (0.55f + 0.45f * cloudLarge) * exp(-gLat2 * 92.0f);
    float dustCut = 1.0f - rift * 0.86f;

    float3 gCoreDir = normalize(float3(-0.62f, 0.48f, 0.62f));
    float coreBulge = pow(saturate(dot(d, gCoreDir) * 0.5f + 0.5f), 4.0f) * coreBand;

    // Deep sapphire/indigo astrophotography filaments (crisp high contrast, never pale grey smear)
    float3 deepIndigo = float3(0.005f, 0.011f, 0.036f);
    float3 starCloud = float3(0.026f, 0.044f, 0.108f);
    float3 paleNebula = float3(0.022f, 0.068f, 0.145f);
    float3 warmDust = float3(0.085f, 0.056f, 0.042f);

    float nebKnot = smoothstep(0.54f, 0.86f, cloudFine) * cloudLarge * coreBand;
    float3 mw = deepIndigo * outerBand * (0.40f + 0.60f * cloudLarge)
              + starCloud * coreBand * (0.24f + 0.48f * cloudLarge + 0.38f * wispDetail)
              + paleNebula * nebKnot * 0.62f
              + warmDust * coreBulge * (0.35f + 0.65f * cloudLarge) * 0.58f;
    mw *= dustCut * 0.52f;

    float microStars = sharpStarLayer(d, 240.0f, 0.880f) * outerBand * (1.0f - rift * 0.72f);
    float3 msTint = lerp(float3(0.68f, 0.82f, 1.12f), float3(1.08f, 0.88f, 0.68f), coreBulge);
    mw += msTint * microStars * 0.42f;
    return mw;
}

float3 evalAuroraBorealis(float3 d, float timeSec, float dither) {
    if (d.y < 0.05f || d.y > 0.78f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    // Natural high-latitude curtain arc fading cleanly well below zenith (zero pole clutter/pinch)
    float elevFade = smoothstep(0.05f, 0.19f, d.y) * (1.0f - smoothstep(0.46f, 0.76f, d.y));
    float northArc = smoothstep(-0.35f, 0.35f, -d.z * 0.86f + d.x * 0.51f);
    float regionFade = elevFade * northArc;
    if (regionFade <= 0.005f) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    float tDrift = timeSec * 0.014f;
    float3 aurSum = float3(0.0f, 0.0f, 0.0f);
    for (int sl = 0; sl < 6; ++sl) {
        float fh = (float(sl) + dither) * (1.0f / 6.0f);
        float alt = lerp(0.82f, 2.25f, fh);
        float2 skyProj = d.xz * (alt / max(d.y + 0.08f, 0.16f));
        float2 p = skyProj + float2(tDrift, -tDrift * 0.65f);

        float warp = fbm2D2(p * 0.24f + float2(tDrift * 0.7f, -tDrift * 0.5f));
        float fold1 = sin(p.x * 0.60f + p.y * 0.36f + warp * 5.2f);
        float fold2 = cos(p.x * 0.42f - p.y * 0.56f + warp * 4.1f + 1.8f);
        float ribbon = exp(-abs(fold1) * 7.6f) * 0.85f + exp(-abs(fold2) * 9.0f) * 0.48f;
        float rayCoord = p.x * 5.8f + p.y * 3.6f + warp * 3.2f;
        float striation = 0.42f + 0.58f * noise2D(float2(rayCoord, timeSec * 0.22f + fh * 0.40f));

        float3 lowCol = float3(0.035f, 0.44f, 0.23f);
        float3 midCol = float3(0.048f, 0.27f, 0.38f);
        float3 highCol = float3(0.24f, 0.060f, 0.36f);
        float3 sliceCol = (fh < 0.32f)
            ? lerp(lowCol, midCol, fh * (1.0f / 0.32f))
            : lerp(midCol, highCol, smoothstep(0.32f, 0.88f, fh));

        float vProfile = smoothstep(0.0f, 0.15f, fh) * exp(-max(fh - 0.15f, 0.0f) * 2.20f);
        aurSum += sliceCol * (ribbon * striation * vProfile);
    }
    return (aurSum * (1.0f / 6.0f)) * regionFade * 0.26f;
}

float3 evalShootingStars(float3 d, float timeSec) {
    if (d.y < 0.10f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 meteors = float3(0.0f, 0.0f, 0.0f);
    for (int mi = 0; mi < 3; ++mi) {
        float phase = float(mi) * 0.34f;
        float cycle = timeSec / 7.5f + phase + float(mi) * 1.7f;
        float id = floor(cycle);
        float tf = frac(cycle);
        if (tf < 0.22f) {
            float prog = tf / 0.22f;
            float2 rnd0 = hash22(float2(id * 13.7f + float(mi) * 7.1f, id * 5.3f));
            float2 rnd1 = hash22(float2(id * 29.1f + 3.7f, float(mi) * 19.3f));
            float phi = rnd0.x * METEOR_TAU;
            float elev = lerp(0.32f, 0.76f, rnd0.y);
            float3 sOrig = normalize(float3(cos(phi) * sqrt(1.0f - elev * elev), elev, sin(phi) * sqrt(1.0f - elev * elev)));
            float3 rightA = normalize(cross(float3(0.0f, 1.0f, 0.0f), sOrig));
            float3 upA = cross(sOrig, rightA);
            float angVel = rnd1.x * METEOR_TAU;
            float3 sVel = normalize(rightA * cos(angVel) + upA * (sin(angVel) * 0.55f - 0.45f));

            float streakLen = 0.26f;
            float3 headPos = normalize(sOrig + sVel * (prog * 0.38f));
            float3 tailPos = normalize(sOrig + sVel * max(prog * 0.38f - streakLen * smoothstep(0.0f, 0.25f, prog), 0.0f));
            float3 seg = headPos - tailPos;
            float segLen2 = dot(seg, seg);
            if (segLen2 > 1e-6f) {
                float uProj = clamp(dot(d - tailPos, seg) / segLen2, 0.0f, 1.0f);
                float3 closestP = normalize(lerp(tailPos, headPos, uProj));
                float perpD = length(d - closestP);
                float coreLine = exp(-perpD * 740.0f) * smoothstep(0.0f, 0.85f, uProj);
                float glowLine = exp(-perpD * 230.0f) * pow(uProj, 2.0f);
                float headSpark = exp(-length(d - headPos) * 340.0f);
                float env = sin(prog * METEOR_PI);
                meteors += (float3(1.35f, 1.62f, 2.25f) * (coreLine + headSpark * 1.05f) + float3(0.55f, 0.85f, 1.75f) * glowLine * 0.40f) * env;
            }
        }
    }
    return meteors;
}

// Analytic C-infinity smooth solar Mie forward-scattering aureole (evaluated at 1.0x — zero LUT quantization rings!)
float3 evalOverworldSolarMieGlow(float cosSun, MeteorEnvFactors env) {
    float uSun = max(1.0f - cosSun, 0.0f);
    float innerCorona = 16.50f * exp(-uSun * 900.0f) + 4.40f * exp(-uSun * 190.0f);
    float aureole = 0.86f / pow(1.0f + uSun * 42.0f, 1.50f);
    float broad = 0.16f / (1.0f + uSun * 8.5f);
    float warmT = saturate(env.sunsetFactor + env.goldenFactor * 0.65f);
    float3 coreCol = lerp(float3(1.30f, 1.18f, 0.96f), float3(1.78f, 1.18f, 0.56f), warmT);
    float3 aurCol = lerp(float3(1.12f, 1.00f, 0.84f), float3(2.25f, 1.02f, 0.36f), warmT);
    aurCol = lerp(aurCol, float3(2.65f, 1.04f, 0.28f), env.sunsetFactor);
    float3 broadCol = lerp(float3(0.98f, 0.92f, 0.84f), float3(1.80f, 0.84f, 0.34f), warmT);
    return coreCol * innerCorona + aurCol * aureole + broadCol * broad;
}

float3 evalOverworldLunarHalo(float cosMoon, MeteorEnvFactors env) {
    float uMoon = max(1.0f - cosMoon, 0.0f);
    float innerGlow = 1.65f * exp(-uMoon * 920.0f) + 0.42f * exp(-uMoon * 220.0f);
    float aureole = 0.14f / pow(1.0f + uMoon * 38.0f, 1.55f);
    float broad = 0.028f / (1.0f + uMoon * 10.0f);
    float moonScale = 0.55f + 0.45f * env.moonFullness;
    float3 coreCol = float3(0.92f, 0.97f, 1.12f);
    float3 haloCol = float3(0.42f, 0.56f, 0.84f);
    return (coreCol * innerGlow + haloCol * (aureole + broad)) * moonScale;
}

float3 evalOverworldSkyBase(float3 dir, MetalityFrame f, MeteorEnvFactors env, bool includeDiscs) {
    float3 d = normalize(dir);
    float3 sunDir = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 moonDir = normalize(f.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float yPos = max(d.y, 0.0f);
    float cosSun = dot(d, sunDir);
    float cosMoon = dot(d, moonDir);

    // Day sky gradient (crisp azure zenith -> clean sky blue mid -> luminous pastel horizon)
    float3 dayZenith = float3(0.060f, 0.21f, 0.66f);
    float3 dayMid = float3(0.24f, 0.46f, 0.82f);
    float3 dayHorizon = float3(0.84f, 0.87f, 0.95f);
    float dayAzGlow = pow(max(cosSun, 0.0f), 2.4f) * smoothstep(0.42f, 0.0f, yPos);
    float3 dayCol = lerp(dayHorizon + float3(0.22f, 0.16f, 0.13f) * (0.22f + 0.78f * dayAzGlow), dayMid, pow(yPos, 0.46f));
    dayCol = lerp(dayCol, dayZenith, smoothstep(0.16f, 0.85f, yPos));

    // Golden-hour afternoon / morning sky gradient (moody slate-cerulean zenith -> dusty rose-lavender mid -> apricot horizon)
    float3 goldZenith = float3(0.068f, 0.115f, 0.34f);
    float3 goldMid = float3(0.38f, 0.30f, 0.45f);
    float3 goldHorizon = float3(1.24f, 0.64f, 0.30f);
    float goldAzimuthGlow = pow(max(cosSun, 0.0f), 2.5f) * smoothstep(0.48f, 0.0f, yPos);
    float3 goldCol = lerp(goldHorizon + float3(0.42f, 0.20f, 0.05f) * goldAzimuthGlow, goldMid, pow(yPos, 0.50f));
    goldCol = lerp(goldCol, goldZenith, smoothstep(0.18f, 0.84f, yPos));

    // Sunset / Sunrise gradient (dusky indigo zenith -> dusty rose-lavender mid -> rich glowing amber-gold horizon)
    float3 setZenith = float3(0.052f, 0.044f, 0.155f);
    float3 setMid = float3(0.46f, 0.22f, 0.30f);
    float3 setHorizon = float3(1.58f, 0.64f, 0.22f);
    float sunAzimuthGlow = pow(max(cosSun, 0.0f), 2.8f) * smoothstep(0.48f, 0.0f, yPos);
    float3 setCol = lerp(setHorizon + float3(0.95f, 0.36f, 0.06f) * sunAzimuthGlow, setMid, smoothstep(0.0f, 0.32f, yPos));
    setCol = lerp(setCol, setZenith, smoothstep(0.18f, 0.82f, yPos));

    // Blue-hour twilight transition gradient
    float3 twiZenith = float3(0.012f, 0.020f, 0.068f);
    float3 twiMid = float3(0.09f, 0.08f, 0.20f);
    float3 twiHorizon = float3(0.40f, 0.21f, 0.28f);
    float3 twiCol = lerp(twiHorizon, twiMid, smoothstep(0.0f, 0.28f, yPos));
    twiCol = lerp(twiCol, twiZenith, smoothstep(0.18f, 0.82f, yPos));

    // Calm deep night sky gradient matching misty dark pine horizon
    float3 nightZenith = float3(0.0012f, 0.0024f, 0.0072f);
    float3 nightMid = float3(0.0042f, 0.0076f, 0.0175f);
    float3 nightHorizon = float3(0.016f, 0.024f, 0.042f);
    float3 nightCol = lerp(nightHorizon, nightMid, smoothstep(0.0f, 0.24f, yPos));
    nightCol = lerp(nightCol, nightZenith, smoothstep(0.20f, 0.82f, yPos));

    float wDay = env.dayFactor;
    float wGold = env.goldenFactor;
    float wSet = env.sunsetFactor * 1.10f;
    float wTwi = env.twilightFactor * 0.72f;
    float wNight = env.nightFactor;
    float baseW = wDay + wGold + wSet + wTwi + wNight + 1e-4f;
    float3 sky = (dayCol * wDay + goldCol * wGold + setCol * wSet + twiCol * wTwi + nightCol * wNight) / baseW;
    sky += srgbToLinear(f.sunriseColor.rgb) * f.sunriseColor.a * env.sunsetFactor * 0.28f * exp(-yPos * 4.5f);

    // Rain / storm atmosphere (respects twilight/sunset hue & thundershower darkening)
    float3 rainSky = lerp(float3(0.16f, 0.19f, 0.24f), float3(0.085f, 0.105f, 0.14f), pow(yPos, 0.6f))
                   * lerp(0.055f, 1.0f, 1.0f - env.nightFactor * 0.945f);
    rainSky = lerp(rainSky, rainSky * float3(1.22f, 0.88f, 0.72f), env.sunsetFactor * 0.45f)
            * lerp(1.0f, 0.68f, env.thunderFactor);
    sky = lerp(sky, rainSky, env.rainFactor * 0.86f);

    if (d.y < 0.0f) {
        float downFade = exp(d.y * 2.4f);
        float3 groundRefl = lerp(float3(0.18f, 0.24f, 0.34f), float3(0.46f, 0.27f, 0.26f), env.sunsetFactor);
        sky = lerp(groundRefl * (1.0f - env.nightFactor * 0.88f), sky, downFade);
    }

    if (includeDiscs) {
        float clearElev = smoothstep(-0.02f, 0.20f, d.y) * (1.0f - env.rainFactor * 0.85f);
        float nightVis = saturate(max(env.nightFactor, f.skyColor.a * 0.9f)) * clearElev;
        float twiStarVis = smoothstep(0.22f, 0.65f, d.y) * env.sunsetFactor * 0.22f * clearElev;
        float starVis = max(nightVis, twiStarVis);
        VoxelCubeHit moonHit;
        moonHit.hit = false;
        moonHit.edgeAlpha = 0.0f;
        moonHit.faceN = float3(0.0f, 0.0f, -1.0f);
        moonHit.fuv = float2(0.5f, 0.5f);
        moonHit.faceId = 0;
        if ((nightVis > 0.01f || env.nightFactor > 0.001f) && cosMoon > 0.92f) {
            moonHit = intersectTiltedVoxelCube(d, moonDir, 0.058f, 0.72f, 0.58f, 0.28f);
        }
        float moonOcc = 1.0f - moonHit.edgeAlpha;

        if (starVis > 0.005f) {
            float skyDither = 0.5f;
            float3 milky = evalMilkyWay(d, f.timeSeconds);
            float3 aurora = evalAuroraBorealis(d, f.timeSeconds, skyDither);
            float3 meteors = evalShootingStars(d, f.timeSeconds);

            float starsHero = sharpStarLayer(d, 72.0f, 0.942f) * 2.15f;
            float starsMid = sharpStarLayer(d, 145.0f, 0.952f) * 1.15f;
            float starsFine = sharpStarLayer(d, 260.0f, 0.966f) * 0.68f;
            float starHue = hash13(floor(d * 72.0f));
            float3 starCol = lerp(float3(0.76f, 0.90f, 1.22f), float3(1.18f, 0.96f, 0.74f), smoothstep(0.45f, 0.92f, starHue));
            float twinkle = 0.80f + 0.20f * sin(f.timeSeconds * 2.2f + dot(floor(d * 72.0f), float3(12.3f, 45.6f, 78.9f)));

            sky += (milky + aurora + meteors) * nightVis * moonOcc
                 + (starCol * (starsHero + starsMid + starsFine) * twinkle) * starVis * moonOcc;
        }

        float horizonMask = smoothstep(-0.05f, 0.02f, d.y) * (1.0f - env.rainFactor * 0.90f);
        float sunVis = horizonMask * (1.0f - env.nightFactor * 0.95f);
        if (sunVis > 0.001f) {
            sky += evalOverworldSolarMieGlow(cosSun, env) * sunVis;
        }

        if (sunVis > 0.001f && cosSun > 0.94f) {
            float sunDiscRad = lerp(0.048f, 0.064f, saturate(env.sunsetFactor + env.goldenFactor * 0.5f));
            float sunDist = length(d - sunDir);
            float discMask = 1.0f - smoothstep(sunDiscRad * 0.82f, sunDiscRad * 1.08f, sunDist);
            if (discMask > 0.001f) {
                float coreMask = 1.0f - smoothstep(0.0f, sunDiscRad * 0.72f, sunDist);
                float3 sunDiscCol = lerp(float3(34.0f, 30.0f, 22.0f), float3(46.0f, 26.0f, 9.5f), saturate(env.sunsetFactor + env.goldenFactor * 0.45f));
                sunDiscCol += float3(18.0f, 15.0f, 9.0f) * coreMask;
                float rainCubeFade = 1.0f - smoothstep(0.25f, 0.75f, env.rainFactor);
                sky = lerp(sky, max(sky, sunDiscCol), discMask * sunVis * rainCubeFade);
            }
        }

        if (env.nightFactor > 0.005f) {
            sky += evalOverworldLunarHalo(cosMoon, env) * env.nightFactor * horizonMask;
        }

        if (moonHit.hit) {
            float3 moonCubeCol = evalLunarCubeSurface(moonHit);
            sky = lerp(sky, moonCubeCol, moonHit.edgeAlpha * env.nightFactor * horizonMask);
        }
    }

    return sky;
}

// C2-smooth quintic 2D noise (zero grid creases, zero spiderweb contours, zero cheese holes)
float noise2DC2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float a = hash12(i + float2(0.0f, 0.0f));
    float b = hash12(i + float2(1.0f, 0.0f));
    float c = hash12(i + float2(0.0f, 1.0f));
    float d = hash12(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float2 cloudRotOct(float2 p) {
    return float2(p.x * 1.64f - p.y * 1.24f + 13.1f, p.x * 1.24f + p.y * 1.64f + 7.7f);
}

// Fast 2-octave shadow density mean-matched to crisp broken stratocumulus
float evalPureCloudShadow(float2 xz, float hNorm, float2 wind, float baseThresh, float rain) {
    if (hNorm <= 0.001f || hNorm >= 0.999f) {
        return 0.0f;
    }
    float2 p0 = xz * 0.00175f + wind;
    float n0 = noise2DC2(p0);
    float n1 = noise2DC2(cloudRotOct(p0) * 1.15f);
    float macro = n0 * 0.56f + n1 * 0.44f;
    float threshEff = baseThresh + hNorm * hNorm * lerp(0.068f, 0.030f, rain) + lerp(0.095f, 0.045f, rain);
    float d = macro - threshEff;
    if (d <= 0.0f) {
        return 0.0f;
    }
    float cloudH = saturate((macro - baseThresh + 0.14f) * 2.4f);
    float vProf = smoothstep(0.0f, 0.14f, hNorm) * (1.0f - smoothstep(lerp(0.36f, 0.72f, cloudH), 1.0f, hNorm));
    return saturate(d * lerp(5.6f, 6.4f, rain)) * vProf * lerp(1.05f, 1.60f, rain);
}

// 5-octave domain-warped billow-eroded broken stratocumulus (exact zero-margin early-out + feathery filaments)
float evalPureCloudDensity(float2 xz, float hNorm, float2 wind, float baseThresh, float rain) {
    if (hNorm <= 0.001f || hNorm >= 0.999f) {
        return 0.0f;
    }
    float2 p0 = xz * 0.00175f + wind;
    float n0 = noise2DC2(p0);
    float n1 = noise2DC2(cloudRotOct(p0) * 1.15f);
    float macro = n0 * 0.56f + n1 * 0.44f;
    float threshEff = baseThresh + hNorm * hNorm * lerp(0.068f, 0.030f, rain);
    float excess = macro - threshEff;
    if (excess <= 0.0f) {
        return 0.0f;
    }

    float2 warp = float2(n0 - 0.5f, n1 - 0.5f) * 0.28f + float2(hNorm * 0.06f, -hNorm * 0.04f);
    float2 p2 = xz * 0.0046f + wind * 1.25f + warp;
    float n2 = noise2DC2(p2);
    float2 p3 = cloudRotOct(p2 * 1.48f) + float2(hNorm * 0.10f, hNorm * 0.07f);
    float n3 = noise2DC2(p3);
    float2 p4 = cloudRotOct(p3 * 1.45f);
    float n4 = noise2DC2(p4);
    float ridge3 = 1.0f - abs(n3 * 2.0f - 1.0f);
    float ridge4 = 1.0f - abs(n4 * 2.0f - 1.0f);
    float det = n2 * 0.36f + lerp(n3, ridge3, 0.55f) * 0.36f + lerp(n4, ridge4, 0.58f) * 0.28f;

    float d = excess - (1.0f - det) * lerp(0.24f, 0.10f, rain);
    if (d <= 0.0f) {
        return 0.0f;
    }
    float cloudH = saturate((macro - baseThresh + 0.14f) * 2.4f);
    float vProf = smoothstep(0.0f, 0.14f, hNorm) * (1.0f - smoothstep(lerp(0.36f, 0.72f, cloudH), 1.0f, hNorm));
    float dens = saturate(d * lerp(5.4f, 6.2f, rain));
    dens = dens * (0.34f + 0.66f * dens);
    return saturate(dens * vProf * lerp(1.08f, 1.72f, rain));
}

struct CloudTraceResult {
    float3 radiance;
    float transmittance;
};

// Layer A: Subtle high-altitude cirrus wisps (soft atmospheric layering)
CloudTraceResult evalOverworldCirrusClouds(float3 rayDir, MetalityFrame f, MeteorEnvFactors env) {
    CloudTraceResult outC;
    outC.radiance = float3(0.0f, 0.0f, 0.0f);
    outC.transmittance = 1.0f;

    float3 d = normalize(rayDir);
    if (d.y < 0.025f || env.rainFactor > 0.85f || !meteorFeatureClouds(f)) {
        return outC;
    }

    const float planetR = 36000.0f;
    const float hCirrus = 3400.0f;
    float b = planetR * d.y;
    float c0 = hCirrus * (2.0f * planetR + hCirrus);
    float t = c0 / (sqrt(b * b + c0) + b);

    float2 drift = float2(f.timeSeconds * 0.00075f, f.timeSeconds * 0.00032f);
    float2 p = (f.camWorldPos.xz + d.xz * t) * 0.00022f + drift;
    float2 rp = float2(p.x * 0.90f - p.y * 0.43f, p.x * 0.43f + p.y * 0.90f);
    float2 sp = float2(rp.x * 0.82f, rp.y * 1.25f);

    float c0n = noise2DC2(sp);
    float2 sp1 = float2(sp.x * 1.95f - sp.y * 0.32f + 5.3f, sp.x * 0.32f + sp.y * 1.95f + 2.1f);
    float c1n = noise2DC2(sp1);
    float envVal = c0n * 0.60f + c1n * 0.40f;
    if (envVal < 0.60f) {
        return outC;
    }

    float2 sp2 = float2(sp1.x * 2.08f - sp1.y * 0.36f + 9.1f, sp1.x * 0.36f + sp1.y * 2.08f + 4.7f);
    float c2n = noise2DC2(sp2);
    float2 sp3 = float2(sp2.x * 2.12f - sp2.y * 0.34f + 3.7f, sp2.x * 0.34f + sp2.y * 2.12f + 8.3f);
    float c3n = noise2DC2(sp3);
    float fVal = envVal * 0.68f + c2n * 0.20f + c3n * 0.12f;

    float wisp = saturate((fVal - 0.645f) * 3.8f);
    wisp = wisp * wisp * (3.0f - 2.0f * wisp);

    float distFade = (1.0f - smoothstep(6500.0f, 15500.0f, t)) * smoothstep(0.025f, 0.14f, d.y);
    float vis = (1.0f - env.rainFactor * 0.92f) * (1.0f - env.nightFactor * 0.90f) * distFade;
    float alpha = saturate(wisp * 0.14f * vis);
    if (alpha <= 0.001f) {
        return outC;
    }

    float3 sunDir = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 moonDir = normalize(f.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 lightDir = (sunDir.y < -0.05f) ? moonDir : sunDir;
    float cosTheta = dot(d, lightDir);
    float fwd = 0.25f + 1.15f * henyeyGreenstein(cosTheta, 0.62f);

    float3 col = lerp(float3(1.82f, 1.88f, 1.98f), float3(2.40f, 1.48f, 0.86f), env.goldenFactor);
    col = lerp(col, float3(2.90f, 1.28f, 0.58f), saturate(env.sunsetFactor * 0.92f));
    col = lerp(col, float3(0.42f, 0.32f, 0.52f), env.twilightFactor * 0.65f);
    col = lerp(col, float3(0.012f, 0.018f, 0.036f), env.nightFactor);
    col *= (0.76f + 0.30f * fwd);

    outC.radiance = col * alpha;
    outC.transmittance = 1.0f - alpha;
    return outC;
}

// Layer B: Wispy Layered Volumetric Stratocumulus (painterly silver-lavender undersides, warm sunset rims & dark night clouds)
CloudTraceResult sampleVolumetricCloudsNAt(float3 rayDir, float2 screenPx, MetalityFrame f, MeteorEnvFactors env, int stepCap, bool singleSunTap) {
    CloudTraceResult outC;
    outC.radiance = float3(0.0f, 0.0f, 0.0f);
    outC.transmittance = 1.0f;

    float3 d = normalize(rayDir);
    if (d.y < 0.015f || !meteorFeatureClouds(f)) {
        return outC;
    }

    const float planetR = 36000.0f;
    const float cloudThick = 128.0f;
    float relBaseH = max(560.0f - f.camWorldPos.y * 0.25f, 440.0f);
    float relTopH = relBaseH + cloudThick;
    float b = planetR * d.y;
    float c0 = relBaseH * (2.0f * planetR + relBaseH);
    float c1 = relTopH * (2.0f * planetR + relTopH);
    float tStart = c0 / (sqrt(b * b + c0) + b);
    float tEnd = c1 / (sqrt(b * b + c1) + b);

    const float distFadeStart = 2800.0f;
    const float distFadeEnd = 9600.0f;
    if (tStart > distFadeEnd) {
        return outC;
    }

    float fullSpan = max(tEnd - tStart, 1.0f);
    tEnd = min(tEnd, tStart + 420.0f);
    float clippedFrac = (tEnd - tStart) / fullSpan;

    int steps = clamp(stepCap, 4, 8);
    float stepSize = (tEnd - tStart) / float(steps);
    float hStep = clippedFrac / float(steps);
    float elevT = smoothstep(0.05f, 0.55f, d.y);
    float effStep = stepSize * lerp(0.48f, 1.08f, elevT);

    float3 sunDir = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 moonDir = normalize(f.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 lightDir = (sunDir.y < -0.05f) ? moonDir : sunDir;
    float cosTheta = dot(d, lightDir);
    float phase = lerp(henyeyGreenstein(cosTheta, -0.22f), henyeyGreenstein(cosTheta, 0.78f), 0.68f);

    float3 sunCol = lerp(float3(2.20f, 2.12f, 2.02f), float3(3.35f, 1.76f, 0.90f), env.goldenFactor);
    sunCol = lerp(sunCol, float3(4.10f, 1.56f, 0.58f), saturate(env.sunsetFactor * 0.92f));
    sunCol = lerp(sunCol, float3(0.18f, 0.21f, 0.26f), env.rainFactor * 0.92f);
    sunCol = lerp(sunCol, float3(0.022f, 0.032f, 0.058f) * (0.62f + 0.38f * env.moonFullness) * lerp(1.0f, 0.30f, env.rainFactor), env.nightFactor);

    float3 ambBottom = lerp(float3(0.46f, 0.44f, 0.56f), float3(0.50f, 0.34f, 0.42f), env.goldenFactor);
    ambBottom = lerp(ambBottom, float3(0.44f, 0.24f, 0.30f), env.sunsetFactor);
    ambBottom = lerp(ambBottom, float3(0.12f, 0.10f, 0.22f), env.twilightFactor * 0.55f);
    float3 ambTop = lerp(float3(1.14f, 1.12f, 1.18f), float3(1.18f, 0.78f, 0.66f), env.goldenFactor);
    ambTop = lerp(ambTop, float3(1.04f, 0.54f, 0.48f), env.sunsetFactor);
    ambTop = lerp(ambTop, float3(0.22f, 0.18f, 0.32f), env.twilightFactor * 0.55f);
    ambBottom = lerp(ambBottom, float3(0.13f, 0.15f, 0.19f), env.rainFactor * 0.92f) * lerp(1.0f, 0.72f, env.thunderFactor);
    ambTop = lerp(ambTop, float3(0.24f, 0.27f, 0.32f), env.rainFactor * 0.92f) * lerp(1.0f, 0.72f, env.thunderFactor);
    ambBottom = lerp(ambBottom, float3(0.0045f, 0.0070f, 0.014f), env.nightFactor);
    ambTop = lerp(ambTop, float3(0.0095f, 0.0145f, 0.026f), env.nightFactor);

    float trans = 1.0f;
    float3 accum = float3(0.0f, 0.0f, 0.0f);
    float jitter = 0.5f;
    if (screenPx.x >= 0.0f) {
        uint bx = uint(screenPx.x) & 1u;
        uint by = uint(screenPx.y) & 1u;
        uint bayer = ((bx ^ by) << 1u) | by;
        jitter = (float(bayer) + 0.5f) * 0.25f;
    }
    float nightClear = env.nightFactor * (1.0f - env.rainFactor);
    float horizonTighten = (1.0f - elevT) * 0.014f * (1.0f - env.rainFactor);
    float baseThresh = lerp(0.398f + 0.015f * nightClear + horizonTighten, 0.29f, env.rainFactor);
    float alphaCoeff = lerp(0.026f * (1.0f - 0.16f * nightClear), 0.044f, env.rainFactor);
    float hgScale = lerp(lerp(2.05f + 0.85f * saturate(env.sunsetFactor + env.goldenFactor * 0.6f), 0.28f, env.rainFactor), 1.05f, env.nightFactor);
    float beerScale = lerp(lerp(0.95f, 0.68f, env.rainFactor), 0.48f, env.nightFactor);
    float multiScale = lerp(0.55f, 0.32f, env.rainFactor);
    float tauGain = lerp(lerp(1.08f, 1.40f, env.rainFactor), 0.72f, env.nightFactor);
    float aoBase = lerp(0.74f, 0.54f, env.rainFactor);

    float2 wind = float2(f.timeSeconds * 0.0020f, f.timeSeconds * 0.00085f);
    float invThick = 1.0f / cloudThick;
    float sunH1 = (lightDir.y * 28.0f) * invThick;
    float sunH2 = (lightDir.y * 82.0f) * invThick;
    float2 sunXZ1 = lightDir.xz * 28.0f;
    float2 sunXZ2 = lightDir.xz * 82.0f;

    for (int i = 0; i < 8; ++i) {
        if (i >= steps || trans < 0.03f) {
            break;
        }
        float fi = float(i) + jitter;
        float t = tStart + fi * stepSize;
        float hNorm = saturate(fi * hStep);
        float2 xz = f.camWorldPos.xz + d.xz * t;

        float dens = evalPureCloudDensity(xz, hNorm, wind, baseThresh, env.rainFactor);
        if (dens > 0.004f) {
            float s1 = evalPureCloudShadow(xz + sunXZ1, hNorm + sunH1, wind, baseThresh, env.rainFactor);
            float s2 = (singleSunTap || dens < 0.10f || t > 2200.0f) ? (s1 * 0.85f)
                : evalPureCloudShadow(xz + sunXZ2, hNorm + sunH2, wind, baseThresh, env.rainFactor);
            float tau = (s1 * 0.90f + s2 * 1.75f) * tauGain;

            float beer = exp(-tau * beerScale);
            float powder = 1.0f - 0.38f * exp(-dens * 3.8f);
            float multi = exp(-tau * 0.24f) * multiScale;
            float directEnergy = beer * lerp(0.78f, 1.0f, powder) * (0.44f + hgScale * phase) + multi * 0.48f;

            float hSmooth = smoothstep(0.05f, 0.78f, hNorm);
            float ao = lerp(aoBase, 1.0f, hSmooth);
            float3 col = sunCol * directEnergy + lerp(ambBottom, ambTop, hSmooth) * ao;

            float sampleAlpha = 1.0f - exp(-dens * effStep * alphaCoeff);
            accum += trans * sampleAlpha * col;
            trans *= (1.0f - sampleAlpha);
        }
    }

    float farMeltT = smoothstep(1800.0f, distFadeEnd, tStart);
    float3 farSkyHaze = lerp(float3(0.78f, 0.84f, 0.94f), float3(1.24f, 0.64f, 0.30f), env.goldenFactor);
    farSkyHaze = lerp(farSkyHaze, float3(1.58f, 0.64f, 0.22f), env.sunsetFactor);
    farSkyHaze = lerp(farSkyHaze, float3(0.16f, 0.19f, 0.24f), env.rainFactor * 0.86f);
    farSkyHaze = lerp(farSkyHaze, float3(0.016f, 0.024f, 0.042f), env.nightFactor);
    accum = lerp(accum, farSkyHaze * (1.0f - trans), farMeltT * 0.65f);

    float aerialFade = (1.0f - smoothstep(distFadeStart, distFadeEnd, tStart)) * smoothstep(0.015f, 0.095f, d.y);
    outC.radiance = accum * aerialFade;
    outC.transmittance = lerp(1.0f, trans, aerialFade);
    return outC;
}

CloudTraceResult sampleVolumetricCloudsN(float3 rayDir, MetalityFrame f, MeteorEnvFactors env, int stepCap, bool singleSunTap) {
    return sampleVolumetricCloudsNAt(rayDir, float2(-1.0f, -1.0f), f, env, stepCap, singleSunTap);
}

CloudTraceResult sampleVolumetricClouds(float3 rayDir, MetalityFrame f, MeteorEnvFactors env) {
    uint tier = meteorShadowTier(f);
    int steps = (tier >= 3u) ? 6 : ((tier >= 2u) ? 5 : 4);
    return sampleVolumetricCloudsN(rayDir, f, env, steps, tier < 2u);
}

float3 evalNetherSky(float3 dir, MetalityFrame f, MeteorEnvFactors env) {
    float3 d = normalize(dir);
    float swirl = fbm2D(d.xz * 3.2f + float2(f.timeSeconds * 0.06f, -f.timeSeconds * 0.04f));
    float y = d.y;

    // Crimson / Nether Wastes deeper glowing magma haze (high saturation orange-red, darker ash ceiling)
    float3 crimsonCeiling = float3(0.055f, 0.010f, 0.008f);
    float3 crimsonMid = float3(0.32f, 0.042f, 0.012f);
    float3 crimsonLavaGlow = float3(0.95f, 0.16f, 0.018f);
    float3 crimsonSky = lerp(crimsonLavaGlow, crimsonMid, smoothstep(-0.35f, 0.18f, y + swirl * 0.15f));
    crimsonSky = lerp(crimsonSky, crimsonCeiling, smoothstep(0.12f, 0.85f, y));

    // Soul Sand Valley cool teal-cyan mist
    float3 soulCeiling = float3(0.035f, 0.13f, 0.16f);
    float3 soulMist = float3(0.14f, 0.54f, 0.56f);
    float3 soulLavaHorizon = float3(0.24f, 0.68f, 0.66f);
    float3 soulSky = lerp(soulLavaHorizon, soulMist, smoothstep(-0.25f, 0.25f, y + swirl * 0.18f));
    soulSky = lerp(soulSky, soulCeiling, smoothstep(0.20f, 0.88f, y));

    // Warped Forest violet-teal glow
    float3 warpedSky = lerp(float3(0.10f, 0.30f, 0.34f), float3(0.16f, 0.05f, 0.30f), smoothstep(-0.15f, 0.65f, y + swirl * 0.15f));

    return crimsonSky * env.netherCrimsonFactor + soulSky * env.netherSoulFactor + warpedSky * env.netherWarpedFactor;
}

float3 evalEndSkyAndGargantua(float3 dir, MetalityFrame f) {
    float3 d = normalize(dir);

    float3 bhDir = getMeteorBlackHoleDir();
    float3 upRef = float3(0.0f, 1.0f, 0.0f);
    float3 bhRight = normalize(cross(upRef, bhDir));
    float3 bhUp = normalize(cross(bhDir, bhRight));

    float cosA = clamp(dot(d, bhDir), -1.0f, 1.0f);
    float angle = acos(cosA);

    float2 bhPlane = float2(dot(d, bhRight), dot(d, bhUp));
    float tiltCos = 0.90f;
    float tiltSin = 0.436f;
    float2 bhTilted = float2(bhPlane.x * tiltCos - bhPlane.y * tiltSin,
                             bhPlane.x * tiltSin + bhPlane.y * tiltCos);

    float photonRadius = 0.175f;
    float lensWarp = 0.028f / max(angle - photonRadius * 0.68f, 0.025f);
    float2 planeDir = (length(bhPlane) > 1e-4f) ? normalize(bhPlane) : float2(1.0f, 0.0f);
    float3 lensedDir = normalize(d - (bhRight * planeDir.x + bhUp * planeDir.y) * clamp(lensWarp, 0.0f, 0.65f));

    float nebNoise1 = fbm3D(lensedDir * 2.6f + float3(0.0f, 0.0f, f.timeSeconds * 0.01f));
    float nebNoise2 = fbm3D(lensedDir * 5.2f + float3(4.1f, -2.7f, 1.8f));
    float nebBand = exp(-abs(lensedDir.y * 1.4f + nebNoise1 * 0.55f - 0.15f) * 3.1f);
    float horizonMist = exp(-abs(d.y) * 3.6f);

    float3 endZenith = float3(0.028f, 0.012f, 0.062f);
    float3 endNebulaA = float3(0.32f, 0.08f, 0.56f);
    float3 endNebulaB = float3(0.72f, 0.22f, 0.88f);
    float3 endHorizon = float3(0.56f, 0.28f, 0.76f);

    float3 sky = lerp(endZenith, endNebulaA, nebBand * 0.75f + nebNoise2 * 0.25f);
    sky += endNebulaB * smoothstep(0.45f, 0.92f, nebBand * nebNoise1 * 2.1f) * 0.75f;
    sky = lerp(sky, endHorizon, horizonMist * 0.42f);

    float stars = starFieldLayer(lensedDir, 95.0f, 0.91f) * 1.6f + starFieldLayer(lensedDir, 195.0f, 0.95f) * 1.0f;
    sky += float3(0.92f, 0.86f, 1.15f) * stars * smoothstep(photonRadius * 0.90f, photonRadius * 1.35f, angle);

    if (cosA > 0.25f) {
        float2 diskCoord = float2(bhTilted.x, bhTilted.y * 3.85f);
        float diskR = length(diskCoord);
        float diskSwirl = fbm2D(float2(atan2(diskCoord.y, diskCoord.x) * 2.2f + f.timeSeconds * 0.35f, diskR * 14.0f));
        float diskShape = smoothstep(photonRadius * 0.86f, photonRadius * 1.06f, diskR)
                        * (1.0f - smoothstep(0.17f, 0.52f, diskR));
        float doppler = clamp(1.0f + bhTilted.x * 1.45f, 0.65f, 1.55f);

        float ringDist = abs(angle - photonRadius * 1.04f);
        float photonRing = exp(-ringDist * 48.0f) * 2.8f + exp(-abs(angle - photonRadius * 1.38f) * 18.0f) * 0.75f;
        float archSwirl = fbm2D(float2(atan2(bhTilted.y, bhTilted.x) * 3.0f - f.timeSeconds * 0.25f, angle * 16.0f));
        float outerHalo = (1.0f - smoothstep(photonRadius * 0.95f, 0.48f, angle))
                        * smoothstep(photonRadius * 0.85f, photonRadius * 1.12f, angle)
                        * (0.55f + 0.55f * archSwirl);

        float heat = saturate(1.2f - (angle - photonRadius) * 3.8f);
        float3 diskColor = lerp(float3(0.88f, 0.42f, 1.45f), float3(3.4f, 2.7f, 4.2f), heat);
        float3 archColor = lerp(float3(0.58f, 0.25f, 1.08f), float3(1.65f, 1.25f, 2.35f), archSwirl);

        float rainbowBand = exp(-abs(angle - photonRadius * 1.52f) * 22.0f);
        float3 spectrum = float3(
            0.5f + 0.5f * cos((angle * 35.0f) + 0.0f),
            0.5f + 0.5f * cos((angle * 35.0f) + 2.09f),
            0.5f + 0.5f * cos((angle * 35.0f) + 4.18f)
        );
        sky += spectrum * rainbowBand * 0.16f;

        float concentric = 0.65f + 0.35f * sin(angle * 95.0f - f.timeSeconds * 1.2f + archSwirl * 5.0f);
        sky += archColor * outerHalo * concentric * 0.95f;
        sky += diskColor * diskShape * (0.75f + 0.65f * diskSwirl) * doppler * 0.65f;
        sky += float3(2.8f, 2.2f, 3.6f) * photonRing;

        float horizonVoid = smoothstep(photonRadius * 0.92f, photonRadius * 0.99f, angle);
        sky = lerp(float3(0.001f, 0.0005f, 0.003f), sky, horizonVoid);
    }

    return sky;
}

struct SoftSkyResult {
    float3 radiance;
    float cloudTrans;
};

SoftSkyResult evalOverworldSoftSkyAndClouds(float3 dir, MetalityFrame f, MeteorEnvFactors env, bool withClouds) {
    SoftSkyResult res;
    float3 d = normalize(dir);
    float3 sky = evalOverworldSkyBase(d, f, env, false);
    res.cloudTrans = 1.0f;
    if (withClouds && meteorFeatureClouds(f)) {
        CloudTraceResult cir = evalOverworldCirrusClouds(d, f, env);
        sky = sky * cir.transmittance + cir.radiance;
        CloudTraceResult c = sampleVolumetricClouds(d, f, env);
        res.cloudTrans = cir.transmittance * c.transmittance;
        sky = sky * c.transmittance + c.radiance;
    }
    res.radiance = sky;
    return res;
}

float3 evalOverworldCrispCelestials(float3 dir, MetalityFrame f, MeteorEnvFactors env, float3 softSky, float cloudTrans) {
    float3 d = normalize(dir);
    float3 sky = softSky;
    float3 sunDir = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 moonDir = normalize(f.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float cosSun = dot(d, sunDir);
    float cosMoon = dot(d, moonDir);

    float2 skyUv = worldToScreenUv(f, d * 100.0f);
    float2 skyPx = floor(skyUv * float2(float(f.width), float(f.height)));
    float2 skyDith = pcg2dHash01(uint2(max(skyPx, float2(0.0f, 0.0f))));

    float clearElev = smoothstep(-0.02f, 0.20f, d.y) * (1.0f - env.rainFactor * 0.85f);
    float nightVis = saturate(max(env.nightFactor, f.skyColor.a * 0.9f)) * clearElev;
    float twiStarVis = smoothstep(0.22f, 0.65f, d.y) * env.sunsetFactor * 0.22f * clearElev;
    float starVis = max(nightVis, twiStarVis);
    VoxelCubeHit moonHit;
    moonHit.hit = false;
    moonHit.edgeAlpha = 0.0f;
    moonHit.faceN = float3(0.0f, 0.0f, -1.0f);
    moonHit.fuv = float2(0.5f, 0.5f);
    moonHit.faceId = 0;
    if ((nightVis > 0.01f || env.nightFactor > 0.001f) && cosMoon > 0.92f) {
        moonHit = intersectTiltedVoxelCube(d, moonDir, 0.058f, 0.72f, 0.58f, 0.28f);
    }
    float moonOcc = 1.0f - moonHit.edgeAlpha;

    // 1.0x crisp night sky: Milky Way, pole-free aurora ribbons, shooting stars, sharp stars (0.00 ms in daytime!)
    if (starVis > 0.005f) {
        float3 milky = evalMilkyWay(d, f.timeSeconds);
        float3 aurora = evalAuroraBorealis(d, f.timeSeconds, skyDith.x);
        float3 meteors = evalShootingStars(d, f.timeSeconds);
        float starsHero = sharpStarLayer(d, 72.0f, 0.942f) * 2.15f;
        float starsMid = sharpStarLayer(d, 145.0f, 0.952f) * 1.15f;
        float starsFine = sharpStarLayer(d, 260.0f, 0.966f) * 0.68f;
        float starHue = hash13(floor(d * 72.0f));
        float3 starCol = lerp(float3(0.76f, 0.90f, 1.22f), float3(1.18f, 0.96f, 0.74f), smoothstep(0.45f, 0.92f, starHue));
        float twinkle = 0.80f + 0.20f * sin(f.timeSeconds * 2.2f + dot(floor(d * 72.0f), float3(12.3f, 45.6f, 78.9f)));
        sky += (milky + aurora + meteors) * nightVis * moonOcc * cloudTrans
             + (starCol * (starsHero + starsMid + starsFine) * twinkle) * starVis * moonOcc * cloudTrans;
    }

    float horizonMask = smoothstep(-0.05f, 0.02f, d.y) * (1.0f - env.rainFactor * 0.90f);
    float sunVis = horizonMask * (1.0f - env.nightFactor * 0.95f);
    if (sunVis > 0.001f) {
        // 1.0x analytic C-infinity smooth solar Mie halo (veils softly through thin clouds)
        sky += evalOverworldSolarMieGlow(cosSun, env) * sunVis * lerp(0.38f, 1.0f, cloudTrans);
    }

    if (sunVis > 0.001f && cosSun > 0.94f) {
        float sunDiscRad = lerp(0.048f, 0.064f, saturate(env.sunsetFactor + env.goldenFactor * 0.5f));
        float sunDist = length(d - sunDir);
        float discMask = 1.0f - smoothstep(sunDiscRad * 0.82f, sunDiscRad * 1.08f, sunDist);
        if (discMask > 0.001f) {
            float coreMask = 1.0f - smoothstep(0.0f, sunDiscRad * 0.72f, sunDist);
            float3 sunDiscCol = lerp(float3(34.0f, 30.0f, 22.0f), float3(46.0f, 26.0f, 9.5f), saturate(env.sunsetFactor + env.goldenFactor * 0.45f));
            sunDiscCol += float3(18.0f, 15.0f, 9.0f) * coreMask;
            float sunCloudVis = lerp(0.18f, 1.0f, smoothstep(0.04f, 0.48f, cloudTrans));
            float rainCubeFade = 1.0f - smoothstep(0.25f, 0.75f, env.rainFactor);
            sky = lerp(sky, max(sky, sunDiscCol), discMask * sunVis * sunCloudVis * rainCubeFade);
        }
    }

    if (env.nightFactor > 0.005f) {
        sky += evalOverworldLunarHalo(cosMoon, env) * env.nightFactor * horizonMask * lerp(0.35f, 1.0f, cloudTrans);
    }

    if (moonHit.hit) {
        float3 moonCubeCol = evalLunarCubeSurface(moonHit);
        sky = lerp(sky, moonCubeCol, moonHit.edgeAlpha * env.nightFactor * horizonMask * smoothstep(0.05f, 0.55f, cloudTrans));
    }

    // Exact 1-ULP Roberts TPDF pre-dither matched to RG11B10F hdrLit (6-bit R/G, 5-bit B mantissa) — mathematically zero concentric rings
    float maxCh = max(sky.r, max(sky.g, sky.b));
    if (maxCh > 0.008f && maxCh < 3.0f) {
        float tri = skyDith.x - skyDith.y;
        float3 ulp = exp2(floor(log2(max(sky, float3(1e-4f, 1e-4f, 1e-4f))))) * float3(1.0f / 64.0f, 1.0f / 64.0f, 1.0f / 32.0f);
        sky = max(sky + tri * min(ulp, float3(0.016f, 0.016f, 0.032f)), float3(0.0f, 0.0f, 0.0f));
    }
    return sky;
}

// Hillaire (2020) non-linear horizon-concentrated Sky-View LUT parameterization (192x96)
float3 skyLutUvToDir(float2 uv) {
    float phi = (uv.x - 0.5f) * METEOR_TAU;
    float vAdj = uv.y - 0.5f;
    float signV = (vAdj >= 0.0f) ? 1.0f : -1.0f;
    float v2 = vAdj * 2.0f;
    float lat = signV * (v2 * v2) * (0.5f * METEOR_PI);
    float cosLat = cos(lat);
    return normalize(float3(cosLat * cos(phi), sin(lat), cosLat * sin(phi)));
}

float2 skyDirToLutUv(float3 dir) {
    float3 d = normalize(dir);
    float phi = atan2(d.z, d.x);
    float u = phi * (1.0f / METEOR_TAU) + 0.5f;
    float lat = asin(clamp(d.y, -1.0f, 1.0f));
    float signLat = (lat >= 0.0f) ? 1.0f : -1.0f;
    float v = 0.5f + 0.5f * signLat * sqrt(abs(lat) * (2.0f / METEOR_PI));
    // Clamp V to texel centers [0.5/96, 95.5/96] so linear_repeat wraps azimuth cleanly without zenith/nadir bleed
    v = clamp(v, 0.5f / 96.0f, 95.5f / 96.0f);
    return float2(u, v);
}

half3 sampleSkyLut(Texture2D<half4> lutTex, float3 dir) {
    float2 uv = skyDirToLutUv(dir);
    return lutTex.Sample(metality_linear_repeat, uv).rgb;
}

float3 evalOverworldHorizonFogColor(float3 rayDir, Texture2D<half4> lutTex, MetalityFrame f, MeteorEnvFactors env) {
    float3 skyBg = float3(sampleSkyLut(lutTex, rayDir));
    float3 sunDir = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float horizonMask = smoothstep(-0.05f, 0.02f, rayDir.y) * (1.0f - env.rainFactor * 0.90f);
    float sunVis = horizonMask * (1.0f - env.nightFactor * 0.95f);
    if (sunVis > 0.001f) {
        float cosSun = dot(rayDir, sunDir);
        float uSun = max(1.0f - cosSun, 0.0f);
        float aureole = 0.86f / pow(1.0f + uSun * 42.0f, 1.50f);
        float broad = 0.16f / (1.0f + uSun * 8.5f);
        float warmT = saturate(env.sunsetFactor + env.goldenFactor * 0.65f);
        float3 aurCol = lerp(float3(1.12f, 1.00f, 0.84f), float3(2.25f, 1.02f, 0.36f), warmT);
        aurCol = lerp(aurCol, float3(2.65f, 1.04f, 0.28f), env.sunsetFactor);
        float3 broadCol = lerp(float3(0.98f, 0.92f, 0.84f), float3(1.80f, 0.84f, 0.34f), warmT);
        skyBg += (aurCol * aureole + broadCol * broad) * sunVis;
    }
    return skyBg;
}

float3 evalDirectionalSkyIrradiance(float3 surfNormal, MetalityFrame f, MeteorEnvFactors env) {
    if (f.dimensionId == -1) {
        return float3(0.56f, 0.18f, 0.05f) * env.netherCrimsonFactor
             + float3(0.16f, 0.54f, 0.58f) * env.netherSoulFactor
             + float3(0.12f, 0.58f, 0.52f) * env.netherWarpedFactor;
    }
    if (f.dimensionId == 1) {
        return float3(0.28f, 0.14f, 0.46f);
    }

    // Uniform-only sky dome parameters (hoisted to uniform registers by Metal)
    float3 sunDir = normalize(f.sunWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 moonDir = normalize(f.moonWorldDir.xyz + float3(0.0f, 1e-5f, 0.0f));
    float3 sunHorizDir = normalize(float3(sunDir.x, max(sunDir.y, 0.18f), sunDir.z));

    float wDay = env.dayFactor;
    float wGold = env.goldenFactor;
    float wSet = env.sunsetFactor * 1.10f;
    float wTwi = env.twilightFactor * 0.72f;
    float wNight = env.nightFactor;
    float invW = 1.0f / (wDay + wGold + wSet + wTwi + wNight + 1e-4f);

    float3 horizBase = (float3(0.54f, 0.68f, 0.96f) * wDay
                      + float3(1.24f, 0.64f, 0.30f) * wGold
                      + float3(1.58f, 0.64f, 0.22f) * wSet
                      + float3(0.40f, 0.21f, 0.28f) * wTwi
                      + float3(0.016f, 0.024f, 0.042f) * wNight) * invW;
    float3 zenBase   = (float3(0.11f, 0.30f, 0.78f) * wDay
                      + float3(0.20f, 0.22f, 0.46f) * wGold
                      + float3(0.26f, 0.14f, 0.26f) * wSet
                      + float3(0.045f, 0.048f, 0.130f) * wTwi
                      + float3(0.0028f, 0.0052f, 0.014f) * wNight) * invW;
    float3 azBase    = (float3(0.22f, 0.16f, 0.13f) * wDay
                      + float3(0.42f, 0.20f, 0.05f) * wGold
                      + float3(0.95f, 0.36f, 0.06f) * wSet) * invW;

    float3 srLin = f.sunriseColor.rgb * f.sunriseColor.rgb;
    horizBase += srLin * (f.sunriseColor.a * env.sunsetFactor * 0.18f);

    float rainDayScale = lerp(0.055f, 1.0f, 1.0f - env.nightFactor * 0.945f) * lerp(1.0f, 0.68f, env.thunderFactor);
    float3 rainTint = lerp(float3(1.0f), float3(1.22f, 0.88f, 0.72f), env.sunsetFactor * 0.45f) * rainDayScale;
    float rainMix = env.rainFactor * 0.86f;
    horizBase = lerp(horizBase, float3(0.32f, 0.37f, 0.44f) * rainTint, rainMix);
    zenBase   = lerp(zenBase,   float3(0.22f, 0.26f, 0.33f) * rainTint, rainMix);
    azBase   *= (1.0f - rainMix);

    float warmFactor = saturate(env.sunsetFactor + env.goldenFactor * 0.55f);
    float lutGain = lerp(lerp(0.96f, 0.92f, warmFactor), 0.94f, env.rainFactor);
    float domeVis = smoothstep(-0.10f, 0.08f, sunDir.y) * (1.0f - env.nightFactor) * (1.0f - env.rainFactor * 0.82f);
    float3 domeWarmGain = lerp(float3(0.16f, 0.15f, 0.13f), float3(0.54f, 0.24f, 0.075f), warmFactor)
                        * (domeVis * lerp(0.65f, 1.12f, saturate(env.sunsetFactor + env.goldenFactor * 0.65f)));
    float3 coolBase = float3(0.056f, 0.084f, 0.185f)
                    * (saturate(env.goldenFactor * 0.70f + env.sunsetFactor + env.twilightFactor)
                    * (1.0f - env.nightFactor * 0.75f) * (1.0f - env.rainFactor * 0.75f));
    float3 nightBase = float3(0.026f, 0.042f, 0.084f)
                     * ((0.72f + 0.28f * env.moonFullness) * env.nightFactor * lerp(1.0f, 0.55f, env.rainFactor));

    float3 mcSkySrgb = clamp(f.skyColor.rgb, float3(0.02f), float3(1.0f));
    float3 mcSkyLin = mcSkySrgb * mcSkySrgb;
    float3 mcHueGain = lerp(float3(1.0f), clamp(mcSkyLin / max(luminance(mcSkyLin), 0.05f), float3(0.65f), float3(1.45f)),
                            0.12f * env.dayFactor * (1.0f - env.rainFactor));
    float thunderScale = 1.0f - env.thunderFactor * 0.22f;

    // Minimal per-pixel directional evaluation (only surfNormal-dependent terms)
    float ndotSunH = dot(surfNormal, sunHorizDir);
    float yT = clamp(surfNormal.y * 0.35f + 0.40f, 0.05f, 0.85f);
    float azGlow = max(ndotSunH * 0.5f + 0.5f, 0.0f);
    float3 lutSky = lerp(horizBase + azBase * (azGlow * azGlow), zenBase, yT);

    float sunSide = 0.32f + 0.68f * smoothstep(-0.35f, 0.85f, ndotSunH);
    float antiSunSide = smoothstep(0.30f, -0.55f, ndotSunH);
    float3 baseIrr = (lutSky * lutGain + domeWarmGain * sunSide + coolBase * antiSunSide) * mcHueGain;

    float moonSide = 0.55f + 0.45f * smoothstep(-0.30f, 0.75f, dot(surfNormal, moonDir));
    float3 result = lerp(baseIrr, max(lutSky * 0.88f, float3(0.0f)) + nightBase * moonSide, env.nightFactor * 0.82f);
    return max(result * thunderScale, float3(0.002f, 0.003f, 0.006f));
}

// Single crisp bilinear sample over 0.5x swept cirrus + wispy volumetric stratocumulus (radiance.rgb, cloudAlpha)
half4 sampleCloudsQres(Texture2D<half4> cloudsTex, float2 uv) {
    return cloudsTex.Sample(metality_linear_clamp, uv);
}

float3 evalDimensionSky(float3 dir, MetalityFrame f, MeteorEnvFactors env, bool withClouds) {
    if (f.dimensionId == -1) {
        return evalNetherSky(dir, f, env);
    }
    if (f.dimensionId == 1) {
        return evalEndSkyAndGargantua(dir, f);
    }
    float3 sky = evalOverworldSkyBase(dir, f, env, true);
    if (withClouds && meteorFeatureClouds(f)) {
        CloudTraceResult cir = evalOverworldCirrusClouds(dir, f, env);
        sky = sky * cir.transmittance + cir.radiance;
        CloudTraceResult c = sampleVolumetricClouds(dir, f, env);
        sky = sky * c.transmittance + c.radiance;
    }
    return sky;
}

float3 evalDimensionSkyFast(float3 dir, MetalityFrame f, MeteorEnvFactors env, bool withClouds) {
    if (f.dimensionId == -1) {
        return evalNetherSky(dir, f, env);
    }
    if (f.dimensionId == 1) {
        return evalEndSkyAndGargantua(dir, f);
    }
    float3 sky = evalOverworldSkyBase(dir, f, env, false);
    if (withClouds && meteorFeatureClouds(f)) {
        CloudTraceResult cir = evalOverworldCirrusClouds(dir, f, env);
        sky = sky * cir.transmittance + cir.radiance;
        CloudTraceResult c = sampleVolumetricCloudsN(dir, f, env, 6, true);
        sky = sky * c.transmittance + c.radiance;
    }
    return sky;
}
