struct Constants
{
    uint Width;

    uint Height;

    float Time;

    float Padding;

    DescriptorHandle<WTexture2D<float4>> Output;
};

ConstantBuffer<Constants> constants;

float SmoothMin(float a, float b, float k)
{
    float h = saturate(0.5 + 0.5 * (b - a) / k);

    return lerp(b, a, h) - k * h * (1.0 - h);
}

float MapScene(float3 p, float t)
{
    float d = length(p - float3(0.0, sin(t * 0.85) * 0.14, 0.0)) - 0.54;

    for (int i = 0; i < 5; i++)
    {
        float fi = float(i);
        float angle = t * (0.68 + fi * 0.14) + fi * 1.2566371;
        float radius = 0.76 + 0.18 * sin(t * 0.95 + fi * 1.7);
        float3 center = float3(cos(angle) * radius, sin(t * 1.05 + fi * 2.15) * 0.50, sin(angle) * radius * 0.78);
        float sphere = length(p - center) - (0.31 + 0.05 * sin(fi * 2.1 + t));

        d = SmoothMin(d, sphere, 0.44);
    }

    return d;
}

float3 CalcNormal(float3 p, float t)
{
    const float2 Epsilon = float2(0.0015, -0.0015);

    return normalize(Epsilon.xyy * MapScene(p + Epsilon.xyy, t) + Epsilon.yyx * MapScene(p + Epsilon.yyx, t) + Epsilon.yxy * MapScene(p + Epsilon.yxy, t) + Epsilon.xxx * MapScene(p + Epsilon.xxx, t));
}

float CalcSoftShadow(float3 origin, float3 lightDir, float time)
{
    float shadow = 1.0;
    float t = 0.02;
    for (int i = 0; i < 16; i++)
    {
        float h = MapScene(origin + lightDir * t, time);
        shadow = min(shadow, 8.0 * h / t);
        if (shadow < 0.02 || t > 2.5)
        {
            break;
        }

        t += clamp(h, 0.02, 0.20);
    }

    return saturate(shadow);
}

float3 SampleBackdrop(float2 ndc, float3 dir)
{
    float y = saturate(dir.y * 0.5 + 0.5);
    float3 bg = lerp(float3(0.006, 0.010, 0.022), float3(0.015, 0.026, 0.054), y);
    float halo = exp(-dot(ndc, ndc) * 1.55);
    bg += float3(0.032, 0.068, 0.145) * halo;

    return bg;
}

float3 SampleStudioEnv(float3 dir)
{
    float y = dir.y;
    float3 floorColor = float3(0.04, 0.06, 0.12);
    float3 horizonColor = float3(0.32, 0.46, 0.68);
    float3 zenithColor = float3(0.14, 0.24, 0.48);
    float3 env = y >= 0.0 ? lerp(horizonColor, zenithColor, pow(saturate(y), 0.55)) : lerp(horizonColor, floorColor, pow(saturate(-y), 0.45));

    float horizonRibbon = exp(-abs(y - 0.06) * 10.0);
    float topDome = smoothstep(0.35, 0.92, y);
    float cyanBand = smoothstep(0.0, 0.90, -dir.x) * exp(-abs(y - 0.28) * 5.2);
    float warmBand = smoothstep(0.0, 0.90, dir.x) * exp(-abs(y + 0.10) * 5.5);

    env += float3(2.4, 2.5, 2.8) * horizonRibbon * 0.72;
    env += float3(1.8, 1.9, 2.1) * topDome * 0.85;
    env += float3(0.45, 1.45, 2.55) * cyanBand * 0.95;
    env += float3(2.25, 1.15, 0.72) * warmBand * 0.78;

    return env;
}

float3 AcesFilm(float3 x)
{
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;

    return saturate(a / b);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void MainCS(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    uint2 pixel = dispatchThreadId.xy;

    if (pixel.x >= constants.Width || pixel.y >= constants.Height)
    {
        return;
    }

    float2 uv = (float2(pixel) + 0.5) / float2(constants.Width, constants.Height);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    ndc.x *= float(constants.Width) / float(constants.Height);

    float3 origin = float3(0.0, 0.0, 3.25);
    float3 rayDir = normalize(float3(ndc * 0.46, -1.0));

    float t = 0.0;
    bool hit = false;
    for (int step = 0; step < 160; step++)
    {
        float dist = MapScene(origin + rayDir * t, constants.Time);
        if (dist < 0.0015)
        {
            hit = true;

            break;
        }

        t += dist;
        if (t > 8.0)
        {
            break;
        }
    }

    float3 color = SampleBackdrop(ndc, rayDir);
    if (hit)
    {
        float3 hitPos = origin + rayDir * t;
        float3 normal = CalcNormal(hitPos, constants.Time);
        float3 viewDir = -rayDir;
        float ndotv = max(dot(normal, viewDir), 0.001);

        float ao = saturate(MapScene(hitPos + normal * 0.24, constants.Time) / 0.24);
        float3 reflectDir = reflect(rayDir, normal);
        float3 envReflect = SampleStudioEnv(reflectDir);

        float grazing = pow(1.0 - ndotv, 2.4);
        float3 thinFilm = 0.72 + 0.28 * cos(float3(0.0, 1.8, 3.6) + grazing * 4.2 + normal.y * 1.4);
        float3 metalTint = lerp(float3(0.86, 0.90, 0.96), thinFilm, 0.55);
        float fresnel = 0.58 + 0.42 * pow(1.0 - ndotv, 4.0);

        float3 keyDir = normalize(float3(0.45, 0.78, 0.52));
        float3 halfDir = normalize(keyDir + viewDir);
        float keyShadow = CalcSoftShadow(hitPos + normal * 0.006, keyDir, constants.Time);
        float spec = pow(max(dot(normal, halfDir), 0.0), 96.0) * keyShadow;

        color = envReflect * metalTint * fresnel * (0.35 + 0.65 * ao * lerp(0.55, 1.0, keyShadow));
        color += float3(2.8, 2.75, 2.7) * spec * 0.65;
        color += float3(0.28, 0.62, 1.05) * pow(1.0 - ndotv, 3.5) * 0.35;
    }

    constants.Output.Store(pixel, float4(pow(AcesFilm(color), 1.0 / 2.2), 1.0));
}
