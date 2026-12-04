static const float RayEpsilon = 0.001;
static const float TwoPi = 6.2831853;
static const uint SphereCount = 3;
static const uint ShadowSamples = 6;
static const uint ReflectionSamples = 4;
static const float ShadowMin = 0.3;
static const float SunRadius = 0.04;
static const float SphereRoughness = 0.05;
static const float SphereF0 = 0.15;
static const float FloorFadeStart = 8.0;
static const float FloorFadeRange = 20.0;

static const float3 FloorNormal = float3(0.0, 1.0, 0.0);
static const float3 LightDir = float3(0.6667, 0.6667, -0.3333);
static const float3 LightColor = float3(1.0, 0.98, 0.95);
static const float3 AmbientColor = float3(0.15, 0.15, 0.2);

struct Sphere
{
    private float4 CenterAndRadius;

    private float4 ColorAndPadding;

    property float3 Center
    {
        get
        {
            return CenterAndRadius.xyz;
        }
    }

    property float Radius
    {
        get
        {
            return CenterAndRadius.w;
        }
    }

    property float3 Color
    {
        get
        {
            return ColorAndPadding.xyz;
        }
    }
};

struct HitInfo
{
    float3 Position;

    float3 Normal;

    float3 Color;

    bool IsFloor;
};

struct Constants
{
    private float4 PositionAndPadding;

    DescriptorHandle<RaytracingAccelerationStructure> Scene;

    DescriptorHandle<StructuredBuffer<Sphere>> Spheres;

    DescriptorHandle<RWTexture2D<float4>> OutputTexture;

    property float3 Position
    {
        get
        {
            return PositionAndPadding.xyz;
        }
    }
};

ConstantBuffer<Constants> constants;

float3 SampleSky(float3 direction)
{
    float t = saturate(0.5 * (direction.y + 1.0));
    float3 sky = lerp(float3(0.7, 0.85, 1.0), float3(0.3, 0.5, 1.0), t);
    sky += LightColor * smoothstep(0.995, 0.999, dot(direction, LightDir)) * 3.0;

    return sky;
}

float3 ACESFilm(float3 x)
{
    x *= 1.6;
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;
    float3 result = saturate(a / b);

    float luma = dot(result, float3(0.2126, 0.7152, 0.0722));

    return saturate(lerp(float3(luma, luma, luma), result, 1.5));
}

float SchlickFresnel(float cosTheta, float f0)
{
    return f0 + (1.0 - f0) * pow(1.0 - cosTheta, 5.0);
}

float Hash(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);

    return frac((p3.x + p3.y) * p3.z);
}

void BuildOrthonormalBasis(float3 direction, float3 reference, out float3 tangent, out float3 bitangent)
{
    tangent = cross(direction, reference);
    if (dot(tangent, tangent) < 1e-6)
    {
        float3 fallback = abs(direction.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        tangent = cross(direction, fallback);
    }

    tangent = normalize(tangent);
    bitangent = cross(direction, tangent);
}

float IntersectSphere(float3 origin, float3 direction, Sphere sphere)
{
    float3 oc = origin - sphere.Center;
    float b = dot(oc, direction);
    float c = dot(oc, oc) - sphere.Radius * sphere.Radius;
    float discriminant = b * b - c;

    if (discriminant > 0.0)
    {
        float sqrtD = sqrt(discriminant);
        float t1 = -b - sqrtD;
        if (t1 > 0.0)
        {
            return t1;
        }

        float t2 = -b + sqrtD;
        if (t2 > 0.0)
        {
            return t2;
        }
    }

    return -1.0;
}

bool TraceScene(float3 origin, float3 direction, out HitInfo hit)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = RayEpsilon;
    ray.TMax = 1000.0;

    float3 sphereNormal = float3(0.0);
    float3 sphereColor = float3(0.0);

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(constants.Scene, RAY_FLAG_NONE, 0xFF, ray);

    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            Sphere sphere = constants.Spheres[query.CandidatePrimitiveIndex()];
            float3 ro = query.CandidateObjectRayOrigin();
            float3 rd = query.CandidateObjectRayDirection();
            float t = IntersectSphere(ro, rd, sphere);

            if (t >= query.RayTMin() && t <= query.CommittedRayT())
            {
                sphereNormal = normalize(ro + rd * t - sphere.Center);
                sphereColor = sphere.Color;
                query.CommitProceduralPrimitiveHit(t);
            }
        }
    }

    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hit.Position = origin + direction * query.CommittedRayT();
        hit.Normal = FloorNormal;
        hit.Color = float3(0.0);
        hit.IsFloor = true;

        return true;
    }

    if (query.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT)
    {
        hit.Position = origin + direction * query.CommittedRayT();
        hit.Normal = sphereNormal;
        hit.Color = sphereColor;
        hit.IsFloor = false;

        return true;
    }

    hit = (HitInfo)0;

    return false;
}

bool TraceShadowRay(float3 origin, float3 direction)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = RayEpsilon;
    ray.TMax = 1000.0;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(constants.Scene, RAY_FLAG_NONE, 0xFF, ray);

    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            Sphere sphere = constants.Spheres[query.CandidatePrimitiveIndex()];
            float t = IntersectSphere(query.CandidateObjectRayOrigin(), query.CandidateObjectRayDirection(), sphere);
            if (t >= query.RayTMin() && t <= query.CommittedRayT())
            {
                query.CommitProceduralPrimitiveHit(t);
            }
        }
    }

    return query.CommittedStatus() != COMMITTED_NOTHING;
}

float TraceSoftShadow(float3 origin, float3 direction, float2 pixelSeed)
{
    float3 tangent, bitangent;
    BuildOrthonormalBasis(direction, FloorNormal, tangent, bitangent);

    float lit = 0.0;
    for (uint i = 0; i < ShadowSamples; i++)
    {
        float h = Hash(pixelSeed + float2(float(i) * 7.13, float(i) * 3.71));
        float angle = (float(i) + h) * (TwoPi / float(ShadowSamples));
        float radius = sqrt(Hash(pixelSeed + float2(float(i) * 11.07, 0.0))) * SunRadius;
        float3 jitteredDir = normalize(direction + tangent * cos(angle) * radius + bitangent * sin(angle) * radius);

        if (!TraceShadowRay(origin, jitteredDir))
        {
            lit += 1.0;
        }
    }

    return lit / float(ShadowSamples);
}

float3 ShadeDirect(HitInfo hit, float3 rayDir, bool softShadow)
{
    float3 viewDir = -rayDir;
    float3 shadowOrigin = hit.Position + hit.Normal * RayEpsilon;
    float shadow;
    if (softShadow)
    {
        shadow = lerp(ShadowMin, 1.0, TraceSoftShadow(shadowOrigin, LightDir, hit.Position.xz * 100.0));
    }
    else
    {
        shadow = TraceShadowRay(shadowOrigin, LightDir) ? ShadowMin : 1.0;
    }

    float ndotl = max(dot(hit.Normal, LightDir), 0.0);
    float3 halfDir = normalize(LightDir + viewDir);

    if (hit.IsFloor)
    {
        float2 dx = abs(frac(hit.Position.xz + float2(0.02, 0.0)) - frac(hit.Position.xz));
        float2 dy = abs(frac(hit.Position.xz + float2(0.0, 0.02)) - frac(hit.Position.xz));
        float2 fw = max(dx + dy, 0.001);
        float2 filtered = clamp((frac(hit.Position.xz) - 0.5) / fw, -0.5, 0.5);
        float checker = 0.5 - 0.5 * filtered.x * filtered.y;
        float3 baseColor = lerp(float3(0.787, 0.787, 0.787), float3(0.1, 0.1, 0.1), checker);

        float ao = 1.0;
        for (uint i = 0; i < SphereCount; i++)
        {
            float3 toSphere = constants.Spheres[i].Center - hit.Position;
            float r = constants.Spheres[i].Radius;
            float occl = saturate(1.0 - length(toSphere.xz) / (r * 2.0));
            float hFactor = saturate(1.0 - toSphere.y / (r * 3.0));
            ao -= occl * hFactor * 0.4;
        }

        float dist = length(hit.Position.xz);
        float fade = saturate((dist - FloorFadeStart) / FloorFadeRange);
        float3 lit = (baseColor * AmbientColor + baseColor * LightColor * ndotl * shadow) * max(ao, 0.3);
        lit += LightColor * pow(max(dot(FloorNormal, halfDir), 0.0), 128.0) * 0.4 * (1.0 - fade) * shadow;

        return lerp(lit, SampleSky(rayDir), fade);
    }

    float spec = pow(max(dot(hit.Normal, halfDir), 0.0), 64.0);

    return hit.Color * AmbientColor + hit.Color * LightColor * ndotl * shadow + LightColor * spec * shadow;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void CSMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchThreadId.xy;

    uint width, height;
    constants.OutputTexture.GetDimensions(width, height);

    if (pixel.x >= width || pixel.y >= height)
    {
        return;
    }

    float2 uv = (float2(pixel) + 0.5) / float2(width, height);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float aspectRatio = float(width) / float(height);
    float fov = tan(radians(45.0) * 0.5);

    float3 cameraPos = constants.Position;
    float3 forward = normalize(float3(0.0, 0.5, 0.0) - cameraPos);
    float3 right = normalize(cross(forward, FloorNormal));
    float3 up = cross(right, forward);
    float3 rayDir = normalize(forward + ndc.x * aspectRatio * fov * right + ndc.y * fov * up);

    float3 color;
    HitInfo hit;
    if (TraceScene(cameraPos, rayDir, hit))
    {
        float3 direct = ShadeDirect(hit, rayDir, true);
        float3 reflectDir = reflect(rayDir, hit.Normal);
        float3 reflectOrigin = hit.Position + hit.Normal * RayEpsilon;
        float3 reflected;

        if (hit.IsFloor)
        {
            HitInfo bounce;
            reflected = TraceScene(reflectOrigin, reflectDir, bounce) ? ShadeDirect(bounce, reflectDir, false) : SampleSky(reflectDir);
        }
        else
        {
            float3 tangent, bitangent;
            BuildOrthonormalBasis(reflectDir, hit.Normal, tangent, bitangent);
            float2 seed = hit.Position.xz * 100.0;

            reflected = float3(0.0);
            for (uint i = 0; i < ReflectionSamples; i++)
            {
                float angle = Hash(seed + float2(float(i) * 5.17, float(i) * 9.23)) * TwoPi;
                float radius = sqrt(Hash(seed + float2(float(i) * 13.37, float(i) * 2.91))) * SphereRoughness;
                float3 sampleDir = normalize(reflectDir + tangent * cos(angle) * radius + bitangent * sin(angle) * radius);

                HitInfo bounce;
                reflected += TraceScene(reflectOrigin, sampleDir, bounce) ? ShadeDirect(bounce, sampleDir, false) : SampleSky(sampleDir);
            }

            reflected /= float(ReflectionSamples);
        }

        float fresnel = SchlickFresnel(max(dot(hit.Normal, -rayDir), 0.0), hit.IsFloor ? 0.02 : SphereF0);
        color = lerp(direct, reflected, fresnel);
    }
    else
    {
        color = SampleSky(rayDir);
    }

    constants.OutputTexture[pixel] = float4(ACESFilm(color), 1.0);
}
