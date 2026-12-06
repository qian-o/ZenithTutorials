static const float RayEpsilon = 0.001;
static const float TwoPI = 6.28318530718;
static const uint SphereCount = 3;
static const float SunRadius = 0.055;
static const float ShadowMin = 0.28;
static const float FloorFadeStart = 8.5;
static const float FloorFadeRange = 18.0;
static const float3 FloorNormal = float3(0.0, 1.0, 0.0);
static const float3 LightDir = normalize(float3(0.65, 0.72, 0.38));
static const float3 LightColor = float3(1.0, 0.98, 0.95);
static const float3 AmbientColor = float3(0.15, 0.15, 0.20);

struct Sphere
{
    float3 Center;

    float Radius;

    float3 Albedo;

    float Roughness;
};

static const Sphere Spheres[SphereCount] =
{
    { float3(-1.8, 1.0, 0.3), 1.0, float3(0.18, 0.40, 0.82), 0.06 },
    { float3(0.1, 0.75, -1.3), 0.75, float3(0.90, 0.68, 0.18), 0.12 },
    { float3(1.7, 0.9, 0.6), 0.9, float3(0.78, 0.11, 0.12), 0.18 }
};

struct Constants
{
    float4x4 InverseJitteredViewProjection;

    float4x4 CurrentViewProjection;

    float4x4 PreviousViewProjection;

    uint Width;

    uint Height;

    uint FrameIndex;

    uint Padding;

    DescriptorHandle<RaytracingAccelerationStructure> Scene;

    DescriptorHandle<WTexture2D<float4>> Color;

    DescriptorHandle<WTexture2D<float>> Depth;

    DescriptorHandle<WTexture2D<float2>> MotionVectors;

    DescriptorHandle<WTexture2D<float4>> DiffuseAlbedo;

    DescriptorHandle<WTexture2D<float4>> SpecularAlbedo;

    DescriptorHandle<WTexture2D<float4>> Normals;

    DescriptorHandle<WTexture2D<float>> Roughness;
};

ConstantBuffer<Constants> constants;

float Hash(uint2 pixel, uint salt)
{
    uint state = pixel.x * 1973u + pixel.y * 9277u + constants.FrameIndex * 26699u + salt * 747796405u;
    state = (state ^ (state >> 16)) * 2246822519u;
    state = (state ^ (state >> 13)) * 3266489917u;
    state = state ^ (state >> 16);

    return float(state & 0x00FFFFFFu) / 16777216.0;
}

float3 SampleSky(float3 direction)
{
    float t = saturate(0.5 * (direction.y + 1.0));
    float3 sky = lerp(float3(0.70, 0.85, 1.0), float3(0.30, 0.50, 1.0), t);
    sky += LightColor * smoothstep(0.994, 0.999, dot(direction, LightDir)) * 2.5;

    return sky;
}

float3 AcesFilm(float3 x)
{
    x *= 1.55;
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;
    float3 result = saturate(a / b);

    float luma = dot(result, float3(0.2126, 0.7152, 0.0722));

    return saturate(lerp(float3(luma, luma, luma), result, 1.45));
}

float SchlickFresnel(float cosTheta, float f0)
{
    return f0 + (1.0 - f0) * pow(1.0 - cosTheta, 5.0);
}

void BuildOrthonormalBasis(float3 direction, out float3 tangent, out float3 bitangent)
{
    float3 up = abs(direction.y) < 0.999 ? FloorNormal : float3(1.0, 0.0, 0.0);
    tangent = normalize(cross(up, direction));
    bitangent = cross(direction, tangent);
}

float3 SampleCone(float3 direction, float coneRadius, uint2 pixel, uint salt)
{
    float3 tangent;
    float3 bitangent;
    BuildOrthonormalBasis(direction, tangent, bitangent);

    float angle = Hash(pixel, salt) * TwoPI;
    float radius = sqrt(Hash(pixel, salt + 1u)) * coneRadius;

    return normalize(direction + tangent * (cos(angle) * radius) + bitangent * (sin(angle) * radius));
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

bool TracePrimary(float3 origin, float3 direction, out float hitT, out int sphereIndex)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = RayEpsilon;
    ray.TMax = 100.0;

    int bestSphere = -1;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(constants.Scene, RAY_FLAG_NONE, 0xFF, ray);

    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint index = query.CandidatePrimitiveIndex();
            float t = IntersectSphere(query.CandidateObjectRayOrigin(), query.CandidateObjectRayDirection(), Spheres[index]);
            if (t >= query.RayTMin() && t <= query.CommittedRayT())
            {
                bestSphere = int(index);
                query.CommitProceduralPrimitiveHit(t);
            }
        }
    }

    if (query.CommittedStatus() == COMMITTED_NOTHING)
    {
        hitT = 0.0;
        sphereIndex = -1;

        return false;
    }

    hitT = query.CommittedRayT();
    sphereIndex = query.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT ? bestSphere : -1;

    return true;
}

bool TraceShadow(float3 origin, float3 direction)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = RayEpsilon;
    ray.TMax = 100.0;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(constants.Scene, RAY_FLAG_NONE, 0xFF, ray);

    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint index = query.CandidatePrimitiveIndex();
            float t = IntersectSphere(query.CandidateObjectRayOrigin(), query.CandidateObjectRayDirection(), Spheres[index]);
            if (t >= query.RayTMin() && t <= query.CommittedRayT())
            {
                query.CommitProceduralPrimitiveHit(t);
            }
        }
    }

    return query.CommittedStatus() != COMMITTED_NOTHING;
}

float3 CheckerboardAlbedo(float2 xz, float2 filterWidth)
{
    float2 q = xz * 2.0;
    float2 w = max(filterWidth, 0.016);
    float2 i = 2.0 * (abs(frac((q - 0.5 * w) * 0.5) - 0.5) - abs(frac((q + 0.5 * w) * 0.5) - 0.5)) / w;
    float checker = 0.5 - 0.5 * i.x * i.y;

    return lerp(float3(0.787, 0.787, 0.787), float3(0.10, 0.105, 0.12), checker);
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

    float4 nearWorld = mul(float4(ndc, 0.0, 1.0), constants.InverseJitteredViewProjection);
    float4 farWorld = mul(float4(ndc, 1.0, 1.0), constants.InverseJitteredViewProjection);
    float3 origin = nearWorld.xyz / nearWorld.w;
    float3 rayDir = normalize(farWorld.xyz / farWorld.w - origin);

    float hitT;
    int sphereIndex;
    if (!TracePrimary(origin, rayDir, hitT, sphereIndex))
    {
        float3 skyPoint = origin + rayDir * 50.0;
        float4 currentClip = mul(float4(skyPoint, 1.0), constants.CurrentViewProjection);
        float4 previousClip = mul(float4(skyPoint, 1.0), constants.PreviousViewProjection);

        constants.Color.Store(pixel, float4(AcesFilm(SampleSky(rayDir)), 1.0));
        constants.Depth.Store(pixel, 1.0);
        constants.MotionVectors.Store(pixel, (previousClip.xy / previousClip.w - currentClip.xy / currentClip.w) * float2(0.5, -0.5));
        constants.DiffuseAlbedo.Store(pixel, float4(0.0, 0.0, 0.0, 0.0));
        constants.SpecularAlbedo.Store(pixel, float4(0.0, 0.0, 0.0, 0.0));
        constants.Normals.Store(pixel, float4(0.0, 0.0, 0.0, 0.0));
        constants.Roughness.Store(pixel, 1.0);

        return;
    }

    float3 hitPoint = origin + rayDir * hitT;
    bool hitSphere = sphereIndex >= 0;
    float3 normal = hitSphere ? normalize(hitPoint - Spheres[sphereIndex].Center) : FloorNormal;
    float2 floorFilter = clamp(float2(hitT * 0.0014, hitT * 0.0014 / max(abs(rayDir.y), 0.06)), 0.016, 2.5);
    float3 diffuseAlbedo = hitSphere ? Spheres[sphereIndex].Albedo : CheckerboardAlbedo(hitPoint.xz, floorFilter);
    float3 specularAlbedo = hitSphere ? float3(0.16, 0.16, 0.16) : float3(0.04, 0.04, 0.04);
    float roughness = hitSphere ? Spheres[sphereIndex].Roughness : 0.04;

    float3 viewDir = -rayDir;
    float3 shadowDir = SampleCone(LightDir, SunRadius, pixel, 1u);
    float shadow = TraceShadow(hitPoint + normal * RayEpsilon, shadowDir) ? ShadowMin : 1.0;
    float ndotl = max(dot(normal, LightDir), 0.0);
    float3 halfDir = normalize(LightDir + viewDir);
    float spec = pow(max(dot(normal, halfDir), 0.0), hitSphere ? 64.0 : 128.0) * shadow;

    float3 direct = diffuseAlbedo * (AmbientColor + LightColor * ndotl * shadow) + LightColor * spec * (hitSphere ? 0.9 : 0.35);

    if (!hitSphere)
    {
        float ao = 1.0;
        for (uint i = 0; i < SphereCount; i++)
        {
            float3 toSphere = Spheres[i].Center - hitPoint;
            float r = Spheres[i].Radius;
            ao -= saturate(1.0 - length(toSphere.xz) / (r * 2.0)) * saturate(1.0 - toSphere.y / (r * 3.0)) * 0.4;
        }

        direct *= max(ao, 0.3);
    }

    float3 reflectDir = SampleCone(reflect(rayDir, normal), hitSphere ? roughness * 0.25 : 0.006, pixel, 3u);
    float bounceT;
    int bounceSphere;
    float3 bounceColor;
    if (TracePrimary(hitPoint + normal * RayEpsilon, reflectDir, bounceT, bounceSphere))
    {
        float3 bouncePoint = hitPoint + normal * RayEpsilon + reflectDir * bounceT;
        float3 bounceNormal = bounceSphere >= 0 ? normalize(bouncePoint - Spheres[bounceSphere].Center) : FloorNormal;
        float3 bounceAlbedo = bounceSphere >= 0 ? Spheres[bounceSphere].Albedo : CheckerboardAlbedo(bouncePoint.xz, float2(0.025, 0.025));
        float bounceShadow = TraceShadow(bouncePoint + bounceNormal * RayEpsilon, LightDir) ? ShadowMin : 1.0;
        bounceColor = bounceAlbedo * (AmbientColor + LightColor * max(dot(bounceNormal, LightDir), 0.0) * bounceShadow);
    }
    else
    {
        bounceColor = SampleSky(reflectDir);
    }

    float fresnel = SchlickFresnel(max(dot(normal, viewDir), 0.0), hitSphere ? 0.15 : 0.02);
    float3 color = lerp(direct, bounceColor, fresnel);

    if (!hitSphere)
    {
        float fade = smoothstep(FloorFadeStart, FloorFadeStart + FloorFadeRange, length(hitPoint.xz));
        color = lerp(color, SampleSky(rayDir), fade);
    }

    float4 currentClip = mul(float4(hitPoint, 1.0), constants.CurrentViewProjection);
    float4 previousClip = mul(float4(hitPoint, 1.0), constants.PreviousViewProjection);

    constants.Color.Store(pixel, float4(AcesFilm(color), 1.0));
    constants.Depth.Store(pixel, saturate(currentClip.z / currentClip.w));
    constants.MotionVectors.Store(pixel, (previousClip.xy / previousClip.w - currentClip.xy / currentClip.w) * float2(0.5, -0.5));
    constants.DiffuseAlbedo.Store(pixel, float4(diffuseAlbedo, 1.0));
    constants.SpecularAlbedo.Store(pixel, float4(specularAlbedo, 1.0));
    constants.Normals.Store(pixel, float4(normal, 0.0));
    constants.Roughness.Store(pixel, roughness);
}
