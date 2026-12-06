static const float PI = 3.14159265359;
static const uint ShadowCasterCount = 6;
static const float3 DuskHorizon = float3(0.15, 0.18, 0.25);
static const float3 LightDir = normalize(float3(0.45, 0.80, 0.40));

struct VSInput
{
    float3 Position : POSITION0;

    float3 Normal : NORMAL0;
};

struct VSOutput
{
    float4 Position : SV_POSITION;

    float3 WorldPosition : TEXCOORD0;

    float3 WorldNormal : TEXCOORD1;

    float4 ColorAndKind : COLOR0;

    float4 CurrentClip : TEXCOORD2;

    float4 PreviousClip : TEXCOORD3;

    float3 LocalPosition : TEXCOORD4;
};

struct FSOutput
{
    float4 Color : SV_TARGET0;

    float2 MotionVectors : SV_TARGET1;
};

struct Instance
{
    float4x4 Model;

    float4x4 PreviousModel;

    float4 ColorAndKind;
};

struct Constants
{
    float4x4 ViewProjection;

    float4x4 PreviousViewProjection;

    float4 ShadowCasters[ShadowCasterCount];

    private float4 CameraPositionAndPadding;

    DescriptorHandle<StructuredBuffer<Instance>> Instances;

    property float3 CameraPosition
    {
        get {
            return CameraPositionAndPadding.xyz;
        }
    }
};

ConstantBuffer<Constants> constants;

float3 SampleDuskEnv(float3 direction)
{
    float y = saturate(direction.y * 0.5 + 0.5);
    float3 env = lerp(float3(0.08, 0.10, 0.16), float3(0.22, 0.28, 0.48), y);
    env += float3(2.2, 1.65, 1.25) * smoothstep(0.75, 0.96, dot(direction, LightDir));

    return env;
}

float RoundedBoxSdf(float2 p, float2 halfSize, float radius)
{
    float2 q = abs(p) - halfSize + radius;

    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

float3 EvaluateLight(float3 normal, float3 viewDir, float3 lightDir, float3 lightColor, float3 baseColor, float metallic, float roughness)
{
    float3 halfDir = normalize(lightDir + viewDir);
    float ndotl = max(dot(normal, lightDir), 0.0);
    float ndotv = max(dot(normal, viewDir), 0.001);
    float ndoth = max(dot(normal, halfDir), 0.0);
    float vdoth = max(dot(viewDir, halfDir), 0.0);

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float d = a2 / max(PI * denom * denom, 1e-4);

    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float gv = ndotv / (ndotv * (1.0 - k) + k);
    float gl = ndotl / (ndotl * (1.0 - k) + k);

    float3 f0 = lerp(float3(0.04), baseColor, metallic);
    float3 f = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    float3 specular = (d * gv * gl * f) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 diffuse = (1.0 - f) * (1.0 - metallic) * baseColor / PI;

    return (diffuse + specular) * lightColor * ndotl;
}

float3 AcesFilm(float3 x)
{
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;

    return saturate(a / b);
}

[shader("vertex")]
VSOutput MainVS(VSInput input, uint instanceId: SV_InstanceID)
{
    Instance instance = constants.Instances[instanceId];
    float4 worldPosition = mul(float4(input.Position, 1.0), instance.Model);
    float4 previousWorldPosition = mul(float4(input.Position, 1.0), instance.PreviousModel);
    float4 currentClip = mul(worldPosition, constants.ViewProjection);

    VSOutput output;
    output.Position = currentClip;
    output.WorldPosition = worldPosition.xyz;
    output.WorldNormal = normalize(mul(input.Normal, (float3x3)instance.Model));
    output.ColorAndKind = instance.ColorAndKind;
    output.CurrentClip = currentClip;
    output.PreviousClip = mul(previousWorldPosition, constants.PreviousViewProjection);
    output.LocalPosition = input.Position;

    return output;
}

[shader("fragment")]
FSOutput MainFS(VSOutput input)
{
    float3 normal = normalize(input.WorldNormal);
    float3 viewDir = normalize(constants.CameraPosition - input.WorldPosition);
    float ndotv = max(dot(normal, viewDir), 0.001);

    float3 srgbColor;
    if (input.ColorAndKind.w > 0.5)
    {
        float2 p = input.WorldPosition.xz;
        float radius = length(p);
        float fwRadius = max(fwidth(radius), 0.004);
        float ring = 1.0 - smoothstep(0.0, fwRadius * 1.8, abs(frac(radius * 0.75) - 0.5));
        float track = 1.0 - smoothstep(0.03, 0.14, abs(radius - 2.55));

        float2 gridFw = max(fwidth(p), 0.004);
        float2 gridDist = abs(frac(p) - 0.5);
        float gridLine = 1.0 - smoothstep(0.0, max(gridFw.x, gridFw.y) * 1.6, min(gridDist.x, gridDist.y));

        float3 albedo = float3(0.07, 0.09, 0.14);
        albedo = lerp(albedo, float3(0.14, 0.18, 0.28), gridLine * 0.45);
        albedo = lerp(albedo, float3(0.24, 0.34, 0.52), ring * 0.55);
        albedo = lerp(albedo, float3(0.82, 0.52, 0.24), track * 0.42);

        float shadow = 1.0;
        for (uint i = 0; i < ShadowCasterCount; i++)
        {
            float4 caster = constants.ShadowCasters[i];
            float2 projected = caster.xz - LightDir.xz * (caster.y / LightDir.y);
            float softShadow = smoothstep(caster.w * 0.4, caster.w * 1.8, length(p - projected));
            float contactAo = smoothstep(caster.w * 0.25, caster.w * 1.5, length(p - caster.xz));
            shadow *= lerp(0.38, 1.0, softShadow) * lerp(0.62, 1.0, contactAo);
        }

        float3 linearFloor = EvaluateLight(normal, viewDir, LightDir, float3(2.4, 2.2, 2.0) * shadow, albedo, 0.0, 0.30);
        linearFloor += albedo * float3(0.16, 0.20, 0.30) * lerp(0.5, 1.0, shadow);

        float fresnel = 0.04 + 0.35 * pow(1.0 - ndotv, 5.0);
        linearFloor += SampleDuskEnv(reflect(-viewDir, normal)) * fresnel * 0.45 * shadow;

        float3 mappedFloor = pow(AcesFilm(linearFloor), 1.0 / 2.2);
        float fade = saturate((radius - 6.0) / 10.0);
        srgbColor = lerp(mappedFloor, DuskHorizon, fade);
    }
    else
    {
        float3 lp = input.LocalPosition;
        float3 ap = abs(lp);
        bool isTopOrBottom = ap.y >= ap.x && ap.y >= ap.z;
        float2 faceUv;
        if (ap.x >= ap.y && ap.x >= ap.z)
        {
            faceUv = lp.zy;
        }
        else if (isTopOrBottom)
        {
            faceUv = lp.xz;
        }
        else
        {
            faceUv = lp.xy;
        }

        faceUv /= 0.5;

        float sdf = RoundedBoxSdf(faceUv, float2(0.74, 0.74), 0.10);
        float aa = max(fwidth(sdf), 0.003);
        float panelMask = 1.0 - smoothstep(-aa, aa, sdf);
        float groove = 1.0 - 0.55 * (1.0 - smoothstep(0.0, 0.024, abs(sdf)));

        float bandSdf = isTopOrBottom ? RoundedBoxSdf(faceUv, float2(0.32, 0.32), 0.06) : RoundedBoxSdf(faceUv, float2(0.62, 0.18), 0.04);
        float bandMask = (1.0 - smoothstep(-aa, aa, bandSdf)) * panelMask;

        float3 chassisColor = float3(0.10, 0.12, 0.17);
        float3 panelBase = lerp(chassisColor, input.ColorAndKind.rgb * 0.75, panelMask);
        float3 baseColor = lerp(panelBase, input.ColorAndKind.rgb, bandMask) * groove;
        float metallic = lerp(0.84, 0.14, panelMask);
        float roughness = lerp(0.24, 0.16, panelMask);

        float3 linearColor = EvaluateLight(normal, viewDir, LightDir, float3(2.65, 2.45, 2.25), baseColor, metallic, roughness);
        linearColor += EvaluateLight(normal, viewDir, normalize(float3(-0.65, 0.45, -0.55)), float3(0.85, 1.15, 1.85), baseColor, metallic, 0.26);
        linearColor += baseColor * (1.0 - metallic) * lerp(float3(0.08, 0.10, 0.16), float3(0.20, 0.26, 0.40), normal.y * 0.5 + 0.5);
        linearColor += input.ColorAndKind.rgb * bandMask * 0.42;

        float3 f0 = lerp(float3(0.04), baseColor, metallic);
        float3 fresnel = f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);
        linearColor += SampleDuskEnv(reflect(-viewDir, normal)) * fresnel * lerp(0.85, 0.32, panelMask) * groove;

        srgbColor = pow(AcesFilm(linearColor), 1.0 / 2.2);
    }

    float2 currentNdc = input.CurrentClip.xy / input.CurrentClip.w;
    float2 previousNdc = input.PreviousClip.xy / input.PreviousClip.w;

    FSOutput output;
    output.Color = float4(srgbColor, 1.0);
    output.MotionVectors = (previousNdc - currentNdc) * float2(0.5, -0.5);

    return output;
}
