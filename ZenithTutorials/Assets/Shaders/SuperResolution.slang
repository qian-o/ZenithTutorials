static const float PI = 3.14159265359;
static const uint ShadowCasterCount = 4;
static const float3 SkyHorizon = float3(0.76, 0.87, 0.99);
static const float3 LightDir = normalize(float3(0.55, 0.78, 0.35));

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
    float4x4 View;

    float4x4 Projection;

    float4x4 JitteredProjection;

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

float3 SampleDaylightEnv(float3 direction)
{
    float y = saturate(direction.y * 0.5 + 0.5);

    return lerp(float3(0.45, 0.56, 0.72), float3(0.24, 0.44, 0.92), y);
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
    float4 viewPosition = mul(worldPosition, constants.View);
    float4 previousWorldPosition = mul(float4(input.Position, 1.0), instance.PreviousModel);

    VSOutput output;
    output.Position = mul(viewPosition, constants.JitteredProjection);
    output.WorldPosition = worldPosition.xyz;
    output.WorldNormal = normalize(mul(input.Normal, (float3x3)instance.Model));
    output.ColorAndKind = instance.ColorAndKind;
    output.CurrentClip = mul(viewPosition, constants.Projection);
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
        float2 fw = max(fwidth(p), 0.002);
        float2 filtered = clamp((frac(p) - 0.5) / fw, -0.5, 0.5);
        float checker = 0.5 - 0.5 * filtered.x * filtered.y;

        float2 fineCoord = p * 2.0;
        float2 fineDist = abs(frac(fineCoord) - 0.5);
        float2 fineWidth = max(fwidth(fineCoord), 0.004);
        float fineGrid = 1.0 - smoothstep(0.0, max(fineWidth.x, fineWidth.y) * 1.4, min(fineDist.x, fineDist.y));

        float3 albedo = lerp(float3(0.68, 0.72, 0.78), float3(0.32, 0.37, 0.45), checker);
        albedo = lerp(albedo, float3(0.22, 0.28, 0.38), fineGrid * 0.35);

        float shadow = 1.0;
        for (uint i = 0; i < ShadowCasterCount; i++)
        {
            float4 caster = constants.ShadowCasters[i];
            float2 projected = caster.xz - LightDir.xz * (caster.y / LightDir.y);
            float softShadow = smoothstep(caster.w * 0.45, caster.w * 1.85, length(p - projected));
            float contactAo = smoothstep(caster.w * 0.25, caster.w * 1.65, length(p - caster.xz));
            shadow *= lerp(0.45, 1.0, softShadow) * lerp(0.68, 1.0, contactAo);
        }

        float3 linearFloor = EvaluateLight(normal, viewDir, LightDir, float3(2.4, 2.35, 2.25) * shadow, albedo, 0.0, 0.36);
        linearFloor += albedo * float3(0.38, 0.46, 0.60) * lerp(0.55, 1.0, shadow);

        float3 mappedFloor = pow(AcesFilm(linearFloor), 1.0 / 2.2);
        float fade = saturate((length(p) - 7.0) / 11.0);
        srgbColor = lerp(mappedFloor, SkyHorizon, fade);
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

        float sdf = RoundedBoxSdf(faceUv, float2(0.76, 0.76), 0.08);
        float aa = max(fwidth(sdf), 0.003);
        float panelMask = 1.0 - smoothstep(-aa, aa, sdf);
        float groove = 1.0 - 0.55 * (1.0 - smoothstep(0.0, 0.022, abs(sdf)));

        float stripeCoord = faceUv.y * 6.0;
        float stripeDist = abs(frac(stripeCoord) - 0.5);
        float stripeWidth = max(fwidth(stripeCoord), 0.012);
        float louver = 1.0 - smoothstep(0.08, 0.08 + stripeWidth * 1.4, stripeDist);
        float louverShade = lerp(1.0, 0.68, louver * panelMask * (isTopOrBottom ? 0.0 : 0.85));

        float3 frameColor = float3(0.18, 0.21, 0.26);
        float3 baseColor = lerp(frameColor, input.ColorAndKind.rgb, panelMask) * groove * louverShade;
        float metallic = lerp(0.80, 0.08, panelMask);
        float roughness = lerp(0.24, 0.16, panelMask);

        float3 linearColor = EvaluateLight(normal, viewDir, LightDir, float3(2.85, 2.75, 2.60), baseColor, metallic, roughness);
        linearColor += baseColor * (1.0 - metallic) * lerp(float3(0.16, 0.20, 0.28), float3(0.32, 0.44, 0.64), normal.y * 0.5 + 0.5);

        float3 f0 = lerp(float3(0.04), baseColor, metallic);
        float3 fresnel = f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);
        linearColor += SampleDaylightEnv(reflect(-viewDir, normal)) * fresnel * lerp(0.85, 0.32, panelMask) * groove;

        srgbColor = pow(AcesFilm(linearColor), 1.0 / 2.2);
    }

    float2 currentNdc = input.CurrentClip.xy / input.CurrentClip.w;
    float2 previousNdc = input.PreviousClip.xy / input.PreviousClip.w;

    FSOutput output;
    output.Color = float4(srgbColor, 1.0);
    output.MotionVectors = (previousNdc - currentNdc) * float2(0.5, -0.5);

    return output;
}
