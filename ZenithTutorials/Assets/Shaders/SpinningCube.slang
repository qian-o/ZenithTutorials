static const float PI = 3.14159265359;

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

    float3 LocalPosition : TEXCOORD2;
};

struct Constants
{
    float4x4 Model;

    float4x4 View;

    float4x4 Projection;

    private float4 CameraPositionAndPadding;

    property float3 CameraPosition
    {
        get {
            return CameraPositionAndPadding.xyz;
        }
    }
};

ConstantBuffer<Constants> constants;

float3 SampleStudioEnv(float3 direction)
{
    float y = direction.y;
    float3 ground = float3(0.06, 0.08, 0.14);
    float3 horizon = float3(0.32, 0.38, 0.52);
    float3 zenith = float3(0.24, 0.34, 0.56);
    float3 env = y >= 0.0 ? lerp(horizon, zenith, pow(saturate(y), 0.7)) : lerp(horizon, ground, pow(saturate(-y), 0.6));

    float skyBand = exp(-abs(y - 0.18) * 5.0);
    float warmStrip = smoothstep(-0.1, 0.85, direction.x) * exp(-abs(y - 0.35) * 3.2);
    float coolStrip = smoothstep(-0.1, 0.85, -direction.x) * exp(-abs(y - 0.15) * 3.5);

    env += float3(0.75, 0.80, 0.90) * skyBand * 0.55;
    env += float3(1.65, 1.38, 1.05) * warmStrip * 0.85;
    env += float3(0.55, 0.95, 1.65) * coolStrip * 0.75;

    return env;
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

    float3 f0 = lerp(float3(0.05), baseColor, metallic);
    float3 f = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    float3 specular = (d * gv * gl * f) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 diffuse = (1.0 - f) * (1.0 - metallic) * baseColor / PI;

    float coatA = 0.09 * 0.09;
    float coatA2 = coatA * coatA;
    float coatDenom = ndoth * ndoth * (coatA2 - 1.0) + 1.0;
    float coatD = coatA2 / max(PI * coatDenom * coatDenom, 1e-4);
    float coatF = 0.04 + 0.96 * pow(1.0 - vdoth, 5.0);
    float3 clearcoat = float3(coatD * coatF * 0.12);

    return (diffuse + specular + clearcoat) * lightColor * ndotl;
}

float RoundedBoxSdf(float2 p, float2 halfSize, float radius)
{
    float2 q = abs(p) - halfSize + radius;

    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

float3 AcesFilm(float3 x)
{
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;

    return saturate(a / b);
}

[shader("vertex")]
VSOutput MainVS(VSInput input)
{
    float4 worldPosition = mul(float4(input.Position, 1.0), constants.Model);
    float4 viewPosition = mul(worldPosition, constants.View);

    VSOutput output;
    output.Position = mul(viewPosition, constants.Projection);
    output.WorldPosition = worldPosition.xyz;
    output.WorldNormal = normalize(mul(input.Normal, (float3x3)constants.Model));
    output.LocalPosition = input.Position;

    return output;
}

[shader("fragment")]
float4 MainFS(VSOutput input) : SV_TARGET
{
    float3 normal = normalize(input.WorldNormal);
    float3 viewDir = normalize(constants.CameraPosition - input.WorldPosition);
    float3 reflectDir = reflect(-viewDir, normal);
    float ndotv = max(dot(normal, viewDir), 0.001);

    float3 lp = input.LocalPosition;
    float3 ap = abs(lp);
    float2 faceUv;
    float3 panelColor;

    if (ap.x >= ap.y && ap.x >= ap.z)
    {
        faceUv = lp.yz / 0.62;
        panelColor = lp.x >= 0.0 ? float3(0.76, 0.08, 0.14) : float3(0.84, 0.44, 0.06);
    }
    else if (ap.y >= ap.z)
    {
        faceUv = lp.xz / 0.62;
        panelColor = lp.y >= 0.0 ? float3(0.06, 0.42, 0.82) : float3(0.05, 0.54, 0.30);
    }
    else
    {
        faceUv = lp.xy / 0.62;
        panelColor = lp.z >= 0.0 ? float3(0.24, 0.16, 0.78) : float3(0.04, 0.56, 0.62);
    }

    float sdf = RoundedBoxSdf(faceUv, float2(0.75, 0.75), 0.10);
    float aa = max(fwidth(sdf), 0.003);
    float panelMask = 1.0 - smoothstep(-aa, aa, sdf);
    float groove = 1.0 - 0.55 * (1.0 - smoothstep(0.0, 0.022, abs(sdf)));

    float innerSdf = RoundedBoxSdf(faceUv, float2(0.44, 0.44), 0.06);
    float innerGroove = 1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.018, abs(innerSdf)));
    float innerTint = lerp(0.88, 1.08, 1.0 - smoothstep(-aa, aa, innerSdf));
    groove *= innerGroove;

    float3 frameColor = float3(0.10, 0.12, 0.16);
    float3 baseColor = lerp(frameColor, panelColor * innerTint, panelMask) * groove;
    float metallic = lerp(0.88, 0.08, panelMask);
    float roughness = lerp(0.24, 0.14, panelMask);

    float3 color = EvaluateLight(normal, viewDir, normalize(float3(0.55, 0.78, 0.48)), float3(2.45, 2.30, 2.10), baseColor, metallic, roughness);
    color += EvaluateLight(normal, viewDir, normalize(float3(-0.75, 0.38, -0.52)), float3(0.85, 1.30, 2.05), baseColor, metallic, roughness);
    color += EvaluateLight(normal, viewDir, normalize(float3(0.15, -0.60, 0.75)), float3(0.55, 0.42, 0.38), baseColor, metallic, 0.42);

    float3 envReflect = SampleStudioEnv(reflectDir);
    float3 f0 = lerp(float3(0.04), baseColor, metallic);
    float3 fresnel = f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);
    color += envReflect * fresnel * lerp(0.85, 0.42, panelMask) * groove;

    float3 ambient = lerp(float3(0.07, 0.10, 0.16), float3(0.22, 0.28, 0.40), normal.y * 0.5 + 0.5);
    color += baseColor * (1.0 - metallic) * ambient;

    return float4(pow(AcesFilm(color * 1.05), 1.0 / 2.2), 1.0);
}
