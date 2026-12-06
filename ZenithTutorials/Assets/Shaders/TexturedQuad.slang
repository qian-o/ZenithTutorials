struct VSInput
{
    float3 Position : POSITION0;

    float3 TexCoordAndShadow : TEXCOORD0;
};

struct VSOutput
{
    float4 Position : SV_POSITION;

    float3 WorldPosition : TEXCOORD0;

    float3 WorldNormal : TEXCOORD1;

    float3 TexCoordAndShadow : TEXCOORD2;
};

struct Constants
{
    float4x4 Model;

    float4x4 ViewProjection;

    private float4 CameraPositionAndPadding;

    DescriptorHandle<Texture2D<float4>> Texture;

    DescriptorHandle<SamplerState> Sampler;

    property float3 CameraPosition
    {
        get {
            return CameraPositionAndPadding.xyz;
        }
    }
};

ConstantBuffer<Constants> constants;

float RoundedBoxSdf(float2 p, float2 halfSize, float radius)
{
    float2 q = abs(p) - halfSize + radius;

    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

[shader("vertex")]
VSOutput MainVS(VSInput input)
{
    float3 localPos = input.Position;
    if (input.TexCoordAndShadow.z > 0.5)
    {
        localPos += float3(0.03, -0.045, 0.0);
    }

    float4 worldPosition = mul(float4(localPos, 1.0), constants.Model);

    VSOutput output;
    output.Position = mul(worldPosition, constants.ViewProjection);
    output.WorldPosition = worldPosition.xyz;
    output.WorldNormal = normalize(mul(float3(0.0, 0.0, 1.0), (float3x3)constants.Model));
    output.TexCoordAndShadow = input.TexCoordAndShadow;

    return output;
}

[shader("fragment")]
float4 MainFS(VSOutput input) : SV_TARGET
{
    float2 uv = input.TexCoordAndShadow.xy;

    if (input.TexCoordAndShadow.z > 0.5)
    {
        float shadowDist = RoundedBoxSdf(uv - 0.5, float2(0.34, 0.34), 0.032);
        float falloff = saturate(1.0 - max(shadowDist, 0.0) / 0.145);
        float shadowAlpha = falloff * falloff * falloff * 0.44;

        return float4(float3(0.01, 0.02, 0.04) * shadowAlpha, shadowAlpha);
    }

    float outerSdf = RoundedBoxSdf(uv - 0.5, float2(0.5, 0.5), 0.045);
    float edgeWidth = max(fwidth(outerSdf), 0.002);
    float alpha = 1.0 - smoothstep(-edgeWidth, edgeWidth, outerSdf);

    const float Padding = 0.055;
    float2 innerUv = (uv - Padding) / (1.0 - 2.0 * Padding);
    float innerSdf = RoundedBoxSdf(uv - 0.5, float2(0.5 - Padding, 0.5 - Padding), 0.02);
    float insideArt = 1.0 - smoothstep(-edgeWidth, edgeWidth, innerSdf);
    float hairline = (1.0 - smoothstep(0.0, 0.004, abs(innerSdf))) * 0.14;

    float3 paper = float3(0.96, 0.965, 0.975);
    float2 centeredUv = innerUv - 0.5;
    float3 cardBg = lerp(float3(0.95, 0.90, 0.95), float3(0.86, 0.92, 0.99), saturate(innerUv.y));
    cardBg += float3(0.03, 0.025, 0.035) * (1.0 - saturate(dot(centeredUv, centeredUv) * 2.2));
    float4 texel = constants.Texture.Sample(constants.Sampler, saturate(innerUv));
    float3 art = lerp(cardBg, texel.rgb, texel.a);
    float3 surface = lerp(paper, art, insideArt) - hairline;

    float3 normal = normalize(input.WorldNormal);
    float3 viewDir = normalize(constants.CameraPosition - input.WorldPosition);
    float3 lightDir = normalize(float3(0.35, 0.55, 0.75));
    float3 halfDir = normalize(lightDir + viewDir);
    float shade = 0.94 + 0.06 * max(dot(normal, lightDir), 0.0);
    float sheen = pow(max(dot(normal, halfDir), 0.0), 32.0) * 0.035;

    return float4(saturate(surface * shade + sheen) * alpha, alpha);
}
