struct VSInput
{
    float3 Position : POSITION0;

    float4 Color : COLOR0;
};

struct VSOutput
{
    float4 Position : SV_POSITION;

    float4 Color : COLOR0;
};

struct Constants
{
    float Time;

    float AspectRatio;
};

ConstantBuffer<Constants> constants;

float3 AcesFilm(float3 x)
{
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;

    return saturate(a / b);
}

[shader("vertex")]
VSOutput MainVS(VSInput input)
{
    float angle = constants.Time * 0.2;
    float s = sin(angle);
    float c = cos(angle);

    float2 rotated = float2(input.Position.x * c - input.Position.y * s, input.Position.x * s + input.Position.y * c);
    rotated.x /= constants.AspectRatio;

    VSOutput output;
    output.Position = float4(rotated, input.Position.z, 1.0);
    output.Color = input.Color;

    return output;
}

[shader("fragment")]
float4 MainFS(VSOutput input) : SV_TARGET
{
    float3 mapped = pow(AcesFilm(input.Color.rgb * 1.35), 1.0 / 2.2);
    float luma = dot(mapped, float3(0.2126, 0.7152, 0.0722));

    return float4(saturate(lerp(float3(luma, luma, luma), mapped, 1.28)), 1.0);
}
