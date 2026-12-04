static const float Pi = 3.14159265;

struct VSInput
{
    float3 Position : POSITION0;

    float3 Normal : NORMAL0;

    uint InstanceId : SV_InstanceID;
};

struct FSInput
{
    float4 Position : SV_POSITION;

    float3 WorldPosition : TEXCOORD0;

    float3 WorldNormal : TEXCOORD1;

    float4 Color : COLOR0;
};

struct Instance
{
    float4x4 Model;

    float4 Color;
};

struct Constants
{
    float4x4 ViewProjection;

    private float4 CameraPositionAndPadding;

    DescriptorHandle<StructuredBuffer<Instance>> Instances;

    property float3 CameraPosition
    {
        get
        {
            return CameraPositionAndPadding.xyz;
        }
    }
};

ConstantBuffer<Constants> constants;

float3 EvaluateLight(float3 normal, float3 viewDir, float3 lightDir, float3 lightColor, float3 baseColor, float roughness)
{
    float3 halfDir = normalize(lightDir + viewDir);
    float ndotl = max(dot(normal, lightDir), 0.0);
    float ndotv = max(dot(normal, viewDir), 0.001);
    float ndoth = max(dot(normal, halfDir), 0.0);
    float vdoth = max(dot(viewDir, halfDir), 0.0);

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float d = a2 / max(Pi * denom * denom, 1e-4);

    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float gv = ndotv / (ndotv * (1.0 - k) + k);
    float gl = ndotl / (ndotl * (1.0 - k) + k);

    float3 f = 0.04 + 0.35 * pow(1.0 - vdoth, 5.0);
    float3 specular = (d * gv * gl * f) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 diffuse = (1.0 - f) * baseColor / Pi;

    return (diffuse + specular) * lightColor * ndotl;
}

float3 ACESFilm(float3 x)
{
    float3 a = x * (x * 2.51 + 0.03);
    float3 b = x * (x * 2.43 + 0.59) + 0.14;

    return saturate(a / b);
}

[shader("vertex")]
FSInput VSMain(VSInput input)
{
    Instance instance = constants.Instances[input.InstanceId];
    float4 worldPosition = mul(float4(input.Position, 1.0), instance.Model);

    FSInput output;
    output.Position = mul(worldPosition, constants.ViewProjection);
    output.WorldPosition = worldPosition.xyz;
    output.WorldNormal = normalize(mul(input.Normal, (float3x3)instance.Model));
    output.Color = instance.Color;

    return output;
}

[shader("fragment")]
float4 FSMain(FSInput input) : SV_TARGET
{
    float3 normal = normalize(input.WorldNormal);
    float3 viewDir = normalize(constants.CameraPosition - input.WorldPosition);
    float ndotv = max(dot(normal, viewDir), 0.001);

    float3 albedo = input.Color.rgb * lerp(0.68, 1.0, saturate(normal.y * 0.5 + 0.5));
    float cavityAo = lerp(0.38, 1.0, input.Color.a) * lerp(0.65, 1.0, saturate(normal.y * 0.5 + 0.5));

    float3 color = EvaluateLight(normal, viewDir, normalize(float3(0.48, 0.84, 0.36)), float3(2.35, 2.22, 2.05), albedo, 0.26);
    color += EvaluateLight(normal, viewDir, normalize(float3(-0.65, 0.40, -0.55)), float3(0.95, 1.38, 2.25), albedo, 0.26);

    float3 ambient = lerp(float3(0.05, 0.08, 0.15), float3(0.22, 0.32, 0.48), normal.y * 0.5 + 0.5);
    float fresnel = pow(1.0 - ndotv, 4.0);
    color += albedo * ambient * cavityAo + float3(0.32, 0.56, 0.90) * fresnel * 0.16 * cavityAo;

    return float4(pow(ACESFilm(color), 1.0 / 2.2), 1.0);
}
