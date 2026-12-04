static const float Pi = 3.14159265;
static const uint GridSize = 10;
static const float InstanceSpacing = 2.5;
static const uint TaskGroupSize = 32;
static const float BoundingSphereRadius = 0.44;

static const uint FaceCount = 6;
static const uint FaceVertexCount = 49;
static const uint FaceTriangleCount = 72;

struct Vertex
{
    private float4 PositionAndPadding;

    private float4 NormalAndPadding;

    property float3 Position
    {
        get
        {
            return PositionAndPadding.xyz;
        }
    }

    property float3 Normal
    {
        get
        {
            return NormalAndPadding.xyz;
        }
    }
};

struct Triangle
{
    private uint4 IndicesAndPadding;

    property uint3 Indices
    {
        get
        {
            return IndicesAndPadding.xyz;
        }
    }
};

struct Payload
{
    uint InstanceIndices[TaskGroupSize];
};

struct FSInput
{
    float4 Position : SV_POSITION;

    float3 WorldPosition : TEXCOORD0;

    float3 WorldNormal : TEXCOORD1;

    float3 Color : COLOR0;

    float LatticeAo : TEXCOORD2;
};

struct Constants
{
    float4x4 ViewProjection;

    float4 FrustumPlanes[6];

    private float4 CameraPositionAndPadding;

    DescriptorHandle<StructuredBuffer<Vertex>> Vertices;

    DescriptorHandle<StructuredBuffer<Triangle>> Triangles;

    property float3 CameraPosition
    {
        get
        {
            return CameraPositionAndPadding.xyz;
        }
    }
};

ConstantBuffer<Constants> constants;

groupshared Payload sharedPayload;
groupshared uint visibleCount;

void DecomposeInstanceId(uint id, out uint x, out uint y, out uint z)
{
    x = id % GridSize;
    y = (id / GridSize) % GridSize;
    z = id / (GridSize * GridSize);
}

float3 InstancePosition(uint id)
{
    uint x, y, z;
    DecomposeInstanceId(id, x, y, z);

    return (float3(x, y, z) - float(GridSize - 1) * 0.5) * InstanceSpacing;
}

float3 InstanceColor(uint id, out float latticeAo)
{
    uint x, y, z;
    DecomposeInstanceId(id, x, y, z);

    float3 t = float3(x, y, z) / float(GridSize - 1);
    latticeAo = lerp(0.55, 1.0, saturate(length(t - 0.5) * 1.35));

    return pow(0.05 + 0.92 * t, 2.1);
}

bool IsFrustumCulled(float3 center, float radius)
{
    for (uint i = 0; i < 6; i++)
    {
        float4 plane = constants.FrustumPlanes[i];
        if (dot(plane.xyz, center) + plane.w < -radius)
        {
            return true;
        }
    }

    return false;
}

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

    float3 f = 0.05 + 0.35 * pow(1.0 - vdoth, 5.0);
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

[shader("task")]
[numthreads(TaskGroupSize, 1, 1)]
void ASMain(uint groupId : SV_GroupID, uint groupThreadId : SV_GroupThreadID)
{
    uint instanceIndex = groupId * TaskGroupSize + groupThreadId;

    bool visible = false;
    if (instanceIndex < GridSize * GridSize * GridSize)
    {
        float3 worldPos = InstancePosition(instanceIndex);
        visible = !IsFrustumCulled(worldPos, BoundingSphereRadius);
    }

    if (groupThreadId == 0)
    {
        visibleCount = 0;
    }

    GroupMemoryBarrierWithGroupSync();

    if (visible)
    {
        uint offset;
        InterlockedAdd(visibleCount, 1, offset);
        sharedPayload.InstanceIndices[offset] = instanceIndex;
    }

    GroupMemoryBarrierWithGroupSync();

    DispatchMesh(visibleCount * FaceCount, 1, 1, sharedPayload);
}

[shader("mesh")]
[numthreads(96, 1, 1)]
[outputtopology("triangle")]
void MSMain(uint groupId : SV_GroupID, uint groupThreadId : SV_GroupThreadID, in payload Payload meshPayload, OutputVertices<FSInput, 49> outVertices, OutputIndices<uint3, 72> outIndices)
{
    uint instanceIndex = meshPayload.InstanceIndices[groupId / FaceCount];
    uint faceIndex = groupId % FaceCount;
    float3 instancePos = InstancePosition(instanceIndex);
    float latticeAo;
    float3 color = InstanceColor(instanceIndex, latticeAo);

    SetMeshOutputCounts(FaceVertexCount, FaceTriangleCount);

    if (groupThreadId < FaceVertexCount)
    {
        Vertex v = constants.Vertices[faceIndex * FaceVertexCount + groupThreadId];
        float3 worldPos = v.Position + instancePos;

        FSInput output;
        output.Position = mul(float4(worldPos, 1.0), constants.ViewProjection);
        output.WorldPosition = worldPos;
        output.WorldNormal = v.Normal;
        output.Color = color;
        output.LatticeAo = latticeAo;

        outVertices[groupThreadId] = output;
    }

    if (groupThreadId < FaceTriangleCount)
    {
        outIndices[groupThreadId] = constants.Triangles[groupThreadId].Indices;
    }
}

[shader("fragment")]
float4 FSMain(FSInput input) : SV_TARGET
{
    float3 normal = normalize(input.WorldNormal);
    float3 viewDir = normalize(constants.CameraPosition - input.WorldPosition);
    float ndotv = max(dot(normal, viewDir), 0.001);

    float3 keyDir = normalize(float3(0.55, 0.72, 0.45));
    float3 fillDir = normalize(float3(-0.68, 0.30, -0.65));
    float3 color = EvaluateLight(normal, viewDir, keyDir, float3(2.45, 2.38, 2.28), input.Color, 0.18);
    color += EvaluateLight(normal, viewDir, fillDir, float3(0.75, 1.05, 1.65), input.Color, 0.26);

    float3 ambient = lerp(float3(0.04, 0.06, 0.11), float3(0.18, 0.24, 0.36), normal.y * 0.5 + 0.5);
    float rim = pow(1.0 - ndotv, 4.0);
    color = (color + input.Color * ambient + float3(0.35, 0.55, 0.90) * rim * 0.18) * input.LatticeAo;

    return float4(pow(ACESFilm(color), 1.0 / 2.2), 1.0);
}
