struct FSInput
{
    float4 Position : SV_POSITION;

    float2 TexCoord : TEXCOORD0;
};

struct Constants
{
    DescriptorHandle<Texture2D> Image;

    DescriptorHandle<SamplerState> Sampler;
};

ConstantBuffer<Constants> constants;

[shader("vertex")]
FSInput VSMain(uint vertexId : SV_VertexID)
{
    float2 texCoord = float2((vertexId << 1) & 2, vertexId & 2);

    FSInput output;
    output.Position = float4(texCoord * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    output.TexCoord = texCoord;

    return output;
}

[shader("fragment")]
float4 FSMain(FSInput input) : SV_TARGET
{
    return constants.Image.Sample(constants.Sampler, input.TexCoord);
}
