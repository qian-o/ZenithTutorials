using System.Numerics;
using System.Runtime.InteropServices;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class TexturedQuadRenderer : Renderer
{
    private static readonly Vector3 CameraPosition = new(0.0f, 0.0f, 2.35f);

    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Texture texture;
    private readonly Sampler sampler;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;
    private readonly uint indexCount;

    private float elapsedSeconds;

    public TexturedQuadRenderer()
    {
        Vertex[] vertices =
        [
            new(new(-0.72f, 0.72f, -0.06f), new(0.0f, 0.0f, 1.0f)),
            new(new(0.72f, 0.72f, -0.06f), new(1.0f, 0.0f, 1.0f)),
            new(new(0.72f, -0.72f, -0.06f), new(1.0f, 1.0f, 1.0f)),
            new(new(-0.72f, -0.72f, -0.06f), new(0.0f, 1.0f, 1.0f)),

            new(new(-0.5f, 0.5f, 0.0f), new(0.0f, 0.0f, 0.0f)),
            new(new(0.5f, 0.5f, 0.0f), new(1.0f, 0.0f, 0.0f)),
            new(new(0.5f, -0.5f, 0.0f), new(1.0f, 1.0f, 0.0f)),
            new(new(-0.5f, -0.5f, 0.0f), new(0.0f, 1.0f, 0.0f))
        ];

        uint[] indices = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        indexCount = (uint)indices.Length;

        vertexBuffer = App.CreateBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.CreateBuffer(indices, BufferUsages.Index);
        texture = App.LoadTexture("shoko.png");
        sampler = App.Context.CreateSampler(SamplerDesc.LinearClamp());
        constantBuffer = App.CreateConstantBuffer<Constants>();

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.TexCoord });

        using Shader vertexShader = App.LoadShader("TexturedQuad.slang", "MainVS");
        using Shader fragmentShader = App.LoadShader("TexturedQuad.slang", "MainFS");

        pipeline = App.Context.CreateGraphicsPipeline(new()
        {
            VertexShader = vertexShader,
            FragmentShader = fragmentShader,
            InputLayouts = [inputLayout],
            PrimitiveTopology = PrimitiveTopology.TriangleList,
            AttachmentFormats = new()
            {
                ColorFormats = [App.ColorFormat],
                SampleCount = SampleCount.Count1
            },
            RenderState = new()
            {
                Rasterizer = RasterizerState.CullNone(),
                DepthStencil = DepthStencilState.DepthNone(),
                Blend = BlendState.AlphaBlend()
            }
        });
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Textured Quad");

        float textureAspect = (float)texture.Desc.Width / texture.Desc.Height;
        Vector3 cardScale = textureAspect >= 1.0f ? new(1.42f, 1.42f / textureAspect, 1.0f) : new(1.42f * textureAspect, 1.42f, 1.0f);
        Matrix4x4 model = Matrix4x4.CreateScale(cardScale) * Matrix4x4.CreateRotationY(MathF.Sin(elapsedSeconds * 0.7f) * 0.22f) * Matrix4x4.CreateRotationX(MathF.Cos(elapsedSeconds * 0.5f) * 0.10f);

        Matrix4x4 view = Matrix4x4.CreateLookAt(CameraPosition, Vector3.Zero, Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f);

        Constants constants = new()
        {
            Model = model,
            ViewProjection = view * projection,
            CameraPosition = CameraPosition,
            Texture = texture.SampledHandle,
            Sampler = sampler.Handle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        commandBuffer.BeginRenderPass([ColorAttachment.Clear(drawable, App.ClearColor)], null);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexed(indexCount, 1, 0, 0, 0);

        commandBuffer.EndRenderPass();
        commandBuffer.EndDebugEvent();

        return null;
    }

    protected override void Destroy()
    {
        pipeline?.Dispose();
        constantBuffer?.Dispose();
        sampler?.Dispose();
        texture?.Dispose();
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }
}

[StructLayout(LayoutKind.Explicit, Size = 24)]
file readonly struct Vertex(Vector3 position, Vector3 texCoordAndShadow)
{
    [FieldOffset(0)]
    public readonly Vector3 Position = position;

    [FieldOffset(12)]
    public readonly Vector3 TexCoordAndShadow = texCoordAndShadow;
}

[StructLayout(LayoutKind.Explicit, Size = 160)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 Model;

    [FieldOffset(64)]
    public Matrix4x4 ViewProjection;

    [FieldOffset(128)]
    public Vector3 CameraPosition;

    [FieldOffset(144)]
    public ResourceHandle Texture;

    [FieldOffset(152)]
    public ResourceHandle Sampler;
}
