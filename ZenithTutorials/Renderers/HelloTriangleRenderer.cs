using System.Numerics;
using System.Runtime.InteropServices;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class HelloTriangleRenderer : Renderer
{
    private readonly Buffer vertexBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;

    private float elapsedSeconds;

    public HelloTriangleRenderer()
    {
        const float Radius = 0.62f;

        Vertex[] vertices =
        [
            new(PointOnCircle(90.0f, Radius), new(0.95f, 0.05f, 0.16f, 1.0f)),
            new(PointOnCircle(210.0f, Radius), new(0.02f, 0.72f, 0.36f, 1.0f)),
            new(PointOnCircle(330.0f, Radius), new(0.04f, 0.20f, 0.96f, 1.0f))
        ];

        vertexBuffer = App.CreateBuffer<Vertex>(vertices, BufferUsages.Vertex);
        constantBuffer = App.CreateConstantBuffer<Constants>();

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float4, Semantic = ElementSemantic.Color });

        using Shader vertexShader = App.LoadShader("HelloTriangle.slang", "MainVS");
        using Shader fragmentShader = App.LoadShader("HelloTriangle.slang", "MainFS");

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
                Blend = BlendState.Opaque()
            }
        });
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Hello Triangle");

        Constants constants = new()
        {
            Time = elapsedSeconds,
            AspectRatio = App.AspectRatio
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        commandBuffer.BeginRenderPass([ColorAttachment.Clear(drawable, App.ClearColor)], null);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.Draw(3, 1, 0, 0);

        commandBuffer.EndRenderPass();
        commandBuffer.EndDebugEvent();

        return null;
    }

    protected override void Destroy()
    {
        pipeline?.Dispose();
        constantBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private static Vector3 PointOnCircle(float degrees, float radius)
    {
        float radians = float.DegreesToRadians(degrees);

        return new(MathF.Cos(radians) * radius, MathF.Sin(radians) * radius, 0.0f);
    }
}

[StructLayout(LayoutKind.Explicit, Size = 28)]
file readonly struct Vertex(Vector3 position, Vector4 color)
{
    [FieldOffset(0)]
    public readonly Vector3 Position = position;

    [FieldOffset(12)]
    public readonly Vector4 Color = color;
}

[StructLayout(LayoutKind.Explicit, Size = 16)]
file struct Constants
{
    [FieldOffset(0)]
    public float Time;

    [FieldOffset(4)]
    public float AspectRatio;
}
