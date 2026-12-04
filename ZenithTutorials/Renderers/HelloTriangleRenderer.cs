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
            new(PointOnCircle(90.0f, Radius), new(0.96f, 0.12f, 0.24f, 1.0f)),
            new(PointOnCircle(210.0f, Radius), new(0.06f, 0.78f, 0.52f, 1.0f)),
            new(PointOnCircle(330.0f, Radius), new(0.14f, 0.38f, 0.98f, 1.0f))
        ];

        vertexBuffer = App.LoadBuffer(vertices, BufferUsages.Vertex);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float4, Semantic = ElementSemantic.Color });

        using Shader vertexShader = App.LoadShader("HelloTriangle.slang", "VSMain");
        using Shader fragmentShader = App.LoadShader("HelloTriangle.slang", "FSMain");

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

        Update(0.0);
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;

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
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        commandBuffer.BeginRenderPass([ColorAttachment.Clear(drawable, App.ClearColor)], null);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.Draw(3, 1, 0, 0);

        commandBuffer.EndRenderPass();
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

[StructLayout(LayoutKind.Sequential)]
file readonly struct Vertex(Vector3 position, Vector4 color)
{
    public readonly Vector3 Position = position;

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
