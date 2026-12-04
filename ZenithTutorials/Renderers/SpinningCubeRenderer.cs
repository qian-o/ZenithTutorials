namespace ZenithTutorials.Renderers;

internal unsafe class SpinningCubeRenderer : Renderer
{
    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;
    private readonly uint indexCount;

    private Texture? depthTexture;
    private float elapsedSeconds = 0.55f;

    public SpinningCubeRenderer()
    {
        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(8, new(0.62f), 0.072f);
        indexCount = (uint)indices.Length;

        vertexBuffer = App.LoadBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.LoadBuffer(indices, BufferUsages.Index);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("SpinningCube.slang", "VSMain");
        using Shader fragmentShader = App.LoadShader("SpinningCube.slang", "FSMain");

        pipeline = App.Context.CreateGraphicsPipeline(new()
        {
            VertexShader = vertexShader,
            FragmentShader = fragmentShader,
            InputLayouts = [inputLayout],
            PrimitiveTopology = PrimitiveTopology.TriangleList,
            AttachmentFormats = new()
            {
                ColorFormats = [App.ColorFormat],
                DepthStencilFormat = PixelFormat.D32FloatS8UInt,
                SampleCount = SampleCount.Count1
            },
            RenderState = new()
            {
                Rasterizer = RasterizerState.CullBack(),
                DepthStencil = DepthStencilState.DepthReadWrite(),
                Blend = BlendState.Opaque()
            }
        });

        Update(0.0);
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;

        Vector3 cameraPosition = new(0.0f, 1.05f, 2.65f);

        Constants constants = new()
        {
            Model = Matrix4x4.CreateRotationY(elapsedSeconds * 0.85f) * Matrix4x4.CreateRotationX(elapsedSeconds * 0.45f),
            View = Matrix4x4.CreateLookAt(cameraPosition, Vector3.Zero, Vector3.UnitY),
            Projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f),
            CameraPosition = cameraPosition
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        if (depthTexture is null)
        {
            depthTexture = App.Context.CreateTexture(TextureDesc.DepthStencilAttachment(PixelFormat.D32FloatS8UInt, App.Width, App.Height, SampleCount.Count1));

            commandBuffer.Transition(depthTexture, default, TextureLayout.Undefined, TextureLayout.DepthStencilAttachment);
        }

        commandBuffer.BeginRenderPass([ColorAttachment.Clear(drawable, App.ClearColor)], DepthStencilAttachment.Clear(depthTexture, 1.0f, 0));

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexed(indexCount, 1, 0, 0, 0);

        commandBuffer.EndRenderPass();
    }

    public override void Resize(uint width, uint height)
    {
        DestroyDepthTexture();
    }

    protected override void Destroy()
    {
        DestroyDepthTexture();

        pipeline?.Dispose();
        constantBuffer?.Dispose();
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private void DestroyDepthTexture()
    {
        depthTexture?.Dispose();
        depthTexture = null;
    }
}

[StructLayout(LayoutKind.Explicit, Size = 208)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 Model;

    [FieldOffset(64)]
    public Matrix4x4 View;

    [FieldOffset(128)]
    public Matrix4x4 Projection;

    [FieldOffset(192)]
    public Vector3 CameraPosition;
}
