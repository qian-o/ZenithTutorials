namespace ZenithTutorials.Renderers;

internal unsafe class IndirectDrawingRenderer : Renderer
{
    private const uint GridSize = 8;

    private readonly Instance[] instances = new Instance[GridSize * GridSize];
    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer indirectBuffer;
    private readonly Buffer instanceBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;

    private Texture? depthTexture;
    private float elapsedSeconds;

    public IndirectDrawingRenderer()
    {
        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(5, new(0.43f, 0.50f, 0.43f), 0.052f);

        IndirectDrawIndexedArgs arguments = new()
        {
            IndexCount = (uint)indices.Length,
            InstanceCount = GridSize * GridSize
        };

        vertexBuffer = App.LoadBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.LoadBuffer(indices, BufferUsages.Index);
        indirectBuffer = App.LoadBuffer([arguments], BufferUsages.Indirect);
        instanceBuffer = App.LoadBuffer(instances, BufferUsages.StorageReadOnly);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("IndirectDrawing.slang", "VSMain");
        using Shader fragmentShader = App.LoadShader("IndirectDrawing.slang", "FSMain");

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

        Resize(App.Width, App.Height);
        Update(0.0);
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;

        Vector3 lowColor = new(0.025f, 0.075f, 0.34f);
        Vector3 midColor = new(0.025f, 0.38f, 0.68f);
        Vector3 highColor = new(0.86f, 0.28f, 0.10f);

        fixed (Instance* pointer = instances)
        {
            for (uint i = 0; i < GridSize * GridSize; i++)
            {
                uint x = i % GridSize;
                uint z = i / GridSize;
                float offsetX = (x - ((GridSize - 1) * 0.5f)) * 0.96f;
                float offsetZ = (z - ((GridSize - 1) * 0.5f)) * 0.96f;
                float radialDist = MathF.Sqrt((offsetX * offsetX) + (offsetZ * offsetZ));
                float wave = MathF.Sin((radialDist * 0.85f) - (elapsedSeconds * 2.1f));
                float heightFactor = (wave * 0.5f) + 0.5f;

                Vector3 color = heightFactor < 0.5f
                                    ? Vector3.Lerp(lowColor, midColor, heightFactor * 2.0f)
                                    : Vector3.Lerp(midColor, highColor, (heightFactor - 0.5f) * 2.0f);

                pointer[i] = new()
                {
                    Model = Matrix4x4.CreateTranslation(offsetX, wave * 0.65f, offsetZ),
                    Color = new(color, heightFactor)
                };
            }

            instanceBuffer.Upload(0, new()
            {
                Pointer = (nint)pointer,
                SizeInBytes = (uint)(sizeof(Instance) * instances.Length)
            });
        }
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

        commandBuffer.DrawIndexedIndirect(indirectBuffer, 0, 1);

        commandBuffer.EndRenderPass();
    }

    public override void Resize(uint width, uint height)
    {
        DestroyDepthTexture();

        Vector3 cameraPosition = new(7.2f, 6.4f, 7.2f);
        float aspectRatio = height > 0 ? (float)width / height : 1.0f;
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, -0.15f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(42.0f), aspectRatio, 0.1f, 100.0f);

        Constants constants = new()
        {
            ViewProjection = view * projection,
            CameraPosition = cameraPosition,
            Instances = instanceBuffer.StorageReadOnlyHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });
    }

    protected override void Destroy()
    {
        DestroyDepthTexture();

        pipeline?.Dispose();
        constantBuffer?.Dispose();
        instanceBuffer?.Dispose();
        indirectBuffer?.Dispose();
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private void DestroyDepthTexture()
    {
        depthTexture?.Dispose();
        depthTexture = null;
    }

    [StructLayout(LayoutKind.Explicit, Size = 80)]
    private struct Instance
    {
        [FieldOffset(0)]
        public Matrix4x4 Model;

        [FieldOffset(64)]
        public Vector4 Color;
    }
}

[StructLayout(LayoutKind.Explicit, Size = 96)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 ViewProjection;

    [FieldOffset(64)]
    public Vector3 CameraPosition;

    [FieldOffset(80)]
    public ResourceHandle Instances;
}
