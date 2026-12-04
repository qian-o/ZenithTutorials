namespace ZenithTutorials.Renderers;

internal unsafe class MeshShadingRenderer : Renderer
{
    private readonly Buffer vertexBuffer;
    private readonly Buffer triangleBuffer;
    private readonly Buffer constantBuffer;
    private readonly MeshShadingPipeline pipeline;

    private Texture? depthTexture;
    private float elapsedSeconds;

    public MeshShadingRenderer()
    {
        if (!App.Context.Capabilities.MeshShadingSupported)
        {
            throw new PlatformNotSupportedException("Mesh Shading is not supported by the selected device.");
        }

        (GeometryHelper.SphereVertex[] sphereVertices, GeometryHelper.SphereTriangle[] faceTriangles) = GeometryHelper.CreateSphereMeshlets(6, 0.44f);

        vertexBuffer = App.LoadBuffer(sphereVertices, BufferUsages.StorageReadOnly);
        triangleBuffer = App.LoadBuffer(faceTriangles, BufferUsages.StorageReadOnly);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        using Shader taskShader = App.LoadShader("MeshShading.slang", "ASMain");
        using Shader meshShader = App.LoadShader("MeshShading.slang", "MSMain");
        using Shader fragmentShader = App.LoadShader("MeshShading.slang", "FSMain");

        pipeline = App.Context.CreateMeshShadingPipeline(new()
        {
            TaskShader = taskShader,
            MeshShader = meshShader,
            FragmentShader = fragmentShader,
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

        float angle = elapsedSeconds * 0.28f;
        Vector3 cameraPosition = new(34.0f * MathF.Sin(angle), 18.0f * MathF.Sin(elapsedSeconds * 0.2f), 34.0f * MathF.Cos(angle));

        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, Vector3.Zero, Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 200.0f);
        Matrix4x4 viewProjection = view * projection;

        Constants constants = new()
        {
            ViewProjection = viewProjection,
            FrustumPlanes = new(viewProjection),
            CameraPosition = cameraPosition,
            Vertices = vertexBuffer.StorageReadOnlyHandle,
            Triangles = triangleBuffer.StorageReadOnlyHandle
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
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DispatchMesh(32, 1, 1);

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
        triangleBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private void DestroyDepthTexture()
    {
        depthTexture?.Dispose();
        depthTexture = null;
    }
}

[InlineArray(6)]
file struct FrustumPlanes
{
    private Vector4 element0;

    public FrustumPlanes(Matrix4x4 matrix)
    {
        Span<Vector4> planes = this;
        planes[0] = NormalizePlane(new(matrix.M11 + matrix.M14, matrix.M21 + matrix.M24, matrix.M31 + matrix.M34, matrix.M41 + matrix.M44));
        planes[1] = NormalizePlane(new(matrix.M14 - matrix.M11, matrix.M24 - matrix.M21, matrix.M34 - matrix.M31, matrix.M44 - matrix.M41));
        planes[2] = NormalizePlane(new(matrix.M12 + matrix.M14, matrix.M22 + matrix.M24, matrix.M32 + matrix.M34, matrix.M42 + matrix.M44));
        planes[3] = NormalizePlane(new(matrix.M14 - matrix.M12, matrix.M24 - matrix.M22, matrix.M34 - matrix.M32, matrix.M44 - matrix.M42));
        planes[4] = NormalizePlane(new(matrix.M13, matrix.M23, matrix.M33, matrix.M43));
        planes[5] = NormalizePlane(new(matrix.M14 - matrix.M13, matrix.M24 - matrix.M23, matrix.M34 - matrix.M33, matrix.M44 - matrix.M43));
    }

    private static Vector4 NormalizePlane(Vector4 plane)
    {
        return plane / new Vector3(plane.X, plane.Y, plane.Z).Length();
    }
}

[StructLayout(LayoutKind.Explicit, Size = 208)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 ViewProjection;

    [FieldOffset(64)]
    public FrustumPlanes FrustumPlanes;

    [FieldOffset(160)]
    public Vector3 CameraPosition;

    [FieldOffset(176)]
    public ResourceHandle Vertices;

    [FieldOffset(184)]
    public ResourceHandle Triangles;
}
