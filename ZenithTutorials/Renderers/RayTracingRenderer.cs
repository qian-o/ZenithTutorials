namespace ZenithTutorials.Renderers;

internal unsafe class RayTracingRenderer : Renderer
{
    private readonly Buffer floorVertexBuffer;
    private readonly Buffer floorIndexBuffer;
    private readonly Buffer aabbBuffer;
    private readonly Buffer sphereBuffer;
    private readonly Buffer constantBuffer;
    private readonly BottomLevelAccelerationStructure floorBlas;
    private readonly BottomLevelAccelerationStructure sphereBlas;
    private readonly TopLevelAccelerationStructure tlas;
    private readonly ComputePipeline pipeline;

    private Texture? outputTexture;
    private float elapsedSeconds;

    public RayTracingRenderer()
    {
        if (!App.Context.Capabilities.RayTracingSupported)
        {
            throw new PlatformNotSupportedException("Ray Tracing is not supported by the selected device.");
        }

        Vector3[] floorVertices =
        [
            new(-50.0f, 0.0f, -50.0f),
            new(50.0f, 0.0f, -50.0f),
            new(50.0f, 0.0f, 50.0f),
            new(-50.0f, 0.0f, 50.0f)
        ];

        uint[] floorIndices = [0, 1, 2, 0, 2, 3];

        Sphere[] spheres =
        [
            new()
            {
                Center = new(-2.0f, 1.0f, 1.0f),
                Radius = 1.0f,
                Color = new(0.8f, 0.2f, 0.2f)
            },
            new()
            {
                Center = new(2.0f, 1.2f, -1.0f),
                Radius = 1.2f,
                Color = new(0.2f, 0.4f, 0.8f)
            },
            new()
            {
                Center = new(0.0f, 0.6f, -3.0f),
                Radius = 0.6f,
                Color = new(0.9f, 0.7f, 0.2f)
            }
        ];

        Aabb[] aabbs = new Aabb[spheres.Length];
        for (int i = 0; i < spheres.Length; i++)
        {
            aabbs[i] = new(spheres[i].Center - new Vector3(spheres[i].Radius), spheres[i].Center + new Vector3(spheres[i].Radius));
        }

        floorVertexBuffer = App.LoadBuffer(floorVertices, BufferUsages.StorageReadOnly);
        floorIndexBuffer = App.LoadBuffer(floorIndices, BufferUsages.StorageReadOnly);
        aabbBuffer = App.LoadBuffer(aabbs, BufferUsages.StorageReadOnly);
        sphereBuffer = App.LoadBuffer(spheres, BufferUsages.StorageReadOnly);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        CommandBuffer commandBuffer = App.Context.ComputeQueue.CommandBuffer();

        floorBlas = commandBuffer.BuildAccelerationStructure(new BottomLevelAccelerationStructureDesc()
        {
            Geometries =
            [
                RayTracingGeometry.Triangles(new()
                {
                    VertexBuffer = floorVertexBuffer,
                    VertexCount = (uint)floorVertices.Length,
                    VertexStrideInBytes = (uint)sizeof(Vector3),
                    IndexBuffer = floorIndexBuffer,
                    IndexFormat = IndexFormat.UInt32,
                    IndexCount = (uint)floorIndices.Length,
                    Transform = Matrix4x4.Identity
                }, true)
            ],
            BuildFlags = AccelerationStructureBuildFlags.PreferFastTrace
        });

        sphereBlas = commandBuffer.BuildAccelerationStructure(new BottomLevelAccelerationStructureDesc()
        {
            Geometries =
            [
                RayTracingGeometry.Aabbs(new()
                {
                    Buffer = aabbBuffer,
                    Count = (uint)spheres.Length,
                    StrideInBytes = aabbBuffer.Desc.StrideInBytes
                }, true)
            ],
            BuildFlags = AccelerationStructureBuildFlags.PreferFastTrace
        });

        tlas = commandBuffer.BuildAccelerationStructure(new TopLevelAccelerationStructureDesc()
        {
            Instances =
            [
                new()
                {
                    AccelerationStructure = floorBlas,
                    InstanceId = 0,
                    VisibilityMask = 0xFF,
                    Transform = Matrix4x4.Identity
                },
                new()
                {
                    AccelerationStructure = sphereBlas,
                    InstanceId = 1,
                    VisibilityMask = 0xFF,
                    Transform = Matrix4x4.Identity
                }
            ],
            BuildFlags = AccelerationStructureBuildFlags.PreferFastTrace
        });

        commandBuffer.Submit().Wait();

        using Shader computeShader = App.LoadShader("RayTracing.slang", "CSMain");

        pipeline = App.Context.CreateComputePipeline(new() { ComputeShader = computeShader });
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        bool isFirstFrame = outputTexture is null;

        if (outputTexture is null)
        {
            outputTexture = App.Context.CreateTexture(new()
            {
                Type = TextureType.Texture2D,
                Format = PixelFormat.R16G16B16A16Float,
                Width = App.Width,
                Height = App.Height,
                Depth = 1,
                MipLevels = 1,
                ArrayLayers = 1,
                SampleCount = SampleCount.Count1,
                Usages = TextureUsages.Sampled | TextureUsages.Storage
            });
        }

        Constants constants = new()
        {
            Position = new(12.0f * MathF.Sin(elapsedSeconds * 0.3f), 4.0f + MathF.Sin(elapsedSeconds * 0.2f), -12.0f * MathF.Cos(elapsedSeconds * 0.3f)),
            Scene = tlas.Handle,
            Spheres = sphereBuffer.StorageReadOnlyHandle,
            OutputTexture = outputTexture.StorageHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        ThreadGroup group = pipeline.Desc.ComputeShader.Desc.ThreadGroup;

        commandBuffer.Transition(outputTexture, default, isFirstFrame ? TextureLayout.Undefined : TextureLayout.Sampled, TextureLayout.Storage);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);
        commandBuffer.Dispatch((App.Width + group.X - 1) / group.X, (App.Height + group.Y - 1) / group.Y, 1);

        commandBuffer.Transition(outputTexture, default, TextureLayout.Storage, TextureLayout.Sampled);

        App.PresentTexture(commandBuffer, drawable, outputTexture, true);
    }

    public override void Resize(uint width, uint height)
    {
        DestroyOutputTexture();
    }

    protected override void Destroy()
    {
        DestroyOutputTexture();

        pipeline?.Dispose();
        tlas?.Dispose();
        sphereBlas?.Dispose();
        floorBlas?.Dispose();
        constantBuffer?.Dispose();
        sphereBuffer?.Dispose();
        aabbBuffer?.Dispose();
        floorIndexBuffer?.Dispose();
        floorVertexBuffer?.Dispose();
    }

    private void DestroyOutputTexture()
    {
        outputTexture?.Dispose();
        outputTexture = null;
    }
}

[StructLayout(LayoutKind.Sequential)]
file readonly struct Aabb(Vector3 min, Vector3 max)
{
    public readonly Vector3 Min = min;

    public readonly Vector3 Max = max;
}

[StructLayout(LayoutKind.Explicit, Size = 48)]
file struct Constants
{
    [FieldOffset(0)]
    public Vector3 Position;

    [FieldOffset(16)]
    public ResourceHandle Scene;

    [FieldOffset(24)]
    public ResourceHandle Spheres;

    [FieldOffset(32)]
    public ResourceHandle OutputTexture;
}

[StructLayout(LayoutKind.Explicit, Size = 32)]
file struct Sphere
{
    [FieldOffset(0)]
    public Vector3 Center;

    [FieldOffset(12)]
    public float Radius;

    [FieldOffset(16)]
    public Vector3 Color;
}
