using System.Numerics;
using System.Runtime.InteropServices;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using Buffer = Zenith.NET.Buffer;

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

    private uint width;
    private uint height;
    private Texture outputTexture = null!;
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
                Color = new(0.82f, 0.14f, 0.18f)
            },
            new()
            {
                Center = new(2.0f, 1.2f, -1.0f),
                Radius = 1.2f,
                Color = new(0.14f, 0.42f, 0.86f)
            },
            new()
            {
                Center = new(0.0f, 0.6f, -3.0f),
                Radius = 0.6f,
                Color = new(0.92f, 0.68f, 0.14f)
            }
        ];

        Aabb[] aabbs = new Aabb[spheres.Length];
        for (int i = 0; i < spheres.Length; i++)
        {
            aabbs[i] = new(spheres[i].Center - new Vector3(spheres[i].Radius), spheres[i].Center + new Vector3(spheres[i].Radius));
        }

        floorVertexBuffer = App.CreateBuffer<Vector3>(floorVertices, BufferUsages.StorageReadOnly);
        floorIndexBuffer = App.CreateBuffer<uint>(floorIndices, BufferUsages.StorageReadOnly);
        aabbBuffer = App.CreateBuffer<Aabb>(aabbs, BufferUsages.StorageReadOnly);
        sphereBuffer = App.CreateBuffer<Sphere>(spheres, BufferUsages.StorageReadOnly);
        constantBuffer = App.CreateConstantBuffer<Constants>();

        CommandBuffer commandBuffer = App.Context.GraphicsQueue.CommandBuffer();

        floorBlas = commandBuffer.BuildAccelerationStructure(new BottomLevelAccelerationStructureDesc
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
                }, isOpaque: true)
            ],
            BuildFlags = AccelerationStructureBuildFlags.PreferFastTrace
        });

        sphereBlas = commandBuffer.BuildAccelerationStructure(new BottomLevelAccelerationStructureDesc
        {
            Geometries =
            [
                RayTracingGeometry.Aabbs(new()
                {
                    Buffer = aabbBuffer,
                    Count = (uint)spheres.Length,
                    StrideInBytes = aabbBuffer.Desc.StrideInBytes
                }, isOpaque: true)
            ],
            BuildFlags = AccelerationStructureBuildFlags.PreferFastTrace
        });

        tlas = commandBuffer.BuildAccelerationStructure(new TopLevelAccelerationStructureDesc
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

        using Shader computeShader = App.LoadShader("RayTracing.slang", "MainCS");

        pipeline = App.Context.CreateComputePipeline(new() { ComputeShader = computeShader });

        Resize(App.PhysicalWidth, App.PhysicalHeight);
    }

    public override Texture Output => outputTexture;

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Ray Tracing");

        Constants constants = new()
        {
            Position = new(12.0f * MathF.Sin(elapsedSeconds * 0.3f), 4.0f + MathF.Sin(elapsedSeconds * 0.2f), -12.0f * MathF.Cos(elapsedSeconds * 0.3f)),
            Width = width,
            Height = height,
            Scene = tlas.Handle,
            Spheres = sphereBuffer.StorageReadOnlyHandle,
            Output = outputTexture.StorageHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        ThreadGroup group = pipeline.Desc.ComputeShader.Desc.ThreadGroup;

        commandBuffer.Transition(outputTexture, default, TextureLayout.Undefined, TextureLayout.Storage);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);
        commandBuffer.Dispatch((width + group.X - 1) / group.X, (height + group.Y - 1) / group.Y, 1);

        commandBuffer.Transition(outputTexture, default, TextureLayout.Storage, TextureLayout.Sampled);

        commandBuffer.EndDebugEvent();

        return null;
    }

    public override void Resize(uint targetWidth, uint targetHeight)
    {
        if (width == targetWidth && height == targetHeight)
        {
            return;
        }

        DestroyResources();
        CreateResources(targetWidth, targetHeight);
    }

    protected override void Destroy()
    {
        DestroyResources();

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

    private void CreateResources(uint targetWidth, uint targetHeight)
    {
        width = targetWidth;
        height = targetHeight;

        outputTexture = App.Context.CreateTexture(TextureDesc.Texture2D(PixelFormat.R16G16B16A16Float, targetWidth, targetHeight, 1, SampleCount.Count1) with
        {
            Usages = TextureUsages.Sampled | TextureUsages.Storage
        });
    }

    private void DestroyResources()
    {
        outputTexture?.Dispose();
        outputTexture = null!;

        width = 0;
        height = 0;
    }
}

[StructLayout(LayoutKind.Explicit, Size = 24)]
file readonly struct Aabb(Vector3 min, Vector3 max)
{
    [FieldOffset(0)]
    public readonly Vector3 Min = min;

    [FieldOffset(12)]
    public readonly Vector3 Max = max;
}

[StructLayout(LayoutKind.Explicit, Size = 48)]
file struct Constants
{
    [FieldOffset(0)]
    public Vector3 Position;

    [FieldOffset(12)]
    public uint Width;

    [FieldOffset(16)]
    public uint Height;

    [FieldOffset(24)]
    public ResourceHandle Scene;

    [FieldOffset(32)]
    public ResourceHandle Spheres;

    [FieldOffset(40)]
    public ResourceHandle Output;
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
