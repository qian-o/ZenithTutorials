using Hexa.NET.ImGui;
using Zenith.NET.Extensions.Upscaling;

namespace ZenithTutorials.Renderers;

internal unsafe class RayReconstructionRenderer : Renderer
{
    private readonly Buffer floorVertexBuffer;
    private readonly Buffer floorIndexBuffer;
    private readonly Buffer aabbBuffer;
    private readonly Buffer constantBuffer;
    private readonly BottomLevelAccelerationStructure floorBlas;
    private readonly BottomLevelAccelerationStructure sphereBlas;
    private readonly TopLevelAccelerationStructure tlas;
    private readonly ComputePipeline pipeline;

    private RayReconstruction? rayReconstruction;
    private Texture? colorTexture;
    private Texture? depthTexture;
    private Texture? motionVectorsTexture;
    private Texture? diffuseAlbedoTexture;
    private Texture? specularAlbedoTexture;
    private Texture? normalsTexture;
    private Texture? roughnessTexture;
    private Matrix4x4 previousViewProjection = Matrix4x4.Identity;
    private UpscalingQuality quality = UpscalingQuality.Quality;
    private float elapsedSeconds;
    private float deltaSeconds = 1.0f / 60.0f;
    private uint frameIndex;
    private bool isReconstructionEnabled = true;
    private bool pendingHistoryReset;

    public RayReconstructionRenderer()
    {
        App.Context.InitializeUpscaling();

        if (!App.Context.Capabilities.RayTracingSupported || !App.Context.Capabilities.RayReconstructionSupported)
        {
            throw new PlatformNotSupportedException("Ray Reconstruction requires both Ray Tracing and Ray Reconstruction support.");
        }

        Vector3[] floorVertices =
        [
            new(-60.0f, 0.0f, -60.0f),
            new(60.0f, 0.0f, -60.0f),
            new(60.0f, 0.0f, 60.0f),
            new(-60.0f, 0.0f, 60.0f)
        ];

        uint[] floorIndices = [0, 1, 2, 0, 2, 3];
        (Vector3 Center, float Radius)[] spheres =
        [
            (new(-1.8f, 1.0f, 0.3f), 1.0f),
            (new(0.1f, 0.75f, -1.3f), 0.75f),
            (new(1.7f, 0.9f, 0.6f), 0.9f)
        ];

        Aabb[] sphereAabbs = new Aabb[spheres.Length];
        for (int i = 0; i < spheres.Length; i++)
        {
            sphereAabbs[i] = new(spheres[i].Center - new Vector3(spheres[i].Radius), spheres[i].Center + new Vector3(spheres[i].Radius));
        }

        floorVertexBuffer = App.LoadBuffer(floorVertices, BufferUsages.StorageReadOnly);
        floorIndexBuffer = App.LoadBuffer(floorIndices, BufferUsages.StorageReadOnly);
        aabbBuffer = App.LoadBuffer(sphereAabbs, BufferUsages.StorageReadOnly);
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
                    Count = (uint)sphereAabbs.Length,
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

        using Shader computeShader = App.LoadShader("RayReconstruction.slang", "CSMain");

        pipeline = App.Context.CreateComputePipeline(new() { ComputeShader = computeShader });
    }

    public override void Update(double deltaSeconds)
    {
        this.deltaSeconds = Math.Max((float)deltaSeconds, 1e-4f);
        elapsedSeconds += this.deltaSeconds;
    }

    public override void DrawUI()
    {
        ImGui.SetNextWindowPos(new(10.0f, 92.0f), ImGuiCond.Always, Vector2.Zero);

        if (ImGui.Begin("Ray Reconstruction", ImGuiWindowFlags.AlwaysAutoResize | ImGuiWindowFlags.NoMove | ImGuiWindowFlags.NoSavedSettings))
        {
            if (ImGui.Checkbox("Enable Ray Reconstruction", ref isReconstructionEnabled) && isReconstructionEnabled)
            {
                pendingHistoryReset = true;
            }

            int qualityIndex = (int)quality;
            if (ImGui.Combo("Quality", ref qualityIndex, "Native\0Quality\0Balanced\0Performance\0Ultra Performance\0"))
            {
                UpscalingQuality selectedQuality = (UpscalingQuality)qualityIndex;
                if (quality != selectedQuality)
                {
                    quality = selectedQuality;

                    App.Context.GraphicsQueue.Timeline.Signal().Wait();

                    DestroyUpscalingResources();
                    frameIndex = 0;
                    pendingHistoryReset = false;
                }
            }

            if (rayReconstruction is not null)
            {
                ImGui.Text($"Render: {rayReconstruction.Desc.RenderWidth}x{rayReconstruction.Desc.RenderHeight} -> {App.Width}x{App.Height}");
            }
        }

        ImGui.End();
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        bool reset = frameIndex is 0;

        if (rayReconstruction is null)
        {
            RayReconstructionDesc desc = RayReconstructionDesc.Preset(PixelFormat.R16G16B16A16Float, App.Width, App.Height, quality);

            rayReconstruction = App.Context.CreateRayReconstruction(desc);
            colorTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, desc.RenderWidth, desc.RenderHeight);
            depthTexture = CreateInputTexture(PixelFormat.R32Float, desc.RenderWidth, desc.RenderHeight);
            motionVectorsTexture = CreateInputTexture(PixelFormat.R16G16Float, desc.RenderWidth, desc.RenderHeight);
            diffuseAlbedoTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, desc.RenderWidth, desc.RenderHeight);
            specularAlbedoTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, desc.RenderWidth, desc.RenderHeight);
            normalsTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, desc.RenderWidth, desc.RenderHeight);
            roughnessTexture = CreateInputTexture(PixelFormat.R16Float, desc.RenderWidth, desc.RenderHeight);
            reset = true;
        }

        Vector3 cameraPosition = new(7.2f * MathF.Sin(elapsedSeconds * 0.3f), 2.6f, 7.2f * MathF.Cos(elapsedSeconds * 0.3f));
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, 0.85f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f);
        Matrix4x4 currentViewProjection = view * projection;

        Vector2 jitterOffset = isReconstructionEnabled ? UpscalingHelper.JitterOffset(frameIndex, rayReconstruction.Desc) : Vector2.Zero;
        Matrix4x4 jitteredProjection = isReconstructionEnabled ? UpscalingHelper.JitterProjection(projection, jitterOffset, rayReconstruction.Desc) : projection;
        Matrix4x4.Invert(view * jitteredProjection, out Matrix4x4 inverseJitteredViewProjection);

        if (reset)
        {
            previousViewProjection = currentViewProjection;
        }

        Constants constants = new()
        {
            InverseJitteredViewProjection = inverseJitteredViewProjection,
            CurrentViewProjection = currentViewProjection,
            PreviousViewProjection = previousViewProjection,
            Width = rayReconstruction.Desc.RenderWidth,
            Height = rayReconstruction.Desc.RenderHeight,
            FrameIndex = frameIndex,
            Scene = tlas.Handle,
            Color = colorTexture!.StorageHandle,
            Depth = depthTexture!.StorageHandle,
            MotionVectors = motionVectorsTexture!.StorageHandle,
            DiffuseAlbedo = diffuseAlbedoTexture!.StorageHandle,
            SpecularAlbedo = specularAlbedoTexture!.StorageHandle,
            Normals = normalsTexture!.StorageHandle,
            Roughness = roughnessTexture!.StorageHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        TextureLayout previousLayout = reset ? TextureLayout.Undefined : TextureLayout.Sampled;
        TransitionInputs(commandBuffer, previousLayout, TextureLayout.Storage);

        ThreadGroup group = pipeline.Desc.ComputeShader.Desc.ThreadGroup;

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);
        commandBuffer.Dispatch((rayReconstruction.Desc.RenderWidth + group.X - 1) / group.X, (rayReconstruction.Desc.RenderHeight + group.Y - 1) / group.Y, 1);

        TransitionInputs(commandBuffer, TextureLayout.Storage, TextureLayout.Sampled);

        if (isReconstructionEnabled)
        {
            rayReconstruction.Dispatch(commandBuffer, new()
            {
                Color = colorTexture,
                Depth = depthTexture,
                MotionVectors = motionVectorsTexture,
                DiffuseAlbedo = diffuseAlbedoTexture,
                SpecularAlbedo = specularAlbedoTexture,
                Normals = normalsTexture,
                Roughness = roughnessTexture,
                JitterOffset = jitterOffset,
                View = view,
                Projection = projection,
                DeltaTimeInSeconds = deltaSeconds,
                Reset = reset || pendingHistoryReset
            });
            pendingHistoryReset = false;

            App.PresentTexture(commandBuffer, drawable, rayReconstruction.Output, true);
        }
        else
        {
            App.PresentTexture(commandBuffer, drawable, colorTexture, true);
        }

        previousViewProjection = currentViewProjection;
        frameIndex++;
    }

    public override void Resize(uint width, uint height)
    {
        DestroyUpscalingResources();
        frameIndex = 0;
        pendingHistoryReset = false;
    }

    protected override void Destroy()
    {
        DestroyUpscalingResources();

        pipeline?.Dispose();
        tlas?.Dispose();
        sphereBlas?.Dispose();
        floorBlas?.Dispose();
        constantBuffer?.Dispose();
        aabbBuffer?.Dispose();
        floorIndexBuffer?.Dispose();
        floorVertexBuffer?.Dispose();
    }

    private void TransitionInputs(CommandBuffer commandBuffer, TextureLayout before, TextureLayout after)
    {
        commandBuffer.Transition(colorTexture!, default, before, after);
        commandBuffer.Transition(depthTexture!, default, before, after);
        commandBuffer.Transition(motionVectorsTexture!, default, before, after);
        commandBuffer.Transition(diffuseAlbedoTexture!, default, before, after);
        commandBuffer.Transition(specularAlbedoTexture!, default, before, after);
        commandBuffer.Transition(normalsTexture!, default, before, after);
        commandBuffer.Transition(roughnessTexture!, default, before, after);
    }

    private void DestroyUpscalingResources()
    {
        roughnessTexture?.Dispose();
        roughnessTexture = null;

        normalsTexture?.Dispose();
        normalsTexture = null;

        specularAlbedoTexture?.Dispose();
        specularAlbedoTexture = null;

        diffuseAlbedoTexture?.Dispose();
        diffuseAlbedoTexture = null;

        motionVectorsTexture?.Dispose();
        motionVectorsTexture = null;

        depthTexture?.Dispose();
        depthTexture = null;

        colorTexture?.Dispose();
        colorTexture = null;

        rayReconstruction?.Dispose();
        rayReconstruction = null;
    }

    private static Texture CreateInputTexture(PixelFormat format, uint width, uint height)
    {
        return App.Context.CreateTexture(new()
        {
            Type = TextureType.Texture2D,
            Format = format,
            Width = width,
            Height = height,
            Depth = 1,
            MipLevels = 1,
            ArrayLayers = 1,
            SampleCount = SampleCount.Count1,
            Usages = TextureUsages.Storage | TextureUsages.UpscalingInput
        });
    }
}

[StructLayout(LayoutKind.Sequential)]
file readonly struct Aabb(Vector3 min, Vector3 max)
{
    public readonly Vector3 Min = min;

    public readonly Vector3 Max = max;
}

[StructLayout(LayoutKind.Explicit, Size = 272)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 InverseJitteredViewProjection;

    [FieldOffset(64)]
    public Matrix4x4 CurrentViewProjection;

    [FieldOffset(128)]
    public Matrix4x4 PreviousViewProjection;

    [FieldOffset(192)]
    public uint Width;

    [FieldOffset(196)]
    public uint Height;

    [FieldOffset(200)]
    public uint FrameIndex;

    [FieldOffset(208)]
    public ResourceHandle Scene;

    [FieldOffset(216)]
    public ResourceHandle Color;

    [FieldOffset(224)]
    public ResourceHandle Depth;

    [FieldOffset(232)]
    public ResourceHandle MotionVectors;

    [FieldOffset(240)]
    public ResourceHandle DiffuseAlbedo;

    [FieldOffset(248)]
    public ResourceHandle SpecularAlbedo;

    [FieldOffset(256)]
    public ResourceHandle Normals;

    [FieldOffset(264)]
    public ResourceHandle Roughness;
}
