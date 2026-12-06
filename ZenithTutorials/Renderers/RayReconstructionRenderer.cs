using System.Numerics;
using System.Runtime.InteropServices;
using Hexa.NET.ImGui;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using ZenithTutorials.Helpers;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class RayReconstructionRenderer : Renderer
{
    private readonly Buffer floorVertexBuffer;
    private readonly Buffer floorIndexBuffer;
    private readonly Buffer aabbBuffer;
    private readonly Buffer constantBuffer;
    private readonly Buffer comparisonConstantBuffer;
    private readonly BottomLevelAccelerationStructure floorBlas;
    private readonly BottomLevelAccelerationStructure sphereBlas;
    private readonly TopLevelAccelerationStructure tlas;
    private readonly ComputePipeline pipeline;

    private uint width;
    private uint height;
    private uint renderWidth;
    private uint renderHeight;
    private RayReconstruction? rayReconstruction;
    private Texture colorTexture = null!;
    private Texture depthTexture = null!;
    private Texture motionVectorsTexture = null!;
    private Texture diffuseAlbedoTexture = null!;
    private Texture specularAlbedoTexture = null!;
    private Texture normalsTexture = null!;
    private Texture roughnessTexture = null!;
    private Texture? comparisonTexture;
    private Matrix4x4 previousViewProjection = Matrix4x4.Identity;
    private UpscalingQuality? quality = UpscalingQuality.Quality;
    private float elapsedSeconds;
    private float splitRatio = 0.5f;
    private uint frameIndex;
    private bool isComparisonEnabled = true;
    private bool isDraggingSplit;

    public RayReconstructionRenderer()
    {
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

        floorVertexBuffer = App.CreateBuffer<Vector3>(floorVertices, BufferUsages.StorageReadOnly);
        floorIndexBuffer = App.CreateBuffer<uint>(floorIndices, BufferUsages.StorageReadOnly);
        aabbBuffer = App.CreateBuffer<Aabb>(sphereAabbs, BufferUsages.StorageReadOnly);
        constantBuffer = App.CreateConstantBuffer<Constants>();
        comparisonConstantBuffer = App.CreateConstantBuffer<Constants>();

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
                    Count = (uint)sphereAabbs.Length,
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

        using Shader computeShader = App.LoadShader("RayReconstruction.slang", "MainCS");

        pipeline = App.Context.CreateComputePipeline(new() { ComputeShader = computeShader });

        Resize(App.PhysicalWidth, App.PhysicalHeight);
    }

    public override bool HasSettings => true;

    public override Texture Output => rayReconstruction?.Output ?? colorTexture;

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += Math.Max((float)deltaSeconds, 0.0001f);
    }

    public override void DrawSettings()
    {
        int qualityIndex = quality is UpscalingQuality activeQuality ? (int)activeQuality + 1 : 0;
        if (ImGui.Combo("Quality", ref qualityIndex, "Off\0Native\0Quality\0Balanced\0Performance\0Ultra Performance\0"))
        {
            UpscalingQuality? selectedQuality = qualityIndex is 0 ? null : (UpscalingQuality)(qualityIndex - 1);
            if (quality != selectedQuality)
            {
                quality = selectedQuality;

                App.Context.GraphicsQueue.Timeline.Signal().Wait();

                uint targetWidth = width;
                uint targetHeight = height;

                DestroyResources();
                CreateResources(targetWidth, targetHeight);
            }
        }

        ImGui.BeginDisabled(rayReconstruction is null);

        if (ImGui.Checkbox("Compare", ref isComparisonEnabled) && !isComparisonEnabled)
        {
            isDraggingSplit = false;
        }

        ImGui.EndDisabled();

        ImGui.Text($"Render: {renderWidth}x{renderHeight} -> {width}x{height}");
    }

    public override void DrawUI()
    {
        if (isComparisonEnabled && rayReconstruction is not null && comparisonTexture is not null)
        {
            ImGuiHelper.SplitComparison(comparisonTexture, "Raw Input", rayReconstruction.Output, "Ray Reconstruction", ref splitRatio, ref isDraggingSplit);
        }
        else
        {
            isDraggingSplit = false;
            base.DrawUI();
        }
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Ray Reconstruction");

        bool reset = frameIndex is 0;

        Vector3 cameraPosition = new(7.2f * MathF.Sin(elapsedSeconds * 0.3f), 2.6f, 7.2f * MathF.Cos(elapsedSeconds * 0.3f));
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, 0.85f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f);
        Matrix4x4 currentViewProjection = view * projection;

        Vector2 jitterOffset = rayReconstruction is not null ? UpscalingHelper.JitterOffset(frameIndex, rayReconstruction.Desc) : Vector2.Zero;
        Matrix4x4 jitteredProjection = rayReconstruction is not null ? UpscalingHelper.JitterProjection(projection, jitterOffset, rayReconstruction.Desc) : projection;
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
            Width = renderWidth,
            Height = renderHeight,
            FrameIndex = frameIndex,
            Scene = tlas.Handle,
            Color = colorTexture.StorageHandle,
            Depth = depthTexture.StorageHandle,
            MotionVectors = motionVectorsTexture.StorageHandle,
            DiffuseAlbedo = diffuseAlbedoTexture.StorageHandle,
            SpecularAlbedo = specularAlbedoTexture.StorageHandle,
            Normals = normalsTexture.StorageHandle,
            Roughness = roughnessTexture.StorageHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        TransitionInputs(commandBuffer, TextureLayout.Undefined, TextureLayout.Storage);

        ThreadGroup group = pipeline.Desc.ComputeShader.Desc.ThreadGroup;

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);
        commandBuffer.Dispatch((renderWidth + group.X - 1) / group.X, (renderHeight + group.Y - 1) / group.Y, 1);

        TransitionInputs(commandBuffer, TextureLayout.Storage, TextureLayout.Sampled);

        if (rayReconstruction is not null)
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
                DeltaTimeInSeconds = Math.Max((float)deltaSeconds, 0.0001f),
                Reset = reset
            });

            if (isComparisonEnabled && comparisonTexture is not null)
            {
                Matrix4x4.Invert(currentViewProjection, out Matrix4x4 inverseViewProjection);

                Constants comparisonConstants = constants with
                {
                    InverseJitteredViewProjection = inverseViewProjection,
                    Color = comparisonTexture.StorageHandle
                };

                comparisonConstantBuffer.Upload(0, new()
                {
                    Pointer = (nint)(&comparisonConstants),
                    SizeInBytes = (uint)sizeof(Constants)
                });

                commandBuffer.Transition(comparisonTexture, default, TextureLayout.Undefined, TextureLayout.Storage);
                commandBuffer.Transition(depthTexture, default, TextureLayout.Sampled, TextureLayout.Storage);
                commandBuffer.Transition(motionVectorsTexture, default, TextureLayout.Sampled, TextureLayout.Storage);
                commandBuffer.Transition(diffuseAlbedoTexture, default, TextureLayout.Sampled, TextureLayout.Storage);
                commandBuffer.Transition(specularAlbedoTexture, default, TextureLayout.Sampled, TextureLayout.Storage);
                commandBuffer.Transition(normalsTexture, default, TextureLayout.Sampled, TextureLayout.Storage);
                commandBuffer.Transition(roughnessTexture, default, TextureLayout.Sampled, TextureLayout.Storage);

                commandBuffer.SetPipeline(pipeline);
                commandBuffer.SetConstantBuffer(comparisonConstantBuffer, 0);
                commandBuffer.Dispatch((renderWidth + group.X - 1) / group.X, (renderHeight + group.Y - 1) / group.Y, 1);

                commandBuffer.Transition(comparisonTexture, default, TextureLayout.Storage, TextureLayout.Sampled);
            }
        }

        commandBuffer.EndDebugEvent();

        previousViewProjection = currentViewProjection;
        frameIndex++;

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
        comparisonConstantBuffer?.Dispose();
        constantBuffer?.Dispose();
        aabbBuffer?.Dispose();
        floorIndexBuffer?.Dispose();
        floorVertexBuffer?.Dispose();
    }

    private void TransitionInputs(CommandBuffer commandBuffer, TextureLayout before, TextureLayout after)
    {
        commandBuffer.Transition(colorTexture, default, before, after);
        commandBuffer.Transition(depthTexture, default, before, after);
        commandBuffer.Transition(motionVectorsTexture, default, before, after);
        commandBuffer.Transition(diffuseAlbedoTexture, default, before, after);
        commandBuffer.Transition(specularAlbedoTexture, default, before, after);
        commandBuffer.Transition(normalsTexture, default, before, after);
        commandBuffer.Transition(roughnessTexture, default, before, after);
    }

    private void CreateResources(uint targetWidth, uint targetHeight)
    {
        width = targetWidth;
        height = targetHeight;

        if (quality is UpscalingQuality activeQuality)
        {
            RayReconstructionDesc desc = RayReconstructionDesc.Preset(PixelFormat.R16G16B16A16Float, targetWidth, targetHeight, activeQuality);

            rayReconstruction = App.Context.CreateRayReconstruction(desc);
            renderWidth = desc.RenderWidth;
            renderHeight = desc.RenderHeight;
        }
        else
        {
            renderWidth = targetWidth;
            renderHeight = targetHeight;
        }

        colorTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight);
        depthTexture = CreateInputTexture(PixelFormat.R32Float, renderWidth, renderHeight);
        motionVectorsTexture = CreateInputTexture(PixelFormat.R16G16Float, renderWidth, renderHeight);
        diffuseAlbedoTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight);
        specularAlbedoTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight);
        normalsTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight);
        roughnessTexture = CreateInputTexture(PixelFormat.R16Float, renderWidth, renderHeight);

        if (rayReconstruction is not null)
        {
            comparisonTexture = CreateInputTexture(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight);
        }

        frameIndex = 0;
    }

    private void DestroyResources()
    {
        comparisonTexture?.Dispose();
        comparisonTexture = null;
        roughnessTexture?.Dispose();
        roughnessTexture = null!;
        normalsTexture?.Dispose();
        normalsTexture = null!;
        specularAlbedoTexture?.Dispose();
        specularAlbedoTexture = null!;
        diffuseAlbedoTexture?.Dispose();
        diffuseAlbedoTexture = null!;
        motionVectorsTexture?.Dispose();
        motionVectorsTexture = null!;
        depthTexture?.Dispose();
        depthTexture = null!;
        colorTexture?.Dispose();
        colorTexture = null!;
        rayReconstruction?.Dispose();
        rayReconstruction = null;

        width = 0;
        height = 0;
        renderWidth = 0;
        renderHeight = 0;
        frameIndex = 0;
    }

    private static Texture CreateInputTexture(PixelFormat format, uint width, uint height)
    {
        return App.Context.CreateTexture(TextureDesc.Texture2D(format, width, height, 1, SampleCount.Count1) with
        {
            Usages = TextureUsages.Sampled | TextureUsages.Storage | TextureUsages.UpscalingInput
        });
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
