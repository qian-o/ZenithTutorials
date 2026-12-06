using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Hexa.NET.ImGui;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using ZenithTutorials.Helpers;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class SuperResolutionRenderer : Renderer
{
    private const uint InstanceCount = 5;

    private static readonly Vector4 SkyClearColor = new(0.76f, 0.87f, 0.99f, 1.0f);
    private static readonly Matrix4x4 FloorModel = Matrix4x4.CreateScale(48.0f, 0.2f, 48.0f) * Matrix4x4.CreateTranslation(0.0f, -0.1f, 0.0f);
    private static readonly Vector3[] SatelliteColors =
    [
        new(0.74f, 0.10f, 0.15f),
        new(0.82f, 0.46f, 0.08f),
        new(0.06f, 0.50f, 0.38f)
    ];

    private readonly Instance[] instances = new Instance[InstanceCount];
    private readonly Matrix4x4[] previousModels = new Matrix4x4[InstanceCount];
    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer instanceBuffer;
    private readonly Buffer constantBuffer;
    private readonly Buffer comparisonConstantBuffer;
    private readonly GraphicsPipeline pipeline;
    private readonly uint indexCount;

    private uint width;
    private uint height;
    private uint renderWidth;
    private uint renderHeight;
    private SuperResolution? superResolution;
    private Texture colorTexture = null!;
    private Texture motionVectorsTexture = null!;
    private Texture depthTexture = null!;
    private Texture? comparisonTexture;
    private Matrix4x4 previousViewProjection = Matrix4x4.Identity;
    private UpscalingQuality? quality = UpscalingQuality.Quality;
    private float elapsedSeconds;
    private float splitRatio = 0.5f;
    private uint frameIndex;
    private bool isComparisonEnabled = true;
    private bool isDraggingSplit;

    public SuperResolutionRenderer()
    {
        if (!App.Context.Capabilities.SuperResolutionSupported)
        {
            throw new PlatformNotSupportedException("Super Resolution is not supported by the selected device.");
        }

        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(7, new(0.5f), 0.058f);
        indexCount = (uint)indices.Length;

        vertexBuffer = App.CreateBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.CreateBuffer(indices, BufferUsages.Index);
        instanceBuffer = App.Context.CreateBuffer(new()
        {
            SizeInBytes = (uint)(sizeof(Instance) * instances.Length),
            StrideInBytes = (uint)sizeof(Instance),
            Usages = BufferUsages.StorageReadOnly,
            Residency = MemoryResidency.CpuWriteOnly
        });
        constantBuffer = App.CreateConstantBuffer<Constants>();
        comparisonConstantBuffer = App.CreateConstantBuffer<Constants>();

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("SuperResolution.slang", "MainVS");
        using Shader fragmentShader = App.LoadShader("SuperResolution.slang", "MainFS");

        pipeline = App.Context.CreateGraphicsPipeline(new()
        {
            VertexShader = vertexShader,
            FragmentShader = fragmentShader,
            InputLayouts = [inputLayout],
            PrimitiveTopology = PrimitiveTopology.TriangleList,
            AttachmentFormats = new()
            {
                ColorFormats = [PixelFormat.R16G16B16A16Float, PixelFormat.R16G16Float],
                DepthStencilFormat = PixelFormat.D32Float,
                SampleCount = SampleCount.Count1
            },
            RenderState = new()
            {
                Rasterizer = RasterizerState.CullBack(),
                DepthStencil = DepthStencilState.DepthReadWrite(),
                Blend = BlendState.Opaque()
            }
        });

        Resize(App.PhysicalWidth, App.PhysicalHeight);
    }

    public override bool HasSettings => true;

    public override Texture Output => superResolution?.Output ?? colorTexture;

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

        ImGui.BeginDisabled(superResolution is null);

        if (ImGui.Checkbox("Compare", ref isComparisonEnabled) && !isComparisonEnabled)
        {
            isDraggingSplit = false;
        }

        ImGui.EndDisabled();

        ImGui.Text($"Render: {renderWidth}x{renderHeight} -> {width}x{height}");
    }

    public override void DrawUI()
    {
        if (isComparisonEnabled && superResolution is not null && comparisonTexture is not null)
        {
            ImGuiHelper.SplitComparison(comparisonTexture, "Raw Input", superResolution.Output, "Super Resolution", ref splitRatio, ref isDraggingSplit);
        }
        else
        {
            isDraggingSplit = false;
            base.DrawUI();
        }
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Super Resolution");

        bool reset = frameIndex is 0;

        Vector3 cameraPosition = new(7.0f * MathF.Sin(elapsedSeconds * 0.22f), 3.1f, 7.0f * MathF.Cos(elapsedSeconds * 0.22f));
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, 0.75f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f);
        Matrix4x4 viewProjection = view * projection;

        Vector2 jitterOffset = superResolution is not null ? UpscalingHelper.JitterOffset(frameIndex, superResolution.Desc) : Vector2.Zero;
        Matrix4x4 jitteredProjection = superResolution is not null ? UpscalingHelper.JitterProjection(projection, jitterOffset, superResolution.Desc) : projection;

        if (reset)
        {
            previousViewProjection = viewProjection;
        }

        ShadowCasters shadowCasters = UpdateInstances(reset);

        Constants constants = new()
        {
            View = view,
            Projection = projection,
            JitteredProjection = jitteredProjection,
            PreviousViewProjection = previousViewProjection,
            ShadowCasters = shadowCasters,
            CameraPosition = cameraPosition,
            Instances = instanceBuffer.StorageReadOnlyHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        commandBuffer.Transition(colorTexture, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
        commandBuffer.Transition(motionVectorsTexture, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
        commandBuffer.Transition(depthTexture, default, TextureLayout.Undefined, TextureLayout.DepthStencilAttachment);

        commandBuffer.BeginRenderPass(
        [
            ColorAttachment.Clear(colorTexture, SkyClearColor),
            ColorAttachment.Clear(motionVectorsTexture, Vector4.Zero)
        ], DepthStencilAttachment.Clear(depthTexture, 1.0f, 0));

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexed(indexCount, InstanceCount, 0, 0, 0);

        commandBuffer.EndRenderPass();

        commandBuffer.Transition(colorTexture, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(motionVectorsTexture, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(depthTexture, default, TextureLayout.DepthStencilAttachment, TextureLayout.Sampled);

        if (superResolution is not null)
        {
            superResolution.Dispatch(commandBuffer, new()
            {
                Color = colorTexture,
                Depth = depthTexture,
                MotionVectors = motionVectorsTexture,
                JitterOffset = jitterOffset,
                Projection = projection,
                DeltaTimeInSeconds = Math.Max((float)deltaSeconds, 0.0001f),
                Reset = reset
            });

            if (isComparisonEnabled && comparisonTexture is not null)
            {
                Constants comparisonConstants = constants with { JitteredProjection = projection };

                comparisonConstantBuffer.Upload(0, new()
                {
                    Pointer = (nint)(&comparisonConstants),
                    SizeInBytes = (uint)sizeof(Constants)
                });

                commandBuffer.Transition(comparisonTexture, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
                commandBuffer.Transition(motionVectorsTexture, default, TextureLayout.Sampled, TextureLayout.ColorAttachment);
                commandBuffer.Transition(depthTexture, default, TextureLayout.Sampled, TextureLayout.DepthStencilAttachment);

                commandBuffer.BeginRenderPass(
                [
                    ColorAttachment.Clear(comparisonTexture, SkyClearColor),
                    ColorAttachment.Clear(motionVectorsTexture, Vector4.Zero)
                ], DepthStencilAttachment.Clear(depthTexture, 1.0f, 0));

                commandBuffer.SetPipeline(pipeline);
                commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
                commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
                commandBuffer.SetConstantBuffer(comparisonConstantBuffer, 0);

                commandBuffer.DrawIndexed(indexCount, InstanceCount, 0, 0, 0);

                commandBuffer.EndRenderPass();

                commandBuffer.Transition(comparisonTexture, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
            }
        }

        commandBuffer.EndDebugEvent();

        previousViewProjection = viewProjection;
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
        comparisonConstantBuffer?.Dispose();
        constantBuffer?.Dispose();
        instanceBuffer?.Dispose();
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private ShadowCasters UpdateInstances(bool reset)
    {
        instances[0] = new()
        {
            Model = FloorModel,
            PreviousModel = reset ? FloorModel : previousModels[0],
            ColorAndKind = new(0.8f, 0.8f, 0.8f, 1.0f)
        };
        previousModels[0] = FloorModel;

        ShadowCasters casters = default;
        Span<Vector4> casterSpan = casters;

        Matrix4x4 centerModel = Matrix4x4.CreateScale(1.18f) * Matrix4x4.CreateRotationY(-elapsedSeconds * 0.35f) * Matrix4x4.CreateTranslation(0.0f, 0.59f, 0.0f);
        instances[1] = new()
        {
            Model = centerModel,
            PreviousModel = reset ? centerModel : previousModels[1],
            ColorAndKind = new(0.06f, 0.28f, 0.74f, 0.0f)
        };
        previousModels[1] = centerModel;
        casterSpan[0] = new(0.0f, 0.59f, 0.0f, 0.72f);

        for (int i = 0; i < SatelliteColors.Length; i++)
        {
            const float Radius = 2.35f;
            const float Y = 0.46f;
            float angle = (elapsedSeconds * 0.45f) + (i * MathF.Tau / SatelliteColors.Length);
            float x = MathF.Cos(angle) * Radius;
            float z = MathF.Sin(angle) * Radius;

            Matrix4x4 model = Matrix4x4.CreateScale(0.92f) * Matrix4x4.CreateRotationY(angle + (elapsedSeconds * 0.6f)) * Matrix4x4.CreateTranslation(x, Y, z);

            int slot = i + 2;
            instances[slot] = new()
            {
                Model = model,
                PreviousModel = reset ? model : previousModels[slot],
                ColorAndKind = new(SatelliteColors[i], 0.0f)
            };
            previousModels[slot] = model;
            casterSpan[i + 1] = new(x, Y, z, 0.58f);
        }

        fixed (Instance* pointer = instances)
        {
            instanceBuffer.Upload(0, new()
            {
                Pointer = (nint)pointer,
                SizeInBytes = (uint)(sizeof(Instance) * instances.Length)
            });
        }

        return casters;
    }

    private void CreateResources(uint targetWidth, uint targetHeight)
    {
        width = targetWidth;
        height = targetHeight;

        if (quality is UpscalingQuality activeQuality)
        {
            SuperResolutionDesc desc = SuperResolutionDesc.Preset(PixelFormat.R16G16B16A16Float, targetWidth, targetHeight, activeQuality);

            superResolution = App.Context.CreateSuperResolution(desc);
            renderWidth = desc.RenderWidth;
            renderHeight = desc.RenderHeight;
        }
        else
        {
            renderWidth = targetWidth;
            renderHeight = targetHeight;
        }

        colorTexture = CreateColorTarget(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight);
        motionVectorsTexture = CreateColorTarget(PixelFormat.R16G16Float, renderWidth, renderHeight);
        depthTexture = CreateDepthTarget(renderWidth, renderHeight);

        if (superResolution is not null)
        {
            comparisonTexture = App.Context.CreateTexture(TextureDesc.ColorAttachment(PixelFormat.R16G16B16A16Float, renderWidth, renderHeight, 1, SampleCount.Count1));
        }

        frameIndex = 0;
    }

    private void DestroyResources()
    {
        comparisonTexture?.Dispose();
        comparisonTexture = null;
        depthTexture?.Dispose();
        depthTexture = null!;
        motionVectorsTexture?.Dispose();
        motionVectorsTexture = null!;
        colorTexture?.Dispose();
        colorTexture = null!;
        superResolution?.Dispose();
        superResolution = null;

        width = 0;
        height = 0;
        renderWidth = 0;
        renderHeight = 0;
        frameIndex = 0;
    }

    private static Texture CreateColorTarget(PixelFormat format, uint width, uint height)
    {
        TextureDesc desc = TextureDesc.ColorAttachment(format, width, height, 1, SampleCount.Count1);

        return App.Context.CreateTexture(desc with
        {
            Usages = desc.Usages | TextureUsages.UpscalingInput
        });
    }

    private static Texture CreateDepthTarget(uint width, uint height)
    {
        TextureDesc desc = TextureDesc.DepthStencilAttachment(PixelFormat.D32Float, width, height, SampleCount.Count1);

        return App.Context.CreateTexture(desc with
        {
            Usages = desc.Usages | TextureUsages.UpscalingInput
        });
    }

    [StructLayout(LayoutKind.Explicit, Size = 144)]
    private struct Instance
    {
        [FieldOffset(0)]
        public Matrix4x4 Model;

        [FieldOffset(64)]
        public Matrix4x4 PreviousModel;

        [FieldOffset(128)]
        public Vector4 ColorAndKind;
    }

    [InlineArray(4)]
    private struct ShadowCasters
    {
        public Vector4 Element;
    }

    [StructLayout(LayoutKind.Explicit, Size = 352)]
    private struct Constants
    {
        [FieldOffset(0)]
        public Matrix4x4 View;

        [FieldOffset(64)]
        public Matrix4x4 Projection;

        [FieldOffset(128)]
        public Matrix4x4 JitteredProjection;

        [FieldOffset(192)]
        public Matrix4x4 PreviousViewProjection;

        [FieldOffset(256)]
        public ShadowCasters ShadowCasters;

        [FieldOffset(320)]
        public Vector3 CameraPosition;

        [FieldOffset(336)]
        public ResourceHandle Instances;
    }
}
