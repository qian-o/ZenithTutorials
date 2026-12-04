using Hexa.NET.ImGui;
using Zenith.NET.Extensions.Upscaling;

namespace ZenithTutorials.Renderers;

internal unsafe class SuperResolutionRenderer : Renderer
{
    private const uint InstanceCount = 5;

    private readonly Instance[] instances = new Instance[InstanceCount];
    private readonly Matrix4x4[] previousModels = new Matrix4x4[InstanceCount];
    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer instanceBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;
    private readonly uint indexCount;

    private SuperResolution? superResolution;
    private Texture? colorTexture;
    private Texture? motionVectorsTexture;
    private Texture? depthTexture;
    private Matrix4x4 previousViewProjection = Matrix4x4.Identity;
    private UpscalingQuality quality = UpscalingQuality.Quality;
    private float elapsedSeconds;
    private float deltaSeconds = 1.0f / 60.0f;
    private uint frameIndex;
    private bool isUpscalingEnabled = true;
    private bool pendingHistoryReset;

    public SuperResolutionRenderer()
    {
        App.Context.InitializeUpscaling();

        if (!App.Context.Capabilities.SuperResolutionSupported)
        {
            throw new PlatformNotSupportedException("Super Resolution is not supported by the selected device.");
        }

        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(7, new(0.5f), 0.058f);
        indexCount = (uint)indices.Length;

        vertexBuffer = App.LoadBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.LoadBuffer(indices, BufferUsages.Index);
        instanceBuffer = App.LoadBuffer(instances, BufferUsages.StorageReadOnly);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("SuperResolution.slang", "VSMain");
        using Shader fragmentShader = App.LoadShader("SuperResolution.slang", "FSMain");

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
    }

    public override void Update(double deltaSeconds)
    {
        this.deltaSeconds = Math.Max((float)deltaSeconds, 1e-4f);
        elapsedSeconds += this.deltaSeconds;
    }

    public override void DrawUI()
    {
        ImGui.SetNextWindowPos(new(10.0f, 92.0f), ImGuiCond.Always, Vector2.Zero);

        if (ImGui.Begin("Super Resolution", ImGuiWindowFlags.AlwaysAutoResize | ImGuiWindowFlags.NoMove | ImGuiWindowFlags.NoSavedSettings))
        {
            if (ImGui.Checkbox("Enable Super Resolution", ref isUpscalingEnabled) && isUpscalingEnabled)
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

            if (superResolution is not null)
            {
                ImGui.Text($"Render: {superResolution.Desc.RenderWidth}x{superResolution.Desc.RenderHeight} -> {App.Width}x{App.Height}");
            }
        }

        ImGui.End();
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        bool reset = frameIndex is 0;

        if (superResolution is null)
        {
            SuperResolutionDesc desc = SuperResolutionDesc.Preset(PixelFormat.R16G16B16A16Float, App.Width, App.Height, quality);

            superResolution = App.Context.CreateSuperResolution(desc);
            colorTexture = CreateRenderTarget(PixelFormat.R16G16B16A16Float, desc.RenderWidth, desc.RenderHeight, TextureUsages.ColorAttachment | TextureUsages.UpscalingInput);
            motionVectorsTexture = CreateRenderTarget(PixelFormat.R16G16Float, desc.RenderWidth, desc.RenderHeight, TextureUsages.ColorAttachment | TextureUsages.UpscalingInput);
            depthTexture = CreateRenderTarget(PixelFormat.D32Float, desc.RenderWidth, desc.RenderHeight, TextureUsages.DepthStencilAttachment | TextureUsages.UpscalingInput);
            reset = true;
        }

        Vector3 cameraPosition = new(7.0f * MathF.Sin(elapsedSeconds * 0.22f), 3.1f, 7.0f * MathF.Cos(elapsedSeconds * 0.22f));
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, 0.75f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f);
        Matrix4x4 viewProjection = view * projection;

        Vector2 jitterOffset = isUpscalingEnabled ? UpscalingHelper.JitterOffset(frameIndex, superResolution.Desc) : Vector2.Zero;
        Matrix4x4 jitteredProjection = isUpscalingEnabled ? UpscalingHelper.JitterProjection(projection, jitterOffset, superResolution.Desc) : projection;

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

        TextureLayout previousLayout = reset ? TextureLayout.Undefined : TextureLayout.Sampled;
        commandBuffer.Transition(colorTexture!, default, previousLayout, TextureLayout.ColorAttachment);
        commandBuffer.Transition(motionVectorsTexture!, default, previousLayout, TextureLayout.ColorAttachment);
        commandBuffer.Transition(depthTexture!, default, previousLayout, TextureLayout.DepthStencilAttachment);

        commandBuffer.BeginRenderPass(
        [
            ColorAttachment.Clear(colorTexture!, new(0.76f, 0.87f, 0.99f, 1.0f)),
            ColorAttachment.Clear(motionVectorsTexture!, Vector4.Zero)
        ], DepthStencilAttachment.Clear(depthTexture!, 1.0f, 0));

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexed(indexCount, InstanceCount, 0, 0, 0);

        commandBuffer.EndRenderPass();

        commandBuffer.Transition(colorTexture!, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(motionVectorsTexture!, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(depthTexture!, default, TextureLayout.DepthStencilAttachment, TextureLayout.Sampled);

        if (isUpscalingEnabled)
        {
            superResolution.Dispatch(commandBuffer, new()
            {
                Color = colorTexture!,
                Depth = depthTexture!,
                MotionVectors = motionVectorsTexture!,
                JitterOffset = jitterOffset,
                Projection = projection,
                DeltaTimeInSeconds = deltaSeconds,
                Reset = reset || pendingHistoryReset
            });
            pendingHistoryReset = false;

            App.PresentTexture(commandBuffer, drawable, superResolution.Output, true);
        }
        else
        {
            App.PresentTexture(commandBuffer, drawable, colorTexture!, true);
        }

        previousViewProjection = viewProjection;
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
        constantBuffer?.Dispose();
        instanceBuffer?.Dispose();
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private ShadowCasters UpdateInstances(bool reset)
    {
        Matrix4x4 floorModel = Matrix4x4.CreateScale(48.0f, 0.2f, 48.0f) * Matrix4x4.CreateTranslation(0.0f, -0.1f, 0.0f);
        instances[0] = new()
        {
            Model = floorModel,
            PreviousModel = reset ? floorModel : previousModels[0],
            ColorAndKind = new(0.8f, 0.8f, 0.8f, 1.0f)
        };
        previousModels[0] = floorModel;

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

        Vector3[] satelliteColors =
        [
            new(0.74f, 0.10f, 0.15f),
            new(0.82f, 0.46f, 0.08f),
            new(0.06f, 0.50f, 0.38f)
        ];

        for (int i = 0; i < satelliteColors.Length; i++)
        {
            float angle = (elapsedSeconds * 0.45f) + (i * MathF.Tau / satelliteColors.Length);
            float x = MathF.Cos(angle) * 2.35f;
            float z = MathF.Sin(angle) * 2.35f;
            float y = 0.46f;

            Matrix4x4 model = Matrix4x4.CreateScale(0.92f) * Matrix4x4.CreateRotationY(angle + (elapsedSeconds * 0.6f)) * Matrix4x4.CreateTranslation(x, y, z);

            int slot = i + 2;
            instances[slot] = new()
            {
                Model = model,
                PreviousModel = reset ? model : previousModels[slot],
                ColorAndKind = new(satelliteColors[i], 0.0f)
            };
            previousModels[slot] = model;
            casterSpan[i + 1] = new(x, y, z, 0.58f);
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

    private void DestroyUpscalingResources()
    {
        depthTexture?.Dispose();
        depthTexture = null;

        motionVectorsTexture?.Dispose();
        motionVectorsTexture = null;

        colorTexture?.Dispose();
        colorTexture = null;

        superResolution?.Dispose();
        superResolution = null;
    }

    private static Texture CreateRenderTarget(PixelFormat format, uint width, uint height, TextureUsages usages)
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
            Usages = usages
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
        private Vector4 element0;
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
